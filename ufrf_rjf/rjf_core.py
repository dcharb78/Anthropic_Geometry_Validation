"""
UFRF-Constrained Riemannian Flow Matching with Jacobi Regularization
=====================================================================

Implements the RJF method from Kumar & Patel (2026) "Learning on the Manifold"
with UFRF geometric constraints applied to training dynamics.

Key modifications from vanilla RJF:
  1. Dimensions projected to harmonic (13-divisible) space
  2. Jacobi weighting enhanced with √φ at critical cycle positions
  3. Training schedule follows 13-epoch breathing cycles
  4. Batch sizes constrained to 13-multiples
"""

import torch
import torch.nn as nn
import math
from typing import Optional, Tuple

from .constants import (
    CYCLE, PHI, SQRT_PHI, TAU_CEILING, FLIP_POINT,
    SQRT_PHI_POSITIONS, REST_POSITION,
    validate_dimension, nearest_harmonic,
)


# ============================================================
# SLERP — Spherical Linear Interpolation (Geodesic Path)
# ============================================================

def slerp(x: torch.Tensor, eps: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    Spherical linear interpolation on S^{d-1}.
    
    This replaces Euclidean linear interpolation: x_t = (1-t)x + tε
    with the geodesic path that stays ON the manifold surface.
    
    SLERP(x, ε; t) = sin((1-t)Ω)/sin(Ω) · x + sin(tΩ)/sin(Ω) · ε
    
    where Ω = arccos(x·ε) is the geodesic distance.
    
    Args:
        x: Data points on unit sphere [B, D], ||x|| = 1
        eps: Noise points on unit sphere [B, D], ||eps|| = 1
        t: Interpolation parameter [B, 1], t ∈ [0, 1]
    
    Returns:
        x_t: Interpolated points on sphere [B, D], ||x_t|| = 1
    """
    # Geodesic distance (angle between endpoints)
    cos_omega = torch.sum(x * eps, dim=-1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7)
    omega = torch.acos(cos_omega)  # [B, 1]
    
    sin_omega = torch.sin(omega).clamp(min=1e-7)
    
    # SLERP coefficients
    coeff_x = torch.sin((1 - t) * omega) / sin_omega
    coeff_eps = torch.sin(t * omega) / sin_omega
    
    x_t = coeff_x * x + coeff_eps * eps
    
    # Renormalize for numerical stability
    x_t = x_t / x_t.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    
    return x_t


# ============================================================
# Geodesic Velocity Field (Tangent Space)
# ============================================================

def geodesic_velocity(
    x: torch.Tensor,
    eps: torch.Tensor,
    t: torch.Tensor,
    omega: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute the target Riemannian velocity field u^M_t(x_t).
    
    This is the derivative of SLERP w.r.t. time t:
    u^M_t = d/dt SLERP(x, ε; t) = Ω/sin(Ω) [cos(tΩ)ε - cos((1-t)Ω)x]
    
    The velocity lies in the tangent space T_{x_t}M, meaning u_t · x_t = 0.
    
    Args:
        x: Data on unit sphere [B, D]
        eps: Noise on unit sphere [B, D]
        t: Time parameter [B, 1]
        omega: Pre-computed geodesic distance [B, 1] (optional)
    
    Returns:
        u_t: Target velocity in tangent space [B, D]
    """
    if omega is None:
        cos_omega = torch.sum(x * eps, dim=-1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7)
        omega = torch.acos(cos_omega)
    
    sin_omega = torch.sin(omega).clamp(min=1e-7)
    
    u_t = (omega / sin_omega) * (
        torch.cos(t * omega) * eps - torch.cos((1 - t) * omega) * x
    )
    
    return u_t


# ============================================================
# Tangent Space Projection
# ============================================================

def project_to_tangent(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Project vector v onto tangent space T_x S^{d-1}.
    
    v_tan = v - <v, x>x
    
    This ensures the velocity is orthogonal to the position,
    which is the defining property of tangent vectors on a sphere.
    """
    radial = torch.sum(v * x, dim=-1, keepdim=True)
    return v - radial * x


# ============================================================
# Jacobi Field Weighting (UFRF-Enhanced)
# ============================================================

def jacobi_weight_vanilla(t: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """
    Standard Jacobi weighting from the paper:
    λ(t, Ω) = sinc²((1-t)Ω)
    
    This accounts for geodesic focusing on positively curved manifolds.
    Near t=0 (data), geodesic focusing mitigates perturbations → downweight.
    Near t=1 (noise), trajectory must align precisely → upweight.
    """
    arg = (1 - t) * omega
    # sinc(x) = sin(x)/x with sinc(0) = 1
    sinc = torch.where(
        arg.abs() < 1e-7,
        torch.ones_like(arg),
        torch.sin(arg) / arg.clamp(min=1e-7)
    )
    return sinc ** 2


def jacobi_weight_ufrf(
    t: torch.Tensor,
    omega: torch.Tensor,
    epoch: int,
    cycle_length: int = CYCLE,
) -> torch.Tensor:
    """
    UFRF-enhanced Jacobi weighting.
    
    Applies √φ enhancement at critical cycle positions within the
    training epoch structure. The base sinc² weighting is preserved
    (it correctly models geodesic focusing), but we modulate it
    by the breathing cycle phase.
    
    At REST positions (10) and flip transitions (6↔7, 13→1):
      λ_ufrf = √φ · sinc²((1-t)Ω)
    
    Otherwise:
      λ_ufrf = sinc²((1-t)Ω)
    """
    base_weight = jacobi_weight_vanilla(t, omega)
    
    # Determine cycle position from epoch
    position = ((epoch - 1) % cycle_length) + 1
    
    if position in SQRT_PHI_POSITIONS:
        return SQRT_PHI * base_weight
    
    return base_weight


# ============================================================
# Exponential Map Integration (Geodesic Euler Step)
# ============================================================

def exp_map_step(
    x: torch.Tensor,
    v_tan: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """
    Geodesic integration step via the exponential map.
    
    x_{t+dt} = cos(||v||·dt) · x + sin(||v||·dt) · v/||v||
    
    This wraps the tangent velocity around the sphere surface
    rather than stepping along a straight tangent line (which
    would drift off-manifold).
    
    Args:
        x: Current position on sphere [B, D]
        v_tan: Predicted tangent velocity [B, D]
        dt: Step size
    
    Returns:
        x_new: Updated position on sphere [B, D]
    """
    v_norm = v_tan.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    theta = v_norm * dt
    
    x_new = torch.cos(theta) * x + torch.sin(theta) * (v_tan / v_norm)
    
    # Renormalize for stability
    x_new = x_new / x_new.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    
    return x_new


# ============================================================
# Dimension Projection Layer
# ============================================================

class HarmonicProjection(nn.Module):
    """
    Projects features from encoder dimension to nearest harmonic dimension.
    
    DINOv2-B outputs d=768. Nearest harmonic up is 780 = 60×13.
    This linear projection ensures the model's internal feature space
    respects the 13-cycle structure across dimensions.
    
    If encoder dim is already harmonic, this is an identity-like pass-through.
    """
    
    def __init__(self, encoder_dim: int, target_dim: Optional[int] = None):
        super().__init__()
        self.encoder_dim = encoder_dim
        
        if target_dim is None:
            self.target_dim = nearest_harmonic(encoder_dim, direction="up")
        else:
            self.target_dim = validate_dimension(target_dim, "target_dim")
        
        self.needs_projection = (self.encoder_dim != self.target_dim)
        
        if self.needs_projection:
            self.proj_up = nn.Linear(encoder_dim, self.target_dim, bias=False)
            self.proj_down = nn.Linear(self.target_dim, encoder_dim, bias=False)
            print(f"HarmonicProjection: {encoder_dim} → {self.target_dim} "
                  f"({self.target_dim // CYCLE}×{CYCLE})")
        else:
            print(f"HarmonicProjection: {encoder_dim} is already harmonic "
                  f"({encoder_dim // CYCLE}×{CYCLE}), no projection needed.")
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project to harmonic dimension space."""
        if self.needs_projection:
            return self.proj_up(x)
        return x
    
    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """Project back to encoder dimension."""
        if self.needs_projection:
            return self.proj_down(x)
        return x


# ============================================================
# UFRF-RJF Training Step
# ============================================================

class UFRFRiemannianFlowMatcher:
    """
    UFRF-Constrained Riemannian Flow Matching with Jacobi Regularization.
    
    Implements Algorithm 1 from the paper with UFRF geometric constraints.
    
    Usage:
        matcher = UFRFRiemannianFlowMatcher()
        
        for epoch in range(1, num_epochs + 1):
            for batch in dataloader:
                loss = matcher.training_step(model, batch, epoch)
                loss.backward()
                optimizer.step()
    """
    
    def __init__(
        self,
        use_ufrf_jacobi: bool = True,
        logit_normal_mu: float = 0.0,
        logit_normal_sigma: float = 1.0,
        time_shift: float = 1.0,
    ):
        self.use_ufrf_jacobi = use_ufrf_jacobi
        self.mu = logit_normal_mu
        self.sigma = logit_normal_sigma
        self.time_shift = time_shift
    
    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Sample time from Logit-Normal distribution with shift.
        
        t_raw ~ LogitNormal(μ, σ) on [0, 1]
        t = s·t_raw / (1 + (s-1)·t_raw)
        """
        # Sample from standard normal, then apply logistic sigmoid
        u = torch.randn(batch_size, 1, device=device) * self.sigma + self.mu
        t_raw = torch.sigmoid(u)
        
        # Apply time shift
        s = self.time_shift
        t = (s * t_raw) / (1 + (s - 1) * t_raw)
        
        # Clamp to avoid exact 0 or 1
        t = t.clamp(1e-5, 1 - 1e-5)
        
        return t
    
    def training_step(
        self,
        model: nn.Module,
        x_data: torch.Tensor,
        epoch: int,
        class_labels: Optional[torch.Tensor] = None,
        step: Optional[int] = None,
        current_loss: Optional[float] = None,
        initial_loss: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Single UFRF-RJF training step.
        
        Args:
            model: Flow model v_θ(x_t, t) → predicted velocity
            x_data: Batch of data features [B, D]
            epoch: Current epoch (1-indexed, for cycle position)
            class_labels: Optional class conditioning [B]
            step: Optional global training step for multi-scale alignment [v2]
            current_loss: Optional current loss for headroom scaling [v2]
            initial_loss: Optional initial loss for headroom scaling [v2]
        
        Returns:
            Weighted loss scalar
        """
        B, D = x_data.shape
        device = x_data.device
        
        # === Step 1: Project to unit sphere ===
        x = x_data / x_data.norm(dim=-1, keepdim=True).clamp(min=1e-7)
        
        # === Step 2: Sample noise and project to sphere ===
        eps = torch.randn_like(x)
        eps = eps / eps.norm(dim=-1, keepdim=True).clamp(min=1e-7)
        
        # === Step 3: Sample time ===
        t = self.sample_time(B, device)  # [B, 1]
        
        # === Step 4: Compute geodesic distance ===
        cos_omega = torch.sum(x * eps, dim=-1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7)
        omega = torch.acos(cos_omega)  # [B, 1]
        
        # === Step 5: Interpolate via SLERP (geodesic path) ===
        x_t = slerp(x, eps, t)
        
        # === Step 6: Compute target velocity (tangent space) ===
        u_t = geodesic_velocity(x, eps, t, omega)
        
        # === Step 7: Model prediction (v2: step-aware) ===
        forward_kwargs = {}
        if step is not None:
            import inspect
            sig = inspect.signature(model.forward)
            if 'step' in sig.parameters:
                forward_kwargs['step'] = step

        if class_labels is not None:
            v_pred = model(x_t, t.squeeze(-1), labels=class_labels, **forward_kwargs)
        else:
            v_pred = model(x_t, t.squeeze(-1), **forward_kwargs)
        
        # === Step 8: Project prediction to tangent space ===
        v_proj = project_to_tangent(v_pred, x_t)
        
        # === Step 9: Jacobi weighting (v2: multi-scale) ===
        if step is not None:
            from .holonomic import jacobi_weight_multiscale
            w_t = jacobi_weight_multiscale(
                t, omega, step, 
                current_loss=current_loss, 
                initial_loss=initial_loss
            )
        elif self.use_ufrf_jacobi:
            w_t = jacobi_weight_ufrf(t, omega, epoch)
        else:
            w_t = jacobi_weight_vanilla(t, omega)
        
        # === Step 10: Weighted loss ===
        error = (v_proj - u_t) ** 2  # [B, D]
        loss = (w_t * error.sum(dim=-1, keepdim=True)).mean()
        
        return loss


# ============================================================
# UFRF-RJF Sampling (Inference)
# ============================================================

@torch.no_grad()
def ufrf_rjf_sample(
    model: nn.Module,
    num_samples: int,
    dim: int,
    num_steps: int = 52,  # 4×13 — harmonic!
    intrinsic_radius: float = 27.7,
    class_labels: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    cfg_scale: float = 1.0,
) -> torch.Tensor:
    """
    UFRF-RJF Sampling via Geodesic Integration.
    
    Implements Algorithm 2 with harmonic step count and φ-scaled radius.
    
    Args:
        model: Trained flow model
        num_samples: Number of samples to generate
        dim: Feature dimension
        num_steps: Integration steps (MUST be 13×N, default 52 = 4×13)
        intrinsic_radius: Encoder's intrinsic feature norm
        class_labels: Optional class conditioning
        device: Compute device
        cfg_scale: Classifier-free guidance scale (1.0 = no guidance)
    
    Returns:
        Generated features [num_samples, dim]
    """
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # Validate harmonic step count
    if num_steps % CYCLE != 0:
        corrected = nearest_harmonic(num_steps, "up")
        print(f"⚠️  Sampling steps {num_steps} → {corrected} (must be {CYCLE}×N)")
        num_steps = corrected
    
    # Optimal projection radius: R = R_intrinsic × φ
    R = intrinsic_radius * PHI
    
    # Initialize: sample noise and project to sphere
    eps = torch.randn(num_samples, dim, device=device)
    x = eps / eps.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    
    # Time grid from t=1 (noise) to t=0 (data)
    timesteps = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
    
    for i in range(num_steps):
        t_curr = timesteps[i]
        t_next = timesteps[i + 1]
        dt = t_curr - t_next  # positive since we go 1→0
        
        t_input = torch.full((num_samples,), t_curr, device=device)
        
        # Predict velocity
        if class_labels is not None and cfg_scale > 1.0:
            # Classifier-free guidance
            v_cond = model(x, t_input, class_labels)
            v_uncond = model(x, t_input, torch.zeros_like(class_labels))
            v_pred = v_uncond + cfg_scale * (v_cond - v_uncond)
        elif class_labels is not None:
            v_pred = model(x, t_input, class_labels)
        else:
            v_pred = model(x, t_input)
        
        # Project to tangent space
        v_tan = project_to_tangent(v_pred, x)
        
        # Geodesic integration step (exponential map)
        x = exp_map_step(x, v_tan, dt)
    
    # Final: scale to optimal radius
    x_out = x * R
    
    return x_out


# ============================================================
# Convenience: Full training loop skeleton
# ============================================================

def get_ufrf_lr_schedule(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    base_lr: float = 2e-4,
    warmup_epochs: int = 6,  # Expansion phase of first cycle
) -> float:
    """
    UFRF-aware learning rate schedule.
    
    Within each 13-epoch macro-cycle:
      - Epochs 1-6 (expansion): Linear warmup to base_lr
      - Epoch 6→7 (flip): √φ scaled LR spike
      - Epochs 7-12 (contraction): Cosine decay
      - Epoch 13 (REST/reset): LR = base_lr × φ⁻¹ (gentle restart)
    """
    from .constants import get_cycle_position, PHI_INV
    
    info = get_cycle_position(epoch)
    pos = info["position"]
    
    if info["cycle_num"] == 0 and pos <= warmup_epochs:
        # First cycle warmup
        lr = base_lr * (pos / warmup_epochs)
    elif pos <= 6:
        # Expansion: full LR
        lr = base_lr
    elif pos == 7:
        # Flip: √φ enhanced
        lr = base_lr * SQRT_PHI
    elif pos <= 12:
        # Contraction: cosine decay within this phase
        progress = (pos - 7) / 5.0  # 0→1 over positions 7→12
        lr = base_lr * (0.5 * (1 + math.cos(math.pi * progress)))
    else:
        # REST/reset: gentle restart
        lr = base_lr * PHI_INV
    
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    
    return lr
