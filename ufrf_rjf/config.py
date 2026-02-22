"""
UFRF-RJF Training Configuration
================================

All parameters are pre-validated against UFRF harmonic constraints.
See docs/SACRED_PARAMETERS.md for what you can and cannot change.
"""

from dataclasses import dataclass, field
from typing import Optional, List
from .constants import (
    CYCLE, PHI, SQRT_PHI, TAU_CEILING,
    validate_batch_size, validate_dimension, validate_epochs,
    nearest_harmonic, optimal_projection_radius,
)


@dataclass
class UFRFConfig:
    """
    Configuration for UFRF-constrained RJF training.
    
    🔴 SACRED (enforced automatically):
        - batch_size must be divisible by 13
        - hidden_dim must be divisible by 13
        - num_epochs must be divisible by 13
        - num_sample_steps must be divisible by 13
        - projection_radius = intrinsic_radius × φ
    
    🟢 FREE to change:
        - model_size, encoder, guidance_scale, ema_decay,
          grad_clip, learning_rate, num_workers
    """
    
    # === Model ===
    model_size: str = "B"          # "B", "L", "XL"
    encoder: str = "dinov2-b"      # "dinov2-b", "siglip", "mae"
    encoder_dim: int = 768         # Will be projected to harmonic dim
    
    # === Training (Sacred — auto-corrected) ===
    batch_size: int = 260          # 20×13
    num_epochs: int = 78           # 6×13 (paper uses 80)
    hidden_dim: int = 780          # 60×13 (paper uses 768)
    
    # === Sampling (Sacred — auto-corrected) ===
    num_sample_steps: int = 52     # 4×13 (paper uses 50)
    
    # === Inference ===
    intrinsic_radius: float = 27.7  # DINOv2-B default
    # projection_radius computed automatically as intrinsic × φ
    
    # === Free Parameters ===
    learning_rate: float = 2e-4
    ema_decay: float = 0.9995
    grad_clip: float = 1.0
    guidance_scale: float = 1.0     # 1.0 = no guidance
    num_workers: int = 8
    
    # === Flow Matching ===
    logit_normal_mu: float = 0.0
    logit_normal_sigma: float = 1.0
    time_shift: float = 1.0         # Dimension-dependent noise shift
    use_ufrf_jacobi: bool = True    # Use UFRF-enhanced Jacobi (vs vanilla)
    
    # === Paths ===
    data_dir: str = "./data/imagenet"
    output_dir: str = "./outputs"
    checkpoint_dir: str = "./checkpoints"
    
    def __post_init__(self):
        """Auto-correct all sacred parameters to be harmonic."""
        self.batch_size = validate_batch_size(self.batch_size)
        self.num_epochs = validate_epochs(self.num_epochs)
        self.hidden_dim = validate_dimension(self.hidden_dim, "hidden_dim")
        
        if self.num_sample_steps % CYCLE != 0:
            self.num_sample_steps = nearest_harmonic(self.num_sample_steps, "up")
            print(f"⚠️  Sample steps corrected to {self.num_sample_steps}")
        
        self.projection_radius = optimal_projection_radius(self.intrinsic_radius)
    
    @property
    def num_macro_cycles(self) -> int:
        """Number of complete 13-epoch breathing cycles."""
        return self.num_epochs // CYCLE
    
    @property
    def tau_ceiling(self) -> float:
        """Theoretical performance ceiling."""
        return TAU_CEILING
    
    def summary(self) -> str:
        """Print configuration summary with harmonic validation."""
        lines = [
            "=" * 60,
            "  UFRF-RJF Configuration",
            "=" * 60,
            "",
            "  Model & Encoder:",
            f"    Model size:       {self.model_size}",
            f"    Encoder:          {self.encoder} (dim={self.encoder_dim})",
            f"    Hidden dim:       {self.hidden_dim} ({self.hidden_dim // CYCLE}×{CYCLE}) ✓",
            "",
            "  Training (Sacred ─ harmonic-locked):",
            f"    Batch size:       {self.batch_size} ({self.batch_size // CYCLE}×{CYCLE}) ✓",
            f"    Epochs:           {self.num_epochs} ({self.num_macro_cycles}×{CYCLE}) ✓",
            f"    Macro-cycles:     {self.num_macro_cycles} breathing cycles",
            f"    Learning rate:    {self.learning_rate}",
            f"    UFRF Jacobi:      {'ON ─ √φ at critical positions' if self.use_ufrf_jacobi else 'OFF ─ vanilla sinc²'}",
            "",
            "  Sampling (Sacred):",
            f"    Steps:            {self.num_sample_steps} ({self.num_sample_steps // CYCLE}×{CYCLE}) ✓",
            f"    Intrinsic R:      {self.intrinsic_radius:.1f}",
            f"    Optimal R:        {self.projection_radius:.1f} (R×φ) ✓",
            f"    Guidance scale:   {self.guidance_scale}",
            "",
            "  Theoretical Limits:",
            f"    τ ceiling (2M):   {self.tau_ceiling * 100:.2f}%",
            f"    √φ weight:        {SQRT_PHI:.4f}",
            "=" * 60,
        ]
        return "\n".join(lines)


# === Preset Configurations ===

def config_dit_b_dinov2(epochs: int = 78, batch_size: int = 260) -> UFRFConfig:
    """DiT-B with DINOv2-B (131M params). Paper: 80ep→78ep, BS 1024→260."""
    return UFRFConfig(
        model_size="B",
        encoder="dinov2-b",
        encoder_dim=768,
        batch_size=batch_size,
        num_epochs=epochs,
        hidden_dim=780,
        intrinsic_radius=27.7,
    )

def config_dit_l_dinov2(epochs: int = 78, batch_size: int = 1040) -> UFRFConfig:
    """DiT-L with DINOv2-B (459M params)."""
    return UFRFConfig(
        model_size="L",
        encoder="dinov2-b",
        encoder_dim=768,
        batch_size=batch_size,
        num_epochs=epochs,
        hidden_dim=780,
        intrinsic_radius=27.7,
    )

def config_dit_xl_dinov2(epochs: int = 78, batch_size: int = 1040) -> UFRFConfig:
    """DiT-XL with DINOv2-B (677M params)."""
    return UFRFConfig(
        model_size="XL",
        encoder="dinov2-b",
        encoder_dim=768,
        batch_size=batch_size,
        num_epochs=epochs,
        hidden_dim=780,
        intrinsic_radius=27.7,
    )

def config_dit_b_siglip(epochs: int = 78) -> UFRFConfig:
    """DiT-B with SigLIP encoder."""
    return UFRFConfig(
        model_size="B",
        encoder="siglip",
        encoder_dim=768,
        batch_size=260,
        num_epochs=epochs,
        hidden_dim=780,
        intrinsic_radius=27.7,  # Measure for your SigLIP variant
    )

def config_dit_b_mae(epochs: int = 78) -> UFRFConfig:
    """DiT-B with MAE encoder."""
    return UFRFConfig(
        model_size="B",
        encoder="mae",
        encoder_dim=768,
        batch_size=260,
        num_epochs=epochs,
        hidden_dim=780,
        intrinsic_radius=27.7,  # Measure for your MAE variant
    )


# === Quick validation ===

def validate_config(cfg: UFRFConfig) -> bool:
    """Run all harmonic validations on a config. Returns True if all pass."""
    errors = []
    
    if cfg.batch_size % CYCLE != 0:
        errors.append(f"batch_size={cfg.batch_size} not divisible by {CYCLE}")
    if cfg.num_epochs % CYCLE != 0:
        errors.append(f"num_epochs={cfg.num_epochs} not divisible by {CYCLE}")
    if cfg.hidden_dim % CYCLE != 0:
        errors.append(f"hidden_dim={cfg.hidden_dim} not divisible by {CYCLE}")
    if cfg.num_sample_steps % CYCLE != 0:
        errors.append(f"num_sample_steps={cfg.num_sample_steps} not divisible by {CYCLE}")
    
    if errors:
        print("❌ Configuration validation FAILED:")
        for e in errors:
            print(f"   • {e}")
        return False
    
    print("✅ All harmonic constraints satisfied.")
    return True
