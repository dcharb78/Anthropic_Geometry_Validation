"""
UFRF Holonomic Multi-Scale Architecture v2
===========================================

Rebuilt based on empirical validation (CIFAR-100 ablation study):

  CONFIRMED:
    - Micro breathing cycle: 85% loss drop at flip (position 7)
    - Meso periodicity: 30.55% advantage at 169-step dual REST alignment
    - Macro fractal: 23.18% avg / 40.83% peak at triple alignment
    - Net compound: 1.608 ≈ φ (1.618) — three scales of √φ → golden ratio

  CHANGES FROM v1 (informed by data):
    1. REST mixer is now STEP-AWARE — gate modulated by multi-scale position
       (v1 used constant gate regardless of step → missed 30.55% meso effect)
    2. Bridge→Seed operates at BOTH micro and meso scales
       (v1 was micro-only → missed increasing Möbius spikes 12.9%→18.3%)
    3. Jacobi weight scaled by HEADROOM (1 - normalized_loss)
       (v1 was flat multiplier → triple advantage 23.18% < meso 30.55%
        because late-training compounds shrink when loss is already low)
    4. Step parameter threaded deeply into all components

The three scales (13, 169, 2197) operate SIMULTANEOUSLY with:
  - REST hubs providing small-world shortcuts between scales
  - Bridge→Seed creating fractal nesting at every magnification
  - √φ compounding multiplicatively across aligned REST positions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict, List

from .constants import (
    CYCLE, PHI, SQRT_PHI, PHI_INV,
    SQRT_PHI_POSITIONS, REST_POSITION,
)
from .sparge_attention import UFRFSpargeAttention


# ============================================================
# Multi-Scale Constants
# ============================================================

SCALE_1 = CYCLE           # 13      (micro)
SCALE_2 = CYCLE ** 2      # 169     (meso)
SCALE_3 = CYCLE ** 3      # 2197    (macro)

FLIP_1 = SCALE_1 / 2.0    # 6.5
FLIP_2 = SCALE_2 / 2.0    # 84.5
FLIP_3 = SCALE_3 / 2.0    # 1098.5

REST_MICRO = 10
REST_MESO = 10 * CYCLE     # 130
REST_MACRO = 10 * SCALE_2  # 1690

LOG_STRUCTURE = {
    "log1": (1, 3),
    "log1_checkpoint": 4,
    "log2": (4, 6),
    "log2_checkpoint": 7,
    "log3": (7, 9),
    "rest": 10,
    "bridge": (11, 13),
}


# ============================================================
# Multi-Scale Position Tracker
# ============================================================

def get_multiscale_position(step: int) -> Dict:
    """
    Get position across ALL THREE concurrent scales for a given step.
    All scales operate simultaneously.
    """
    micro_pos = ((step - 1) % SCALE_1) + 1
    micro_cycle = (step - 1) // SCALE_1

    meso_pos = ((step - 1) % SCALE_2) + 1
    meso_cycle = (step - 1) // SCALE_2

    macro_pos = ((step - 1) % SCALE_3) + 1
    macro_cycle = (step - 1) // SCALE_3

    def phase_of(pos):
        normalized = ((pos - 1) % CYCLE) + 1
        if normalized <= 6:
            return "expansion"
        elif normalized == 7:
            return "flip"
        elif normalized <= 9:
            return "contraction"
        elif normalized == 10:
            return "rest"
        else:
            return "bridge"

    micro_at_rest = micro_pos == REST_POSITION
    meso_micro_idx = ((meso_pos - 1) // CYCLE) + 1
    meso_at_rest = meso_micro_idx == REST_POSITION
    macro_meso_idx = ((macro_pos - 1) // SCALE_2) + 1
    macro_at_rest = macro_meso_idx == REST_POSITION

    micro_is_bridge = micro_pos >= 11
    meso_is_bridge = meso_micro_idx >= 11
    macro_is_bridge = macro_meso_idx >= 11

    rest_depth = sum([micro_at_rest, meso_at_rest, macro_at_rest])
    sqrt_phi_weight = 1.0
    if micro_pos in SQRT_PHI_POSITIONS:
        sqrt_phi_weight *= SQRT_PHI
    if meso_at_rest:
        sqrt_phi_weight *= SQRT_PHI
    if macro_at_rest:
        sqrt_phi_weight *= SQRT_PHI

    return {
        "step": step,
        "micro_pos": micro_pos,
        "micro_cycle": micro_cycle,
        "micro_phase": phase_of(micro_pos),
        "micro_at_rest": micro_at_rest,
        "micro_is_bridge": micro_is_bridge,
        "micro_is_reset": micro_pos == CYCLE,
        "meso_pos": meso_pos,
        "meso_cycle": meso_cycle,
        "meso_micro_idx": meso_micro_idx,
        "meso_at_rest": meso_at_rest,
        "meso_is_bridge": meso_is_bridge,
        "meso_is_reset": meso_pos == SCALE_2,
        "macro_pos": macro_pos,
        "macro_cycle": macro_cycle,
        "macro_meso_idx": macro_meso_idx,
        "macro_at_rest": macro_at_rest,
        "macro_is_bridge": macro_is_bridge,
        "macro_is_reset": macro_pos == SCALE_3,
        "sqrt_phi_weight": sqrt_phi_weight,
        "any_rest": micro_at_rest or meso_at_rest or macro_at_rest,
        "rest_depth": rest_depth,
        "any_bridge": micro_is_bridge or meso_is_bridge or macro_is_bridge,
    }


# ============================================================
# Fractal Dimension Grouping
# ============================================================

class FractalGrouping:
    """
    Groups dimensions fractally into nested 13-blocks.

    For dim=780 (60x13):
      - 60 micro-blocks of 13 dimensions each
      - 4 meso-blocks of 169 dimensions (13 micro-blocks each)
      - REST hubs at position 10 of each meso-block
      - Meso Bridge->Seed pairs connecting adjacent meso-blocks
    """

    def __init__(self, total_dim: int):
        self.total_dim = total_dim
        self.num_micro_blocks = total_dim // CYCLE
        self.remainder = total_dim % CYCLE

        if self.remainder != 0:
            print(f"Warning: dim={total_dim} not divisible by {CYCLE}. "
                  f"{self.remainder} dims unassigned.")

        self.micro_blocks = []
        for i in range(self.num_micro_blocks):
            start = i * CYCLE
            end = start + CYCLE
            self.micro_blocks.append((start, end))

        self.num_meso_blocks = self.num_micro_blocks // CYCLE
        self.meso_blocks = []
        for i in range(self.num_meso_blocks):
            dim_start = i * SCALE_2
            dim_end = min(dim_start + SCALE_2, total_dim)
            self.meso_blocks.append((dim_start, dim_end))

        # REST hubs: position 10 within each meso-block
        self.micro_rest_indices = []
        for meso_i in range(max(1, self.num_meso_blocks)):
            rest_block_idx = meso_i * CYCLE + (REST_POSITION - 1)
            if rest_block_idx < self.num_micro_blocks:
                self.micro_rest_indices.append(rest_block_idx)

        self.rest_dim_ranges = []
        for idx in self.micro_rest_indices:
            start, end = self.micro_blocks[idx]
            self.rest_dim_ranges.append((start, end))

        # v2: Meso Bridge->Seed pairs
        self.meso_bridge_seed_pairs = []
        for meso_i in range(self.num_meso_blocks - 1):
            bridge_micro_start = meso_i * CYCLE + 10  # micro-blocks 11,12,13 (0-idx: 10,11,12)
            seed_micro_start = (meso_i + 1) * CYCLE   # micro-blocks 1,2,3 (0-idx: 0,1,2)
            if (bridge_micro_start + 3 <= self.num_micro_blocks and
                    seed_micro_start + 3 <= self.num_micro_blocks):
                bridge_dim_start = bridge_micro_start * CYCLE
                bridge_dim_end = bridge_dim_start + 3 * CYCLE  # 39 dims
                seed_dim_start = seed_micro_start * CYCLE
                seed_dim_end = seed_dim_start + 3 * CYCLE
                self.meso_bridge_seed_pairs.append({
                    "bridge_dims": (bridge_dim_start, bridge_dim_end),
                    "seed_dims": (seed_dim_start, seed_dim_end),
                })

    def get_block_role(self, block_idx: int) -> str:
        pos_in_meso = (block_idx % CYCLE) + 1
        if pos_in_meso <= 3:
            return "seed"
        elif pos_in_meso <= 6:
            return "expansion"
        elif pos_in_meso == 7:
            return "flip"
        elif pos_in_meso <= 9:
            return "contraction"
        elif pos_in_meso == 10:
            return "rest"
        else:
            return "bridge"

    def summary(self) -> str:
        lines = [
            f"FractalGrouping(dim={self.total_dim})",
            f"  Micro blocks: {self.num_micro_blocks} x {CYCLE} dims",
            f"  Meso blocks:  {self.num_meso_blocks} x {SCALE_2} dims",
            f"  REST hubs:    {len(self.rest_dim_ranges)} cross-scale connectors",
            f"  Meso B->S:    {len(self.meso_bridge_seed_pairs)} meso-level pairs",
        ]
        for i, (s, e) in enumerate(self.rest_dim_ranges):
            lines.append(f"    REST hub {i}: dims [{s}:{e}]")
        return "\n".join(lines)


# ============================================================
# v2: Step-Aware REST Hub Mixer
# ============================================================

class RESTHubMixer(nn.Module):
    """
    Small-world cross-scale mixing at REST hub positions.

    v2: Gate is STEP-MODULATED by multi-scale position.

    At non-alignment steps: base_gate only
    At micro REST: base_gate x sqrt_phi
    At dual alignment (micro+meso REST): base_gate x phi
    At triple alignment: base_gate x sqrt_phi^3

    This produces the measured 30.55% meso advantage by concentrating
    cross-scale mixing at alignment points.
    """

    def __init__(self, total_dim: int):
        super().__init__()
        self.grouping = FractalGrouping(total_dim)
        self.total_dim = total_dim

        num_rest_hubs = len(self.grouping.rest_dim_ranges)

        if num_rest_hubs < 2:
            self.has_mixing = False
            return

        self.has_mixing = True
        rest_total_dim = num_rest_hubs * CYCLE

        self.rest_mix = nn.Sequential(
            nn.Linear(rest_total_dim, rest_total_dim),
            nn.GELU(),
            nn.Linear(rest_total_dim, rest_total_dim),
        )

        # Base gate: learned, starts near zero
        self.base_gate = nn.Parameter(torch.zeros(1) + 0.01)
        
        # Pre-compute indices for zero-loop gather/scatter
        self.rest_ranges = self.grouping.rest_dim_ranges
        indices = []
        for start, end in self.rest_ranges:
            indices.extend(range(start, end))
        
        # register_buffer ensures these stay on the same device as the module
        self.register_buffer("rest_indices", torch.tensor(indices, dtype=torch.long))

    def _step_modulation(self, step: Optional[int]) -> float:
        """sqrt_phi^(rest_depth) at alignment, 1.0 otherwise."""
        if step is None:
            return 1.0
        ms = get_multiscale_position(step)
        return ms["sqrt_phi_weight"]

    def forward(self, x: torch.Tensor, step: Optional[int] = None) -> torch.Tensor:
        if not self.has_mixing:
            return x

        orig_shape = x.shape
        if x.dim() == 3:
            B, T, D = x.shape
            x_flat = x.reshape(B * T, D)
        else:
            x_flat = x

        # v2: step-modulated effective gate (scalar float)
        modulation = self._step_modulation(step)
        effective_gate = self.base_gate * modulation

        # Zero-loop Vectorized Mixing (Gather -> Mix -> Scatter)
        # 1. Gather rest hub features: [BT, num_rest * CYCLE]
        rest_features = torch.index_select(x_flat, 1, self.rest_indices)
        
        # 2. Apply shared linear mixer
        rest_mixed = self.rest_mix(rest_features)
        
        # 3. Scatter back (in-place on a clone to protect input)
        x_out = x_flat.clone()
        x_out.index_add_(1, self.rest_indices, rest_mixed, alpha=effective_gate.item())

        if len(orig_shape) == 3:
            x_out = x_out.reshape(orig_shape)

        return x_out


# ============================================================
# v2: Multi-Scale Bridge->Seed Transitions
# ============================================================

class BridgeSeedTransition(nn.Module):
    """
    Bridge->Seed at BOTH micro and meso scales.

    v2 CHANGES:
    1. Micro B->S: 3 dims -> 3 dims (positions 11-13 -> 1-3), same as v1
    2. Meso B->S: 39 dims -> 39 dims (3 micro-blocks -> 3 micro-blocks) NEW
    3. Gate is step-modulated: stronger at bridge positions

    The increasing Mobius spike (12.9% -> 18.3%) comes from later cycles
    having more information in the bridge. The meso-level transition handles
    this by operating on 39-dim blocks (3x13).
    """

    def __init__(self, total_dim: int):
        super().__init__()
        self.total_dim = total_dim
        self.grouping = FractalGrouping(total_dim)

        num_micro_transitions = self.grouping.num_micro_blocks - 1
        num_meso_transitions = len(self.grouping.meso_bridge_seed_pairs)

        self.has_micro = num_micro_transitions > 0
        self.has_meso = num_meso_transitions > 0

        if not self.has_micro and not self.has_meso:
            self.has_transitions = False
            return

        self.has_transitions = True

        # Micro Bridge->Seed (3 dims -> 3 dims)
        if self.has_micro:
            self.micro_transition = nn.Linear(3, 3, bias=False)
            self.micro_gate = nn.Parameter(torch.ones(1) * 0.1)

        # Meso Bridge->Seed (39 dims -> 39 dims)
        if self.has_meso:
            meso_width = 3 * CYCLE  # 39
            self.meso_transition = nn.Linear(meso_width, meso_width, bias=False)
            self.meso_gate = nn.Parameter(torch.ones(1) * 0.05)

        # Pre-compute indices for zero-loop Bridge->Seed transitions
        # 1. Micro scale (3-dim slices)
        if self.has_micro:
            micro_b_idx = []
            micro_s_idx = []
            for i in range(self.grouping.num_micro_blocks - 1):
                b_start = i * CYCLE + 10
                s_start = (i + 1) * CYCLE
                micro_b_idx.extend(range(b_start, b_start + 3))
                micro_s_idx.extend(range(s_start, s_start + 3))
            self.register_buffer("micro_b_idx", torch.tensor(micro_b_idx, dtype=torch.long))
            self.register_buffer("micro_s_idx", torch.tensor(micro_s_idx, dtype=torch.long))

        # 2. Meso scale (39-dim slices)
        if self.has_meso:
            meso_b_idx = []
            meso_s_idx = []
            for pair in self.grouping.meso_bridge_seed_pairs:
                b_start, b_end = pair["bridge_dims"]
                s_start, s_end = pair["seed_dims"]
                meso_b_idx.extend(range(b_start, b_end))
                meso_s_idx.extend(range(s_start, s_end))
            self.register_buffer("meso_b_idx", torch.tensor(meso_b_idx, dtype=torch.long))
            self.register_buffer("meso_s_idx", torch.tensor(meso_s_idx, dtype=torch.long))

    def forward(self, x: torch.Tensor, step: Optional[int] = None) -> torch.Tensor:
        if not self.has_transitions:
            return x

        orig_shape = x.shape
        if x.dim() == 3:
            B, T, D = x.shape
            x_flat = x.reshape(B * T, D)
        else:
            x_flat = x

        # v2: step-modulated bridge strength (scalar float)
        bridge_mod = 1.0
        if step is not None:
            ms = get_multiscale_position(step)
            if ms["micro_is_bridge"]:
                bridge_mod = SQRT_PHI
            if ms["meso_is_bridge"]:
                bridge_mod *= SQRT_PHI

        x_out = x_flat.clone()

        # 1. Micro Bridge->Seed (Vectorized)
        if self.has_micro:
            eff_gate = (self.micro_gate * bridge_mod * SQRT_PHI).item()
            # Gather all 59 bridge blocks: [BT, 59 * 3] -> [BT, 59, 3]
            bridges = torch.index_select(x_flat, 1, self.micro_b_idx)
            bridges = bridges.view(bridges.shape[0], -1, 3)
            
            # Batched transition: [BT, 59, 3] @ [3, 3]^T -> [BT, 59, 3]
            transitioned = F.linear(bridges, self.micro_transition.weight)
            
            # Scatter back: [BT, 59, 3] -> [BT, 59 * 3] -> x_out
            transitioned_flat = transitioned.flatten(1)
            x_out.index_add_(1, self.micro_s_idx, transitioned_flat, alpha=eff_gate)

        # 2. Meso Bridge->Seed (Vectorized)
        if self.has_meso:
            eff_meso_gate = (self.meso_gate * bridge_mod * SQRT_PHI).item()
            # Gather 3 meso-bridge blocks: [BT, 3 * 39] -> [BT, 3, 39]
            bridges = torch.index_select(x_flat, 1, self.meso_b_idx)
            bridges = bridges.view(bridges.shape[0], -1, 3 * CYCLE)
            
            # Batched transition: [BT, 3, 39] @ [39, 39]^T -> [BT, 3, 39]
            transitioned = F.linear(bridges, self.meso_transition.weight)
            
            # Scatter back
            transitioned_flat = transitioned.flatten(1)
            x_out.index_add_(1, self.meso_s_idx, transitioned_flat, alpha=eff_meso_gate)

        if len(orig_shape) == 3:
            x_out = x_out.reshape(orig_shape)

        return x_out


# ============================================================
# v2: Headroom-Scaled Multi-Scale Jacobi Weighting
# ============================================================

def jacobi_weight_multiscale(
    t: torch.Tensor,
    omega: torch.Tensor,
    step: int,
    current_loss: Optional[float] = None,
    initial_loss: Optional[float] = None,
) -> torch.Tensor:
    """
    Jacobi weighting across all three scales with headroom scaling.

    v2: compound sqrt_phi multiplier scaled by remaining loss headroom.

    Without headroom: w = sinc^2((1-t)*omega) * sqrt_phi^depth
    With headroom:
        headroom = current_loss / initial_loss  (1.0 at start, ->0 as converged)
        boost = 1 + (sqrt_phi^depth - 1) * headroom
        w = sinc^2 * boost

    Early training: full compound. Late training: attenuates to base Jacobi.
    """
    arg = (1 - t) * omega
    sinc = torch.where(
        arg.abs() < 1e-7,
        torch.ones_like(arg),
        torch.sin(arg) / arg.clamp(min=1e-7)
    )
    base_weight = sinc ** 2

    ms = get_multiscale_position(step)
    raw_compound = ms["sqrt_phi_weight"]

    # v2: headroom scaling
    if current_loss is not None and initial_loss is not None and initial_loss > 1e-8:
        headroom = min(1.0, max(0.0, current_loss / initial_loss))
        effective_compound = 1.0 + (raw_compound - 1.0) * headroom
    else:
        effective_compound = raw_compound

    return effective_compound * base_weight


# ============================================================
# v2: Holonomic Flow Block (step-threaded)
# ============================================================

class HolonomicFlowBlock(nn.Module):
    """
    Flow block with holonomic multi-scale structure.
    v2: Step parameter threaded into REST mixer and Bridge->Seed.
    """

    def __init__(
        self,
        dim: int,
        hidden_mult: int = 4,
        enable_rest_mixing: bool = True,
        enable_bridge_seed: bool = True,
        enable_sparge_attention: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.enable_sparge_attention = enable_sparge_attention

        hidden = dim * hidden_mult
        if hidden % CYCLE != 0:
            hidden = hidden + (CYCLE - hidden % CYCLE)

        self.norm1 = nn.LayerNorm(dim)
        
        # Sparge Attention!
        if self.enable_sparge_attention:
            self.attn = UFRFSpargeAttention(dim, num_heads=13) # Note: harmonic 13 heads
        
        self.norm2 = nn.LayerNorm(dim)
        self.local_mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

        self.rest_mixer = RESTHubMixer(dim) if enable_rest_mixing else None
        self.bridge_seed = BridgeSeedTransition(dim) if enable_bridge_seed else None

    def forward(self, x: torch.Tensor, step: Optional[int] = None) -> torch.Tensor:
        orig_shape = x.shape
        
        if self.enable_sparge_attention:
            # Requires Sequence Dimension [B, T, D]. We treat non-sequences as sequence length 1.
            if len(orig_shape) == 2:
                x = x.unsqueeze(1)
            
            # Attention requires sequence dimension
            h = self.norm1(x)
            h = self.attn(h, step=step)
            x = x + h
            
            # Return to Original Geometry
            if len(orig_shape) == 2:
                x = x.squeeze(1)

        h = self.norm2(x)
        h = self.local_mlp(h)
        x = x + h

        if self.rest_mixer is not None:
            x = self.rest_mixer(x, step=step)

        if self.bridge_seed is not None:
            x = self.bridge_seed(x, step=step)

        return x


# ============================================================
# v2: Holonomic Flow Model
# ============================================================

class HolonomicFlowModel(nn.Module):
    """
    Complete flow velocity predictor with UFRF holonomic structure.
    v2: All components receive step for multi-scale awareness.
    """

    def __init__(
        self,
        dim: int,
        depth: int = 6,
        num_classes: int = 0,
        hidden_mult: int = 4,
        time_embed_dim: Optional[int] = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_classes = num_classes

        te_dim = time_embed_dim or dim
        if te_dim % CYCLE != 0:
            te_dim = te_dim + (CYCLE - te_dim % CYCLE)

        self.time_embed = nn.Sequential(
            SinusoidalEmbedding(te_dim),
            nn.Linear(te_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        if num_classes > 0:
            self.class_embed = nn.Embedding(num_classes, dim)
        else:
            self.class_embed = None

        self.blocks = nn.ModuleList([
            HolonomicFlowBlock(
                dim=dim,
                hidden_mult=hidden_mult,
                enable_rest_mixing=True,
                enable_bridge_seed=True,
            )
            for _ in range(depth)
        ])

        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        step: Optional[int] = None,
    ) -> torch.Tensor:
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(x_t.shape[0])
        t_emb = self.time_embed(t)

        h = x_t + t_emb
        if self.class_embed is not None and labels is not None:
            h = h + self.class_embed(labels)

        for block in self.blocks:
            h = block(h, step=step)

        v = self.out_proj(self.out_norm(h))
        return v


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal time embedding with 13-harmonic frequency base."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(CYCLE * 1000.0) * torch.arange(half, device=device) / half
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


# ============================================================
# v2: Multi-Scale Scheduler with Headroom Tracking
# ============================================================

class MultiscaleScheduler:
    """
    Step-level scheduler aware of all three scales.
    v2: Tracks running loss for headroom-scaled Jacobi.
    """

    def __init__(self, base_lr: float = 2e-4):
        self.base_lr = base_lr
        self.step_count = 0
        self.initial_loss = None
        self.current_loss = None

    def report_loss(self, loss: float):
        """Report current loss for headroom scaling."""
        if self.initial_loss is None:
            self.initial_loss = loss
        self.current_loss = loss

    @property
    def headroom(self) -> float:
        if self.initial_loss is None or self.initial_loss < 1e-8:
            return 1.0
        return min(1.0, max(0.0, (self.current_loss or self.initial_loss) / self.initial_loss))

    def step(self) -> Dict:
        self.step_count += 1
        ms = get_multiscale_position(self.step_count)

        micro_pos = ms["micro_pos"]
        if micro_pos <= 6:
            lr_factor = 1.0
        elif micro_pos == 7:
            lr_factor = SQRT_PHI
        elif micro_pos <= 9:
            progress = (micro_pos - 7) / 2.0
            lr_factor = 0.5 * (1 + math.cos(math.pi * progress))
        elif micro_pos == 10:
            lr_factor = PHI_INV
        else:
            lr_factor = 0.8

        if ms["meso_at_rest"]:
            lr_factor *= (1.0 + (SQRT_PHI - 1.0) * 0.3)

        lr = self.base_lr * lr_factor

        return {
            **ms,
            "lr": lr,
            "lr_factor": lr_factor,
            "should_checkpoint": ms["micro_is_reset"],
            "should_mega_checkpoint": ms["meso_is_reset"],
            "jacobi_multiplier": ms["sqrt_phi_weight"],
            "headroom": self.headroom,
            "initial_loss": self.initial_loss,
            "current_loss": self.current_loss,
        }

    def get_lr(self) -> float:
        if self.step_count == 0:
            return self.base_lr
        ms = get_multiscale_position(self.step_count)
        micro_pos = ms["micro_pos"]
        if micro_pos <= 6:
            return self.base_lr
        elif micro_pos == 7:
            return self.base_lr * SQRT_PHI
        elif micro_pos == 10:
            return self.base_lr * PHI_INV
        return self.base_lr


# ============================================================
# Utility
# ============================================================

def print_scale_structure(dim: int):
    fg = FractalGrouping(dim)
    print(fg.summary())
    print()

    print("Micro-block roles:")
    for i in range(min(fg.num_micro_blocks, 26)):
        role = fg.get_block_role(i)
        start, end = fg.micro_blocks[i]
        marker = ""
        if role == "rest":
            marker = " <- REST HUB (small-world)"
        elif role == "bridge":
            marker = " -> BRIDGE (-> next Seed)"
        elif role == "seed":
            marker = " * SEED (<- prev Bridge)"
        elif role == "flip":
            marker = " ! FLIP (exp->contr)"

        meso_idx = i // CYCLE
        micro_in_meso = (i % CYCLE) + 1
        print(f"  Block {i:2d} [{start:3d}:{end:3d}] "
              f"Meso[{meso_idx}].Micro[{micro_in_meso:2d}] "
              f"{role:12s}{marker}")

    if fg.meso_bridge_seed_pairs:
        print(f"\nMeso Bridge->Seed pairs ({len(fg.meso_bridge_seed_pairs)}):")
        for i, pair in enumerate(fg.meso_bridge_seed_pairs):
            b = pair["bridge_dims"]
            s = pair["seed_dims"]
            print(f"  Meso B->S {i}: Bridge[{b[0]}:{b[1]}] -> Seed[{s[0]}:{s[1]}]")


if __name__ == "__main__":
    print("=" * 70)
    print("  UFRF Holonomic Multi-Scale Structure v2")
    print("  (Empirical: 30.55% meso, 23.18% macro, net ~= phi)")
    print("=" * 70)
    print()

    print("Scales:")
    print(f"  Micro: {SCALE_1} positions,  flip at {FLIP_1}")
    print(f"  Meso:  {SCALE_2} positions, flip at {FLIP_2}")
    print(f"  Macro: {SCALE_3} positions, flip at {FLIP_3}")
    print()

    print_scale_structure(780)
    print()

    print("Multi-scale positions at key steps:")
    for step in [1, 7, 10, 13, 127, 130, 169, 1267]:
        ms = get_multiscale_position(step)
        rest_str = f" REST x{ms['rest_depth']}" if ms['any_rest'] else ""
        bridge_str = " BRIDGE" if ms['any_bridge'] else ""
        print(f"  Step {step:5d}: "
              f"micro[{ms['micro_pos']:2d}]={ms['micro_phase']:11s} "
              f"meso[{ms['meso_pos']:3d}] "
              f"sqrt_phi^depth={ms['sqrt_phi_weight']:.3f}"
              f"{rest_str}{bridge_str}")
