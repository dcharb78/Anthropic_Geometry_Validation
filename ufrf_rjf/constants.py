"""
UFRF Sacred Constants
=====================
These values are derived from geometric first principles.
They are NOT hyperparameters. Do NOT tune them.

See docs/SACRED_PARAMETERS.md for full explanation.
"""

import math

# ============================================================
# FUNDAMENTAL CONSTANTS — NEVER CHANGE
# ============================================================

# The breathing cycle length (tesseract completion: 12+1)
CYCLE = 13

# Golden ratio and derived constants
PHI = (1 + math.sqrt(5)) / 2          # φ ≈ 1.6180339887
SQRT_PHI = math.sqrt(PHI)              # √φ ≈ 1.2720196495
PHI_INV = 1.0 / PHI                    # φ⁻¹ ≈ 0.6180339887
PHI_INV_CUBED = PHI_INV ** 3           # φ⁻³ ≈ 0.2360679775 (ground state St)

# Manifold ceiling for 2-manifold process
TAU = 1.0 / (2 * CYCLE * PHI)          # τ ≈ 0.02369 → ceiling = 1 - τ ≈ 97.63%
TAU_CEILING = 1.0 - TAU                # ≈ 0.9763

# Higher manifold ceilings
TAU_3M = 1.0 / (3 * CYCLE * PHI)       # 3-manifold ceiling component
TAU_5M = 1.0 / (5 * CYCLE * PHI)       # 5-manifold ceiling component
CEILING_2M = 1.0 - TAU                 # ≈ 97.63%
CEILING_3M = 1.0 - TAU_3M              # ≈ 98.42%
CEILING_5M = 1.0 - TAU_5M              # ≈ 99.05%

# Fine structure constant from geometry
ALPHA_INV = 4 * math.pi**3 + math.pi**2 + math.pi  # ≈ 137.036

# Critical flip point
FLIP_POINT = CYCLE / 2.0               # 6.5

# ============================================================
# CYCLE STRUCTURE — Positions within the 13-cycle
# ============================================================

# Internal log structure
LOG1_POSITIONS = [1, 2, 3]              # LINEAR phase
LOG1_CHECKPOINT = 4                     # Completes 3D of Log1
LOG2_POSITIONS = [4, 5, 6]              # CURVED phase
LOG2_CHECKPOINT = 7                     # Completes 3D of Log2
LOG3_POSITIONS = [7, 8, 9]              # CUBED phase
REST_POSITION = 10                      # REST hub (√φ enhanced)
BRIDGE_POSITIONS = [11, 12, 13]         # Bridge → next Seed

# All checkpoint/transition positions that get √φ weighting
SQRT_PHI_POSITIONS = {
    6: "pre-flip (expansion end)",
    7: "post-flip (contraction start)",
    10: "REST hub",
    13: "Möbius transition",
}

# Expansion and contraction phases
EXPANSION_PHASE = list(range(1, 7))     # Positions 1-6
CONTRACTION_PHASE = list(range(7, 14))  # Positions 7-13


# ============================================================
# HARMONIC VALIDATORS — Use these to check parameters
# ============================================================

def is_harmonic(value: int) -> bool:
    """Check if a value is divisible by the breathing cycle."""
    return value % CYCLE == 0


def nearest_harmonic(value: int, direction: str = "up") -> int:
    """
    Find nearest value divisible by CYCLE.
    
    Args:
        value: The target value
        direction: "up" rounds up, "down" rounds down, "nearest" picks closest
    """
    if value % CYCLE == 0:
        return value
    if direction == "up":
        return value + (CYCLE - value % CYCLE)
    elif direction == "down":
        return value - (value % CYCLE)
    else:  # nearest
        up = value + (CYCLE - value % CYCLE)
        down = value - (value % CYCLE)
        return up if (up - value) <= (value - down) else down


def validate_batch_size(batch_size: int) -> int:
    """Validate and correct batch size to be harmonic."""
    if not is_harmonic(batch_size):
        corrected = nearest_harmonic(batch_size)
        print(f"⚠️  Batch size {batch_size} is not harmonic (not divisible by {CYCLE}).")
        print(f"   Correcting to {corrected}.")
        return corrected
    return batch_size


def validate_dimension(dim: int, name: str = "dimension") -> int:
    """Validate and correct a dimension to be harmonic."""
    if not is_harmonic(dim):
        corrected = nearest_harmonic(dim)
        print(f"⚠️  {name} = {dim} is not harmonic.")
        print(f"   Correcting to {corrected} ({corrected // CYCLE}×{CYCLE}).")
        return corrected
    return dim


def validate_epochs(epochs: int) -> int:
    """Validate and correct epoch count to be harmonic."""
    if not is_harmonic(epochs):
        corrected = nearest_harmonic(epochs)
        print(f"⚠️  Epoch count {epochs} is not harmonic.")
        print(f"   Correcting to {corrected} ({corrected // CYCLE}×{CYCLE}).")
        return corrected
    return epochs


def get_cycle_position(epoch: int) -> dict:
    """
    Get the position within the current 13-cycle for a given epoch.
    
    Returns dict with:
        - position: 1-13 position in current cycle
        - cycle_num: which macro-cycle we're in (0-indexed)
        - phase: 'expansion', 'flip', 'contraction', 'rest', or 'bridge'
        - sqrt_phi_weight: whether this position gets √φ enhancement
    """
    cycle_num = (epoch - 1) // CYCLE
    position = ((epoch - 1) % CYCLE) + 1  # 1-indexed

    if position <= 6:
        phase = "expansion"
    elif position == 7:
        phase = "flip"
    elif position <= 9:
        phase = "contraction"
    elif position == 10:
        phase = "rest"
    else:
        phase = "bridge"

    apply_sqrt_phi = position in SQRT_PHI_POSITIONS

    return {
        "epoch": epoch,
        "position": position,
        "cycle_num": cycle_num,
        "phase": phase,
        "sqrt_phi_weight": apply_sqrt_phi,
        "sqrt_phi_value": SQRT_PHI if apply_sqrt_phi else 1.0,
        "is_checkpoint": position in {LOG1_CHECKPOINT, LOG2_CHECKPOINT, REST_POSITION, CYCLE},
        "is_macro_reset": position == CYCLE,
    }


def optimal_projection_radius(intrinsic_radius: float) -> float:
    """
    Compute the optimal projection radius for inference.
    R_optimal = R_intrinsic × φ
    
    For DINOv2-B: R_intrinsic ≈ 27.7 → R_optimal ≈ 44.8
    """
    return intrinsic_radius * PHI


# ============================================================
# HARMONIC BATCH SIZES — Pre-computed reference
# ============================================================

HARMONIC_BATCH_SIZES = [CYCLE * n for n in range(1, 201) if CYCLE * n <= 2600]
# First few: 13, 26, 39, 52, 65, 78, 91, 104, 117, 130, ...
# Key ones:  260 (20×13), 520 (40×13), 780 (60×13), 1040 (80×13)

HARMONIC_EPOCHS = [CYCLE * n for n in range(1, 31)]
# 13, 26, 39, 52, 65, 78, 91, 104, 117, 130, 143, 156, 169, 182, 195, ...

HARMONIC_SAMPLE_STEPS = [CYCLE * n for n in range(1, 11)]
# 13, 26, 39, 52, 65, 78, 91, 104, 117, 130


if __name__ == "__main__":
    print("UFRF Sacred Constants")
    print("=" * 50)
    print(f"  CYCLE          = {CYCLE}")
    print(f"  PHI            = {PHI:.10f}")
    print(f"  √φ             = {SQRT_PHI:.10f}")
    print(f"  τ ceiling      = {TAU_CEILING:.4f} ({TAU_CEILING*100:.2f}%)")
    print(f"  α⁻¹            = {ALPHA_INV:.3f}")
    print(f"  Flip point     = {FLIP_POINT}")
    print()
    print("Harmonic batch sizes (≤2600):")
    key_batches = [b for b in HARMONIC_BATCH_SIZES if b in {260, 520, 780, 1040, 1300, 1560, 2080, 2600}]
    print(f"  Key: {key_batches}")
    print()
    print("Harmonic epoch counts:")
    print(f"  {HARMONIC_EPOCHS}")
    print()
    print(f"DINOv2-B optimal radius: {optimal_projection_radius(27.7):.1f}")
