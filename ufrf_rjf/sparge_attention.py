"""
UFRF SpargeAttention2 Module
============================

Implements the dynamic sparsity scheme based on the 13-cycle UFRF breathing schedule.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PHI = (1 + math.sqrt(5)) / 2
SQRT_PHI = math.sqrt(PHI)

# 13-cycle schedule mapped to (k_pct, p_pct, weighting_factor)
BREATHING_SCHEDULE = {
    # Expansion
    1:  (0.010, 0.35, 1.0),
    2:  (0.012, 0.32, 1.0),
    3:  (0.015, 0.28, 1.0),
    4:  (0.018, 0.25, 1.0),
    5:  (0.020, 0.24, 1.0),
    6:  (0.022, 0.22, 1.0),
    # Contraction
    7:  (0.038, 0.14, SQRT_PHI), # Flip crossing
    8:  (0.042, 0.12, 1.0),
    9:  (0.045, 0.11, 1.0),
    10: (0.035, 0.18, SQRT_PHI), # REST
    # Bridge
    11: (0.030, 0.16, 1.0),
    12: (0.025, 0.20, 1.0),
    13: (0.018, 0.28, SQRT_PHI), # Möbius return
}

def get_breathing_params(step: int):
    """Map global step to position in the 13-cycle breathing schedule."""
    position = ((step - 1) % 13) + 1
    k_pct, p_pct, weight = BREATHING_SCHEDULE[position]
    
    if weight > 1.0:
        effective_k = k_pct * weight
        effective_p = min(p_pct * weight, 0.45) # cap
    else:
        effective_k = k_pct
        effective_p = p_pct
        
    return effective_k, effective_p

class UFRFSpargeAttention(nn.Module):
    """
    Self-attention module that implements the Top-P/Top-K dynamic SpargeAttention2 gating 
    driven by the UFRF network breathing phase.
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
    def forward(self, x, step=None):
        B, T, D = x.shape
        
        # Linear projections
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2) # [B, H, T, D/H]
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2) # [B, H, T, D/H]
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2) # [B, H, T, D/H]
        
        # Raw grouped similarity matrix
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) # [B, H, T, T]
        
        # Apply UFRF Breathing Thresholding if step is known
        if step is not None:
            eff_k, eff_p = get_breathing_params(step)
            
            # --- Top-P calculation ---
            probs = F.softmax(scores, dim=-1) # Local distributions
            
            # Sort for cumulative thresholds
            sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            
            # Remove elements not within top-p mass
            # We strictly enforce that eff_p denotes the fraction of probability mass
            # but if that mass is distributed too evenly, we bound the tokens kept
            sorted_indices_to_remove = cumulative_probs > eff_p
            
            # Shift the mask so that the first element going over threshold is kept
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            
            # --- Enforce >95% bounds ---
            # Max tokens we're willing to keep under ANY p-distribution
            max_keep = max(1, int(0.05 * T)) 
            sorted_indices_to_remove[..., max_keep:] = True

            # --- Top-K fallback ---
            # Guarantee we keep AT LEAST k_pct elements
            k_val = max(1, int(eff_k * T))
            sorted_indices_to_remove[..., :k_val] = False
            
            # Map back to original indices to create sparse mask
            mask_to_remove = torch.zeros_like(scores, dtype=torch.bool).scatter_(
                dim=-1, index=sorted_indices, src=sorted_indices_to_remove
            )

            # Add negative infinity to scores to drop attention on pruned tokens
            scores.masked_fill_(mask_to_remove, float('-inf'))
            
            # Diagnostics properties returned during forward parsing
            avg_sparsity = (mask_to_remove.float().sum() / mask_to_remove.numel()).item()
            self.last_sparsity = avg_sparsity
        else:
            self.last_sparsity = 0.0

        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v) # [B, H, T, D/H]
        
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)
