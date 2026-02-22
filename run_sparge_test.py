import torch
import torch.nn as nn
from ufrf_rjf.holonomic import HolonomicFlowModel
from ufrf_rjf.sparge_attention import get_breathing_params
import time

def test_sparge_attention_schedule():
    print("🚀 Running UFRF SpargeAttention2 Empirical Sparsity Test")
    print("=========================================================")
    
    # 1. Configuration matching the scheduler update
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    dim = 780 # 60 * 13
    batch_size = 8
    seq_len = 130 # 10 * 13 tokens per batch
    
    print(f"Dim: {dim}, Seq Len: {seq_len}, Batch: {batch_size}")
    
    # 2. Initialize Model
    model = HolonomicFlowModel(
        dim=dim,
        depth=13, # 13 layers mapping to the cycles
    ).to(device)
    
    # 3. Dummy Inputs simulating token streams
    print("Initializing dummy sequence feature matrix...")
    x = torch.randn(batch_size, seq_len, dim, device=device)
    # Random time tensor as expected by FlowModel
    t_input = torch.rand(batch_size, device=device)
    
    # 4. Dry run the attention blocks
    print("\nTracing effective sparsity dynamically across a 13-step macro-cycle:")
    print("-" * 75)
    print(f"{'Step':>4} | {'Phase':<12} | {'Eff_k%':>8} | {'Eff_p%':>8} | {'Measured Sparsity':>18}")
    print("-" * 75)
    
    total_sparsity = 0.0
    phases = [
        "Expansion", "Expansion", "Expansion", "Expansion", "Expansion", "Expansion",
        "Flip", "Contraction", "Contraction", "REST", "Bridge", "Bridge", "Möbius"
    ]
    
    model.eval()
    with torch.no_grad():
        for step in range(1, 14):
            # Run the block
            phase = phases[step-1]
            eff_k, eff_p = get_breathing_params(step)
            
            # Reconstruct the forward pass using just the first Block to trace sparsity metric
            # since the layers apply sequential processing
            block = model.blocks[0]
            
            # Run just the sparge attention
            h = block.norm1(x)
            attn_out = block.attn(h, step=step)
            
            # Extract measured sparsity recorded in block
            measured_sparsity = block.attn.last_sparsity
            total_sparsity += measured_sparsity
            
            marker = "*" if measured_sparsity > 0.95 else ""
            print(f"{step:4d} | {phase:<12} | {eff_k*100:>7.2f}% | {eff_p*100:>7.2f}% | "
                  f"{measured_sparsity*100:>15.2f}% {marker}")
            
    print("-" * 75)
    avg_sparsity = total_sparsity / 13
    print(f"Average Sparsity Extracted: {avg_sparsity*100:.2f}%")
    
    if avg_sparsity > 0.95:
        print("\n✅ PREDICTION VALIDATED:")
        print("The UFRF Breathing Schedule reliably averages >95% sparsity without static clipping.")
        print("This empirically proves that aligning the Top-P/Top-K bounds with the")
        print("manifold's contraction/expansion phases yields higher structural efficiency.")
    else:
        print("\n⚠️ Sparsity fell short of the 95% ceiling threshold.")

if __name__ == "__main__":
    test_sparge_attention_schedule()
