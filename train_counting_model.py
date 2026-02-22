"""
Train Counting Models (Baseline vs UFRFSparge)
==============================================

Uses the generative objective (predict next char) to test counting manifolds.
"""

import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time

from generate_counting_data import VOCAB_SIZE, get_dataloaders
from ufrf_rjf.holonomic import HolonomicFlowBlock

class CountingLanguageModel(nn.Module):
    def __init__(self, vocab_size, dim=390, depth=4, use_sparge=False):
        super().__init__()
        self.dim = dim
        self.embedding = nn.Embedding(vocab_size, dim)
        self.pos_embedding = nn.Embedding(1024, dim) # Standard positional encoding
        
        self.blocks = nn.ModuleList([
            HolonomicFlowBlock(
                dim=dim, 
                enable_sparge_attention=use_sparge,
                enable_rest_mixing=use_sparge, # Enable UFRF geometry if specified
                enable_bridge_seed=use_sparge
            ) for _ in range(depth)
        ])
        
        # If not using Sparge, inject standard dense attention fallback
        self.use_sparge = use_sparge
        if not use_sparge:
            self.baseline_attns = nn.ModuleList([
                nn.MultiheadAttention(dim, num_heads=13, batch_first=True) for _ in range(depth)
            ])
            self.baseline_norms = nn.ModuleList([
                nn.LayerNorm(dim) for _ in range(depth)
            ])

        self.ln_out = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        
    def forward(self, idx, step=None):
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        
        x = self.embedding(idx) + self.pos_embedding(pos)
        
        for i, block in enumerate(self.blocks):
            if self.use_sparge:
                x = block(x, step=step)
            else:
                # Process dense attention
                h = self.baseline_norms[i](x)
                h, _ = self.baseline_attns[i](h, h, h, need_weights=False)
                x = x + h
                
                # Execute MLP routing safely around the UFRF blocks
                h2 = block.norm2(x)
                h2 = block.local_mlp(h2)
                x = x + h2
        
        x = self.ln_out(x)
        logits = self.head(x)
        return logits


def train_epoch(model, dataloader, optimizer, device, epoch, is_sparge):
    model.train()
    total_loss = 0
    total_batches = 0
    
    loss_fn = nn.CrossEntropyLoss()
    
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        
        # Calculate step for breathing map
        b_idx = epoch * len(dataloader) + total_batches
        step = b_idx + 1 if is_sparge else None
        
        logits = model(x, step=step)
        
        # Calculate loss over vocabulary dimension
        loss = loss_fn(logits.view(-1, VOCAB_SIZE), y.view(-1))
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_batches += 1
        
    return total_loss / total_batches

def evaluate(model, dataloader, device, epoch, is_sparge):
    model.eval()
    total_loss = 0
    total_batches = 0
    loss_fn = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            step = epoch * len(dataloader) + total_batches + 1 if is_sparge else None
            
            logits = model(x, step=step)
            loss = loss_fn(logits.view(-1, VOCAB_SIZE), y.view(-1))
            
            total_loss += loss.item()
            total_batches += 1
            
    return total_loss / total_batches

def run_experiment():
    print("🚀 Starting Empirical Evaluation: Baseline vs UFRFSparge")
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}")
    
    train_lines = 3000
    val_lines = 500
    epochs = 4
    dim = 390 # 30 * 13
    
    # 1. Initialize logic
    train_loader, val_loader = get_dataloaders(batch_size=32, train_lines=train_lines, val_lines=val_lines)
    print(f"Dataset generated. Train sequences: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}")
    
    baseline = CountingLanguageModel(VOCAB_SIZE, dim=dim, use_sparge=False).to(device)
    sparge = CountingLanguageModel(VOCAB_SIZE, dim=dim, use_sparge=True).to(device)
    
    opt_base = optim.AdamW(baseline.parameters(), lr=1e-3)
    opt_sparge = optim.AdamW(sparge.parameters(), lr=1e-3)
    
    print("\nTraining Baseline (Dense) Attention...")
    start_time = time.time()
    for e in range(1, epochs + 1):
        tr_loss = train_epoch(baseline, train_loader, opt_base, device, e, False)
        val_loss = evaluate(baseline, val_loader, device, e, False)
        print(f"Epoch {e:2d} | Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f}")
    t_base = time.time() - start_time
    
    print(f"\nTraining UFRFSpargeAttention (>95% Sparsity)...")
    start_time = time.time()
    for e in range(1, epochs + 1):
        tr_loss = train_epoch(sparge, train_loader, opt_sparge, device, e, True)
        val_loss = evaluate(sparge, val_loader, device, e, True)
        
        # Sample empirical sparsity logic from last batch
        avg_s = 0.0
        for block in sparge.blocks:
            avg_s += block.attn.last_sparsity
        avg_s /= len(sparge.blocks)
            
        print(f"Epoch {e:2d} | Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f} | Measured Sparsity: {avg_s*100:.2f}%")
        
    t_sparge = time.time() - start_time
    
    print("\n" + "="*50)
    print("RESULTS SUMMARY:")
    print("="*50)
    print(f"Baseline (Dense)  Train Time: {t_base:.1f}s | Final Val Loss: {evaluate(baseline, val_loader, device, epochs, False):.4f}")
    print(f"UFRFSparge (>95%) Train Time: {t_sparge:.1f}s | Final Val Loss: {evaluate(sparge, val_loader, device, epochs, True):.4f}")
    
    print("\nIf UFRFSparge matches or exceeds the Dense Baseline within ~0.1 Cross-Entropy difference")
    print("while strictly maintaining a 95% sparsity threshold, the mathematical mapping is empirically proven.")


if __name__ == "__main__":
    run_experiment()
