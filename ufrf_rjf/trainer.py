"""
UFRF-RJF Training Loop
======================

Full training loop with:
  - 13-epoch breathing cycle structure
  - √φ-weighted transitions at critical positions
  - Macro-reset every 13 epochs
  - Harmonic batch processing
  - Cycle-aware logging
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import os
import json
from typing import Optional, Dict, Any

from .constants import (
    CYCLE, SQRT_PHI, TAU_CEILING,
    get_cycle_position, SQRT_PHI_POSITIONS,
)
from .config import UFRFConfig, validate_config
from .rjf_core import (
    UFRFRiemannianFlowMatcher,
    HarmonicProjection,
    get_ufrf_lr_schedule,
    ufrf_rjf_sample,
)


class UFRFTrainer:
    """
    UFRF-constrained RJF Trainer.
    
    Manages the full training loop with geometric cycle awareness.
    
    Usage:
        config = UFRFConfig(...)
        trainer = UFRFTrainer(config, model, dataloader)
        trainer.train()
    """
    
    def __init__(
        self,
        config: UFRFConfig,
        model: nn.Module,
        train_loader: DataLoader,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config
        
        # Optimized device selection for Mac/Linux/Windows
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = device
        
        print(f"🚀 Initializing UFRFTrainer on device: {self.device}")
        
        # Validate config
        assert validate_config(config), "Config validation failed! Check sacred parameters."
        
        # Model setup
        self.model = model.to(self.device)
        self.harmonic_proj = HarmonicProjection(config.encoder_dim, config.hidden_dim).to(self.device)
        
        self.train_loader = train_loader
        
        # Optimizer
        all_params = list(self.model.parameters()) + list(self.harmonic_proj.parameters())
        self.optimizer = optimizer or torch.optim.Adam(
            all_params,
            lr=config.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.0,
        )
        
        # EMA
        self.ema_decay = config.ema_decay
        self.ema_params = {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
        }
        
        # Flow matcher
        self.flow_matcher = UFRFRiemannianFlowMatcher(
            use_ufrf_jacobi=config.use_ufrf_jacobi,
            logit_normal_mu=config.logit_normal_mu,
            logit_normal_sigma=config.logit_normal_sigma,
            time_shift=config.time_shift,
        )
        
        # Logging
        self.log_history = []
        self.step_history = []
        self._saved_params = {}
        self.total_steps = 0
    
    def update_ema(self):
        """Update exponential moving average of model parameters."""
        for name, param in self.model.named_parameters():
            if name in self.ema_params:
                self.ema_params[name].mul_(self.ema_decay).add_(
                    param.data, alpha=1 - self.ema_decay
                )
    
    def load_ema(self):
        """Load EMA parameters into model (for inference)."""
        self._saved_params = {}
        for name, param in self.model.named_parameters():
            self._saved_params[name] = param.data.clone()
            param.data.copy_(self.ema_params[name])
    
    def restore_params(self):
        """Restore original parameters after EMA inference."""
        for name, param in self.model.named_parameters():
            if name in self._saved_params:
                param.data.copy_(self._saved_params[name])
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train one epoch with UFRF cycle awareness and per-step logging.
        """
        self.model.train()
        
        cycle_info = get_cycle_position(epoch)
        lr = get_ufrf_lr_schedule(self.optimizer, epoch, self.config.learning_rate)
        
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            step_t0 = time.time()
            self.total_steps += 1
            
            # Handle different batch formats
            if isinstance(batch, (list, tuple)):
                features = batch[0].to(self.device)
                labels = batch[1].to(self.device) if len(batch) > 1 else None
            elif isinstance(batch, dict):
                features = batch["features"].to(self.device)
                labels = batch.get("labels", None)
                if labels is not None:
                    labels = labels.to(self.device)
            else:
                features = batch.to(self.device)
                labels = None
            
            # Project to harmonic dimension if needed
            features = self.harmonic_proj.encode(features)
            
            # Compute loss
            self.optimizer.zero_grad()
            loss = self.flow_matcher.training_step(
                self.model, features, epoch, labels
            )
            
            # Gradient clipping
            loss.backward()
            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip
                )
            
            self.optimizer.step()
            self.update_ema()
            
            step_loss = loss.item()
            total_loss += step_loss
            num_batches += 1
            step_time = time.time() - step_t0
            
            # PER-STEP LOGGING (Requested for Möbius transition analysis)
            self.step_history.append({
                "step": self.total_steps,
                "epoch": epoch,
                "cycle_pos": cycle_info["position"],
                "phase": cycle_info["phase"],
                "loss": step_loss,
                "is_rest": cycle_info["phase"] == "rest",
                "time": step_time,
                "items_sec": features.shape[0] / step_time if step_time > 0 else 0
            })
        
        avg_loss = total_loss / max(num_batches, 1)
        
        metrics = {
            "epoch": epoch,
            "loss": avg_loss,
            "lr": lr,
            "cycle_num": cycle_info["cycle_num"],
            "cycle_position": cycle_info["position"],
            "phase": cycle_info["phase"],
            "sqrt_phi_active": cycle_info["sqrt_phi_weight"],
            "is_macro_reset": cycle_info["is_macro_reset"],
        }
        
        return metrics
    
    def train(self):
        """
        Full UFRF-RJF training loop.
        
        Runs for config.num_epochs with 13-cycle structure.
        """
        print(self.config.summary())
        print()
        
        for epoch in range(1, self.config.num_epochs + 1):
            t0 = time.time()
            
            metrics = self.train_epoch(epoch)
            elapsed = time.time() - t0
            
            metrics["time_s"] = elapsed
            self.log_history.append(metrics)
            
            # Logging
            cycle_info = get_cycle_position(epoch)
            phase_marker = {
                "expansion": "▲",
                "flip": "⚡",
                "contraction": "▼",
                "rest": "◉",
                "bridge": "→",
            }[cycle_info["phase"]]
            
            sqrt_phi_marker = f" [√φ={SQRT_PHI:.3f}]" if cycle_info["sqrt_phi_weight"] else ""
            
            print(
                f"Epoch {epoch:3d}/{self.config.num_epochs} "
                f"[C{cycle_info['cycle_num']+1}:{cycle_info['position']:2d}/{CYCLE}] "
                f"{phase_marker} "
                f"Loss: {metrics['loss']:.4f}  "
                f"LR: {metrics['lr']:.2e}"
                f"{sqrt_phi_marker}"
                f"  ({elapsed:.1f}s)"
            )
            
            # Macro-reset at position 13
            if cycle_info["is_macro_reset"]:
                print(f"  ◉ MACRO-RESET: Cycle {cycle_info['cycle_num']+1} complete. "
                      f"EMA snapshot saved.")
                self._save_checkpoint(epoch, metrics)
            
            # Theoretical ceiling warning
            if metrics["loss"] < 0.01:
                est_quality = 1.0 - metrics["loss"]
                if est_quality > TAU_CEILING:
                    print(f"  ⚠️  Approaching τ ceiling ({TAU_CEILING*100:.2f}%). "
                          f"Diminishing returns expected.")
        
        print("\n" + "=" * 60)
        print("  Training complete.")
        print(f"  Final loss: {self.log_history[-1]['loss']:.4f}")
        print(f"  Macro-cycles completed: {self.config.num_macro_cycles}")
        print("=" * 60)
    
    def _save_checkpoint(self, epoch: int, metrics: Dict[str, Any]):
        """Save checkpoint at macro-reset boundaries."""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        
        cycle_num = get_cycle_position(epoch)["cycle_num"] + 1
        path = os.path.join(
            self.config.checkpoint_dir,
            f"ufrf_rjf_cycle{cycle_num:03d}_epoch{epoch:04d}.pt"
        )
        
        torch.save({
            "epoch": epoch,
            "cycle_num": cycle_num,
            "model_state_dict": self.model.state_dict(),
            "ema_params": self.ema_params,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "harmonic_proj_state_dict": self.harmonic_proj.state_dict(),
            "metrics": metrics,
            "config": {
                "batch_size": self.config.batch_size,
                "hidden_dim": self.config.hidden_dim,
                "num_epochs": self.config.num_epochs,
                "encoder": self.config.encoder,
            },
        }, path)
    
    @torch.no_grad()
    def generate(
        self,
        num_samples: int,
        class_labels: Optional[torch.Tensor] = None,
        use_ema: bool = True,
    ) -> torch.Tensor:
        """
        Generate samples using trained model.
        
        Uses EMA parameters and geodesic integration with
        φ-scaled projection radius.
        """
        if use_ema:
            self.load_ema()
        
        self.model.eval()
        
        samples = ufrf_rjf_sample(
            model=self.model,
            num_samples=num_samples,
            dim=self.config.hidden_dim,
            num_steps=self.config.num_sample_steps,
            intrinsic_radius=self.config.intrinsic_radius,
            class_labels=class_labels,
            device=self.device,
            cfg_scale=self.config.guidance_scale,
        )
        
        # Project back to encoder dimension
        samples = self.harmonic_proj.decode(samples)
        
        if use_ema:
            self.restore_params()
        
        self.model.train()
        return samples
    
    def save_log(self, path: Optional[str] = None):
        """Save training log as JSON."""
        path = path or os.path.join(self.config.output_dir, "training_log.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({
                "epochs": self.log_history,
                "steps": self.step_history
            }, f, indent=2)
