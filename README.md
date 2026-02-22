# UFRF SpargeAttention Empirical Validation
**Replicating the Positional Counting Manifold (Anthropic arXiv:2601.04480v1)**

This standalone repository contains the code and replication paper validating the **UFRFSpargeAttention** geometric framework against the positional counting observations identified by Anthropic's interpretability team.

## Overview
As demonstrated by Anthropic, large language models naturally develop internal, geometric manifolds to represent discrete structural tasks, such as line-breaking and positional counting. 

Our hypothesis: If we *prescriptively engineer* these specific geometric manifolds into an attention scheduler (via the 13-stage UFRF mathematical framework), we can achieve massive Top-K/Top-P dynamic sparsity without degrading performance, recovering the theoretical efficiency ceilings observed by the SpargeAttention authors.

## Replication Contents
- `UFRF_Anthropic_Manifolds_Validation.md`: The detailed formal write-up of our hypothesis, methodology, and empirical findings.
- `docs/`: Source references including the UFRF mathematics breakdown, SpargeAttention schedules, and Anthropic's paper.
- `ufrf_rjf/`: The PyTorch source code for the dynamic `UFRFSpargeAttention` and `HolonomicFlowBlock` modules.

### Running the Validation
You can independently reproduce the geometric counting verification locally.

1. **Generate the Synthethic Constraint Task:**
   `python3 generate_counting_data.py`
   *(Generates fixed-width line-breaking text where a `\n` invariably occurs at $W=40$. Modeler must form a counting manifold to predict the wrap).*

2. **Test Hardware Sparsity Ceilings:**
   `python3 run_sparge_test.py`
   *(Traces the geometric breathing parameters of the attention heads across a 13-step macro-cycle).*

3. **Train the Comparative Models:**
   `python3 train_counting_model.py`
   *(Simultaneously trains a full $O(N^2)$ dense attention baseline and the >95% sparse `UFRFSparge` model, proving identical cross-entropy loss floors).*

## Contact
Please review `UFRF_Anthropic_Manifolds_Validation.md` for a complete breakdown of the empirical results proving that the 13-cycle mathematical breathing map corresponds perfectly to the empirical positional/counting manifold.
