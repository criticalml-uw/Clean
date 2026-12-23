# Clean: Second-order LLM Training at Linear Memory Cost via Nyström Sketching

Official implementation of **Clean** and **Q-Clean** ([arXiv:2610.04204](https://arxiv.org/abs/2610.04204)).

Clean is a second-order optimizer whose left and right Kronecker preconditioners are replaced by
rank-*r* randomized Nyström approximations, reducing optimizer memory from **quadratic to linear** in
the layer dimensions. Gradient components outside the low-rank subspaces are not discarded: they are
reintegrated through a lightweight *compensation* path, so curvature beyond the sketch is preserved.
**Q-Clean** additionally stores eigenbases and moments in 8 bits, cutting optimizer state by more
than 50% relative to Muon.

| LLaMA-350M (7.3B tokens) | Val. PPL ↓ | Opt. Mem. |
|---|---|---|
| AdamW | 19.63 | 1.40G |
| SOAP | 15.12 | 7.64G |
| Muon | 16.97 | 0.83G |
| ALSO | **15.36** | 1.30G |
| **Clean** | <ins>15.87</ins> | 1.25G |
| **Q-Clean** | 16.44 | **0.38G** |

Among low-rank methods, **bold** marks the best result and <ins>underline</ins> the second best.

## How it works

For each weight matrix `G ∈ ℝ^{m×n}` (every `T` steps):

1. **Sketch.** Maintain EMAs of `GGᵀ` and `GᵀG` implicitly and approximate their top-*r* eigenpairs
   `(U_L, Λ_L)`, `(U_R, Λ_R)` with a randomized Nyström sketch (oversampling `p`, one power iteration,
   warm-started from the previous basis). Only the `m×r` and `n×r` bases are stored, never `m×m` / `n×n`.
2. **Precondition in the subspace.** Rotate the gradient into the eigenbasis,
   `S = U_Lᵀ G U_R` (`r×r`), and apply an Adam update there in the low-rank subspace.
3. **Compensate off-subspace.** The residual splits into three blocks:
   `A = (I−U_LU_Lᵀ) G U_R`, `B = U_Lᵀ G (I−U_RU_Rᵀ)`, `C` = the rest.
4. **Refresh.** When the bases change, moments are transported onto the new frame.

1-D parameters (norms, biases) and matrices larger than `--max_precond_dim` receive plain Adam updates.

**Q-Clean** keeps the same algorithm and quantizes the state:

| State | Format |
|---|---|
| Eigenbases `U_L`, `U_R` | INT8 linear, group 256 with stochastic rounding |
| First moments (including `M_A`, `M_B`) | INT8 linear, group 256 with stochastic rounding |
| Second moments | INT8 dynamic block-wise (bitsandbytes), block 256 |
| Eigenvalues, pooled second moments | kept in original precision |

## Repository layout

```
optimizer/
  clean.py          # Clean optimizer
  qclean.py         # Q-Clean (quantized state)
  nystrom.py        # randomized Nyström approximation eigen-approximation (stable, shifted, float64)
  quantization.py   # INT8/INT4 group-wise linear quantization with stochastic rounding
pretrain.py         # LLaMA pre-training on C4
peft_pretraining/   # LLaMA model, C4 dataloader, schedulers
configs/            # LLaMA configs: 60M … 13B
scripts_refactor/   # launch scripts reproducing the 350M results
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # tested with torch 2.11, transformers 5.8, datasets 4.8
```

Optional `.env` at the repo root (read automatically; shell exports take precedence):

```
WANDB_ENTITY=<your-entity>
WANDB_PROJECT=<your-project>
C4_DIR=/path/to/c4/en     # local c4-{train,validation}.*.json.gz; omit to stream from HuggingFace
```

## Using the optimizer

```python
from optimizer.clean import Clean

opt = Clean(model.parameters(), betas=(0.95, 0.95), eps=1e-4, weight_decay=0.1,
            rank=256, oversample=8, power_iters=1, precondition_frequency=10,
            max_precond_dim=4096, compensation="thin", comp_gamma=1.01)
```

```python
from optimizer.qclean import QClean

opt = QClean(model.parameters(), betas=(0.95, 0.95), eps=1e-4, weight_decay=0.1,
             rank=256, oversample=8, power_iters=1, precondition_frequency=10,
             max_precond_dim=4096, compensation="thin", comp_gamma=1.01,
             quantize_q=True, quantize_gg=False, quantize_m=True, quantize_v=True)
```

> `max_precond_dim` must be at least the largest matrix dimension you want preconditioned
> (e.g. ≥ 5461 for LLaMA-1.3B); larger matrices silently fall back to Adam.

## Reproducing the paper (LLaMA-350M)

```bash
torchrun --nproc_per_node=4 pretrain.py \
  --model_config configs/llama_350m.json --optimizer clean \
  --lr 4.4e-3 --beta1 0.95 --beta2 0.95 --weight_decay 0.1 --grad_clipping 1.0 \
  --batch_size 32 --total_batch_size 4096 --max_length 1024 --dtype bf16 \
  --num_training_steps 1750 --warmup_steps 175 --scheduler cosine --min_lr_ratio 0.1 \
  --rank 256 --nystrom_oversample 8 --nystrom_power_iters 1 --subspace_update_interval 0 \
  --precondition_frequency 10 --max_precond_dim 4096 \
  --compensation thin --comp_gamma 1.01 \
  --eval_every 250 --save_every 100 --save_dir results/checkpoints/clean_350m
```

For Q-Clean use `--optimizer qclean --quantize_q --quantize_m --quantize_v`.
Ready-made launch scripts (4×H100, ~6.5 h) are in `scripts_refactor/`. LLaMA-1.3B uses `--lr 1e-3 --rank 512 --nystrom_oversample 16
--max_precond_dim 8192`, 5000 steps, 500 warmup.

## Citation

```bibtex
@article{rakhshan2026clean,
  title   = {Clean: Second-order LLM Training at Linear Memory Cost via Nystr{\"o}m Sketching},
  author  = {Rakhshan, Beheshteh T. and Rajabi, Sahar and Sargordi, Maziar and Fang, Shikai and
             Rabusseau, Guillaume and Rambhatla, Sirisha},
  journal = {arXiv preprint arXiv:2610.04204},
  year    = {2026}
}
```

## Acknowledgements

Built on [SOAP](https://github.com/nikhilvyas/SOAP) and the
[GaLore](https://github.com/jiaweizzhao/GaLore) / [Q-GaLore](https://github.com/VITA-Group/Q-GaLore)
LLaMA pre-training code.
