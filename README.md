# Resonance Memory (ResoMemo)

**Associative recall with dispersive complex recurrence.**

ResoMemo is a linear-recurrent sequence model whose state is a bank of lossy resonators: a complex gated
linear-attention memory in which every key feature rotates at its own frequency. It trains in parallel with an
exact chunked scan, runs in linear time with a fixed-size state, and needs no KV cache.

The design comes from one theoretical result, a **coherence–bandwidth trade-off**:

- **Content-addressed recall** over *L* tokens needs the key energy in a frequency band of width *O(1/L)*: a
  stored item must stay phase-coherent until it is read.
- **Position-addressed recall** needs bandwidth.

ResoMemo is built to satisfy both: harmonic features, a selective clock, a pilot channel that demodulates the
readout (*carrier recovery*), and two skip paths.

<p align="center"><img src="assets/architecture.png" width="92%" alt="ResoMemo architecture"></p>

## Highlights

| Setting | Result |
|---|---|
| 32-pair MQAR, 5 seeds | **100.00 ± 0.00** test accuracy on every seed (Mamba-3 99.94, Gated DeltaNet 85.1, Mamba-2 90.1) |
| WikiText-103, 300M tokens, equal size and state | val ppl **35.79** vs 36.04 for Mamba-3; recall-token ppl **3.17** vs 3.39 |
| 124M parameters, 2B FineWeb-Edu tokens | val ppl **40.24** vs 40.83 (Gated DeltaNet), 41.16 (Mamba-3) |
| In-context recall at distance 128 (124M) | copy gain **10.1×** vs 5.5× (Mamba-3) and 6.1× (Gated DeltaNet) |
| Length extrapolation (trained at 512) | ppl keeps falling up to 2048 tokens (36.3 on tokens 1.5k–2k, Transformer 324.9) |

The coherence bound predicts the results. In synthetic recall, accuracy follows the predicted phase coherence as
the rotation speed grows, while position recall needs fast rotation (below). In trained 124M language models,
recall is carried by the ~10% of heads that stay coherent: switching those heads off removes the recall gain,
and switching off the same number of other heads does not (`bandwidth_lm.py`, `ablate_heads.py`).

<p align="center"><img src="assets/coherence_sweep.png" width="80%" alt="Recall vs rotation speed"></p>

## Installation

```bash
git clone https://github.com/Yinbao-Li/Resonance_Memory.git
cd Resonance_Memory
pip install -r requirements.txt
```

Requirements: Python ≥ 3.10 and PyTorch ≥ 2.1. A GPU is needed for the language-model runs; the synthetic tasks
also run on a CPU. The fast path (`kernels/rotating_frame.py`) uses `torch.compile`.

## Usage

```python
import torch
from models import build_model

# ResoMemo at 124M scale: d=768, 12 layers, 12 heads, K=12 harmonic modes
model = build_model("resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer", vocab=50257,
                    d=768, n_layers=12, max_len=512, heads=12)
x = torch.randint(0, 50257, (1, 512))
logits = model(x)                      # (1, 512, 50257)
```

The model name lists the components:

| Part | Meaning |
|---|---|
| `resonance_slow` | dispersive resonance memory with a selective (data-dependent) clock |
| `h2_k12` | second-order harmonic features of K=12 base modes (90 complex features per head) |
| `robust` | write gate and group norm |
| `cv2` | causal depthwise convolution of width 2 |
| `rf` | rotating-frame fast path: exact, written as a real gated linear attention |
| `dskip` | per-head D skip of the value |
| `skiplayer` | cross-layer skip: block *i* adds a learned scalar times the input of block *i*−2 |

Baselines in the same framework: `transformer_rope`, `mamba3`, `gdn` (Gated DeltaNet), `mamba2`, `gla`,
`based`. Suffixes `_n<dim>` (key dimension) and `_cv<width>` (short convolution) are available, e.g. `mamba3_n180`.

## Reproducing the experiments

### Synthetic recall (MQAR, selective copy, induction, lag)

```bash
python train.py --task assoc --length 32 --models resonance_slow_h2_k8_robust_cv2 --steps 3000 --seed 0
python run_queue.py          # full study: LR sweep on validation, 5 seeds, all baselines
python summarize.py          # tables over seeds
```

### Language modelling

```bash
# WikiText-103 (place the raw files in lm_data/raw/wikitext-103-raw/ first)
python lm_data.py
python train_lm.py --model resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer --lr 6e-3 --tokens 300e6

# FineWeb-Edu, 124M parameters, 2B tokens
python prep_fineweb.py --out-dir lm_data_fineweb --train-tokens 2e9
python train_lm.py --model resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer --d 768 --layers 12 --heads 12 \
    --data-dir lm_data_fineweb --batch 16 --accum 1 --lr 1.5e-3 --tokens 2e9 --seed 0
```

`train_lm.py` reports overall, recall-token and other-token perplexity, and perplexity per 512-token block at 4×
the training context. Runs resume from `lm_ckpt/<run>.pt`.

### Evaluation and analysis

| Script | What it measures |
|---|---|
| `eval_longrecall.py` | in-context recall gain of a passage seen *D* tokens earlier (copy / multi-passage) |
| `eval_downstream.py` | SWDE, FDA, SQuAD, LAMBADA, HellaSwag, PIQA, ARC-Easy |
| `eval_recall.py` | passkey and related recall probes |
| `bandwidth_lm.py` | per-head write energy, rotation and phase coherence of a trained LM |
| `ablate_heads.py` | causal test: turn off the coherent heads vs. matched controls |
| `coherence_theory.py` | predicted coherence curves of the bound |
| `measure_dt.py`, `decay_horizon.py` | learned clock speed and memory horizon |
| `probe_d1.py` | probe for the late-binding failure of wide short convolutions |
| `diag_ctx.py` | context-truncation diagnostic |
| `bench_eff.py` | parameters, state size, training and prefill throughput |
| `plot_*.py` | paper figures |

## Repository layout

```
models.py              ResoMemo and all baselines (Transformer, Mamba-2/3, GDN, GLA, Based, LRU)
kernels/               rotating-frame fast path
tasks.py, train.py     synthetic tasks and their training loop
train_lm.py            language-model training and evaluation
lm_data.py             WikiText-103 tokenization (GPT-2 BPE)
prep_fineweb.py        FineWeb-Edu tokenization
eval_*.py, *_lm.py     evaluation and analysis (table above)
assets/                figures for this README
```

## Citation

The paper is in preparation. Until it is available, please cite this repository.
