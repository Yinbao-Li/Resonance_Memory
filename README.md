<div align="center">

# 🔔 Resonance Memory

### Associative recall with dispersive complex recurrence

*A sequence model that remembers the way a bank of resonators does: every memory keeps ringing,
and reading one back means listening at the right frequency, in phase.*

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#-installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](#-installation)
[![Complexity](https://img.shields.io/badge/inference-O(1)%20state%20per%20token-2a78d6)](#-the-idea-in-60-seconds)
[![MQAR](https://img.shields.io/badge/32--pair%20MQAR-100%25%20on%20every%20seed-1baf7a)](#-results)

[The idea](#-the-idea-in-60-seconds) ·
[Results](#-results) ·
[Quick start](#-quick-start) ·
[Reproduce](#-reproducing-the-paper) ·
[Code map](#-code-map)

</div>

---

## 🎵 The idea in 60 seconds

Attention remembers by **keeping everything**: its KV cache grows with every token. Linear-recurrent models
(Mamba, DeltaNet, GLA, ...) compress the past into a **fixed-size state** instead. They are fast, but
looking up *a specific fact seen earlier* is where they fall short.

Many recent recurrent models **rotate** their state (complex eigenvalues, data-dependent RoPE), yet nobody has
said when rotation helps recall and when it hurts. ResoMemo starts from physics:

> Read the state as a **bank of lossy resonators**, like tuning forks, an RF cavity or a photonic ring.
> Writing a token strikes the resonators with a key-shaped chord; the chord keeps ringing.
> Reading means projecting the ringing state onto the query's chord.

That picture gives a clean theorem, the **coherence–bandwidth trade-off**:

| To recall by... | you need... | because... |
|---|---|---|
| **content** ("what came after *Paris*?") | key energy in a band of width **O(1/L)** | the stored chord has to stay *in phase* with the query for L tokens |
| **position** ("what was 16 tokens ago?") | **bandwidth** (fast, spread-out rotation) | distinct lags must ring at distinguishable phases |

```mermaid
flowchart LR
    x["token x_t"] --> k["key chord φ(k_t)<br/>harmonic features"]
    x --> v["value v_t"]
    k --> h(("🔔 resonator bank<br/>h_t = λ_t ⊙ h_{t-1} + v_t ⊗ φ(k_t)<br/>each mode rotates at Ω_m"))
    v --> h
    q["query chord φ(q_t)"] --> r["readout<br/>Re⟨h_t, φ(q_t)⟩"]
    h --> r
    p["pilot channel"] -. carrier recovery:<br/>cancel the drift .-> r
    r --> y["y_t"]
```

ResoMemo is the model this theory asks for:

- 🎼 **Harmonic features.** K base modes and their pairwise products give 90 features per head from 12
  frequencies, a rich key code at low frequency cost.
- ⏱️ **A selective clock.** A data-dependent step Δ<sub>t</sub> lets the model slow time down to keep a
  memory coherent. Trained models actually do this: make the dispersion 14× faster and they slow their clock to
  compensate.
- 🔀 **Two skips.** A per-head D skip and a cross-layer skip account for the whole gain over the plain
  resonance layer in language modelling.

The theory also shows how to **lift** the bound. 📡 **Carrier recovery**, borrowed from radio, writes a pilot
channel with every item and uses its phase to demodulate the readout. On synthetic recall it restores accuracy
at rotation speeds where the model without it is at chance.

It trains in parallel with an exact chunked scan, and the **rotating-frame fast path** rewrites the layer,
exactly, as a real gated linear attention. Inference keeps a fixed-size state: no KV cache.

<p align="center"><img src="assets/architecture.png" width="95%" alt="ResoMemo architecture"></p>

---

## 📊 Results

<p align="center"><img src="assets/results_124m.png" width="95%" alt="124M results: in-context recall gain vs distance, and validation perplexity"></p>

At 124M parameters, when a passage appears again 128 tokens after its first occurrence, ResoMemo uses the earlier copy
**about twice as well** as Mamba-3 and Gated DeltaNet, and it has the lowest perplexity of the three.

| Benchmark | ResoMemo | Best linear-recurrent baseline |
|---|:---:|:---:|
| **32-pair MQAR** (5 seeds, worst seed) | **100.00%** | 99.88% (Mamba-3) |
| **WikiText-103**, equal size *and* state: val ppl | **35.79** | 36.04 (Mamba-3, n=180) |
| ... recall-token ppl | **3.17** | 3.39 (Mamba-3, n=180) |
| **124M, FineWeb-Edu 2B tokens**: val ppl | **40.24** | 40.83 (Gated DeltaNet) |
| ... in-context recall gain at distance 128 | **10.1×** | 6.1× (Gated DeltaNet) |
| ... ppl on tokens 1.5k–2k (trained at 512) | **36.3** | 36.8 (Gated DeltaNet) |

### 🔬 The theory predicts the trained models

**In synthetic recall**, accuracy follows the predicted phase coherence as rotation speeds up, while
position recall *needs* the speed. The harmonic code holds out much longer than the plain one:

<p align="center"><img src="assets/coherence_sweep.png" width="82%" alt="Content recall falls with rotation speed as the coherence bound predicts; position recall needs speed"></p>

**In trained 124M language models**, recall is carried by the **~10% of heads that stay coherent**.
Switching those heads off removes the recall gain. Switching off the same number of other heads, even
the highest-energy ones, does not. The bound picks out the heads that matter.

<details>
<summary><b>Honest caveats</b></summary>

- A Transformer of the same size still has lower perplexity at this scale (37.75 at 124M), at the price of a
  KV cache that grows with the context. Beyond its training length it collapses (324.9 on tokens 1.5k–2k);
  ResoMemo keeps improving.
- At the smallest state (K=8, no skips), Mamba-3 has lower overall perplexity; the two tie on recall tokens.
- Baselines are reported in their published configurations. Rows that add our skips to a baseline are
  labelled as controls, not as the baseline.

</details>

---

## 🚀 Quick start

```bash
git clone https://github.com/Yinbao-Li/Resonance_Memory.git
cd Resonance_Memory
pip install -r requirements.txt        # torch>=2.1, numpy, matplotlib, tiktoken, pyarrow
```

```python
import torch
from models import build_model

# ResoMemo at 124M scale: d=768, 12 layers, 12 heads, K=12 harmonic modes
model = build_model("resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer",
                    vocab=50257, d=768, n_layers=12, max_len=512, heads=12)

tokens = torch.randint(0, 50257, (1, 512))
logits = model(tokens)                 # (1, 512, 50257)
```

<details>
<summary><b>Reading a model name</b></summary>

Model names are built from parts, so ablations are one string away:

| Part | Meaning |
|---|---|
| `resonance_slow` | dispersive resonance memory with a selective (data-dependent) clock |
| `h2_k12` | second-order harmonic features of K=12 base modes (90 complex features per head) |
| `robust` | write gate and group norm |
| `cv2` | causal depthwise convolution of width 2 |
| `rf` | rotating-frame fast path (exact; a real gated linear attention) |
| `dskip` | per-head D skip of the value |
| `skiplayer` | cross-layer skip: block *i* adds a learned scalar × the input of block *i*−2 |

Baselines in the same framework: `transformer_rope`, `mamba3`, `gdn` (Gated DeltaNet), `mamba2`, `gla`, `based`,
with optional `_n<key dim>` and `_cv<conv width>` suffixes, e.g. `mamba3_n180`.

</details>

---

## 🧪 Reproducing the paper

**Synthetic recall** (MQAR, selective copy, induction, lag). These also run on a CPU:

```bash
python train.py --task assoc --length 32 --models resonance_slow_h2_k8_robust_cv2 --steps 3000 --seed 0
python run_queue.py        # full study: LR sweep on validation, 5 seeds, every baseline
python summarize.py        # tables over seeds
```

**Language modelling**:

```bash
# WikiText-103, 300M tokens (put the raw files in lm_data/raw/wikitext-103-raw/ first)
python lm_data.py
python train_lm.py --model resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer --lr 6e-3 --tokens 300e6

# FineWeb-Edu, 124M parameters, 2B tokens
python prep_fineweb.py --out-dir lm_data_fineweb --train-tokens 2e9
python train_lm.py --model resonance_slow_h2_k12_robust_cv2_rf_dskip_skiplayer \
    --d 768 --layers 12 --heads 12 --data-dir lm_data_fineweb \
    --batch 16 --accum 1 --lr 1.5e-3 --tokens 2e9 --seed 0
```

`train_lm.py` reports overall, recall-token and other-token perplexity, plus perplexity per 512-token block
at 4× the training context. Runs resume automatically from `lm_ckpt/<run>.pt`.

**Analysis** of a trained checkpoint:

```bash
python eval_longrecall.py --model <name> --ckpt <ckpt> --out recall.json     # recall gain vs distance
python bandwidth_lm.py    --model <name> --ckpt <ckpt> --out bw.json         # per-head coherence
python ablate_heads.py    --ckpt <ckpt> --bw bw.json --out ablate.json       # switch off coherent heads
```

---

## 🗺️ Code map

| File | Role |
|---|---|
| `models.py` | ResoMemo and every baseline (Transformer, Mamba-2/3, Gated DeltaNet, GLA, Based, LRU) |
| `kernels/rotating_frame.py` | rotating-frame fast path: the layer as an exact real gated linear attention |
| `tasks.py` · `train.py` · `run_queue.py` · `summarize.py` | synthetic recall tasks, training loop, sweep, tables |
| `train_lm.py` · `lm_data.py` · `prep_fineweb.py` | language-model training / evaluation and tokenization |
| `eval_longrecall.py` | in-context recall gain of a passage seen *D* tokens earlier |
| `eval_downstream.py` · `eval_recall.py` | SWDE, FDA, SQuAD, LAMBADA, HellaSwag, PIQA, ARC-Easy; passkey probes |
| `bandwidth_lm.py` · `ablate_heads.py` | per-head coherence of a trained LM, and the causal head ablation |
| `coherence_theory.py` | predicted coherence curves of the bound |
| `measure_dt.py` · `decay_horizon.py` | the learned clock and the memory horizon |
| `probe_d1.py` · `diag_ctx.py` | late-binding probe for wide short convolutions; context-truncation diagnostic |
| `bench_eff.py` | parameters, state size, training and prefill throughput |
| `plot_*.py` | paper figures |

---

## 📝 Citation

The paper is in preparation. Until it is out, please cite this repository.
