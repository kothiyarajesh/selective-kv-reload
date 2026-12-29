# selective-kv-reload

**Two-step selective full-precision KV block reload and ground-truth-free silent-error detection for compressed long-context LLMs.**

Built and evaluated on the [`m2g-ai/exact-recall-kv`](https://github.com/m2g-ai/exact-recall-kv) benchmark (*"When Perplexity Misleads: Error Cancellation and Silent Corruption in KV Cache Compression"*, Chueh, Huang & Fei, 2026, DOI: [10.5281/zenodo.24965163](https://doi.org/10.5281/zenodo.24965163)).

---

## The Problem

Aggressive KV-cache compression cuts GPU memory drastically, but can introduce **silent corruption** where answers remain well-formed yet are factually wrong:

- **Near-miss digit corruption (`NM`):** prefix copied verbatim, tail digits flipped or dropped (e.g. `560210 → 560216`). Format checks cannot catch these.
- **Distractor substitution (`DS`):** a valid value belonging to a different record (`DS-cross`) or the wrong status notice of the same entity (`DS-same`).
- **2-hop indirect lookup failures (`I`):** the bridge entity connecting the question to the final answer is absent from the question text.

On `Qwen3.5-4B` with block-summary compression keeping ~10% of the KV cache (`B64m4k8W256a1u`), **50 of 57 newly wrong answers (88%) are silent errors** (`39 DS + 11 NM`). Keeping only ~5% (`B64m2k4W256a1u`) collapses accuracy by **-44.2 points**.

---

## The Solution: Two-Step Selective KV Block Reload

Instead of decompressing the entire context, we keep **90–95% of the KV cache compressed** and perform a targeted second pass when needed:

```
Pass 1 (Compressed KV, ~5-10% resident)
   ├── Generate draft answer + record token uncertainty (entropy / margin / top-1 prob)
   ├── Check exact-ID copy-verify gate (0 GPU cost, CPU set lookup)
   └── Select top-K candidate blocks (64 tokens each, no ground truth used):
         • attn_reload   : blocks receiving the highest Pass-1 attention mass across all layers
         • lex_reload    : BM25 + numeric-prefix match on (question + Pass-1 draft answer)
         • hybrid_reload : merged union of attn_reload + lex_reload (same budget K)

Pass 2 (Selective Full-Precision Reload — only K blocks pinned!)
   ├── Pin the K selected blocks in full precision across all (or most-diffuse) layers
   └── Re-answer using the same ~5-10% compressed cache for the remaining context
```

### Why It Works
1. **Fixes near-misses (`NM`) with tiny memory overhead:** Pass-1 draft codes (e.g. `560216`) share the leading digit prefix (`5602`) with the true record (`560210`), immediately pinning the exact block.
2. **Solves 2-hop indirect (`I`) questions:** Question-only lexical lookup finds only **3.9%–26.0%** of `I` gold blocks (`K=4..16`), because the bridge company isn't in the question. Pass 1's draft answer exposes the bridge entity so Pass 2 reloads the second-hop block.
3. **Avoids distractor drift:** Pure attention-only reload (`attn_reload`) can stay locked onto a distractor on `DS-cross` cases. Adding question + draft lexical anchors (`lex_reload` / `hybrid_reload`) rescues the correct block even when Pass-1 attention drifted.
4. **Cuts Pass-2 reload bandwidth in half via diffuse-layer selection:** Layers whose Pass-1 attention stays flat (highest entropy) suffer the most from compression; pinning selected blocks in just the **4 most diffuse layers** captures **78%** of the full 8-layer recovery at **50%** of the reload cost.

---

## Results Summary (`Qwen/Qwen3.5-4B`, `bf16`)

All evaluations reuse `exact-recall-kv`'s `baselines/store.py` (`force_open` + `recv` delta) and official `bench/score.py` scorer. Compact metrics are stored in [`results/gpu_summary.json`](results/gpu_summary.json).

### 1. Keep ~10% KV (`B64m4k8W256a1u`) — Budget Scaling (`n = 72`, 4 high-signal 16K EN+LOG docs)

| Budget `K` (64-tok blocks) | `exact` (100% KV) | `plain` (~10% KV) | `rand_reload` | `attn_reload` | `hybrid_reload` | **`lex_reload`** | `gold_all` (oracle) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`K = 8`** (512 tok = 3.2% of 16K) | 88.9% | 76.4% | 77.8% (`p=1.00`) | 79.2% (`p=0.63`) | 81.9% (`p=0.22`) | **81.9%** (`p=0.29`) | 88.9% |
| **`K = 16`** (1,024 tok = 6.4% of 16K) | 88.9% | 76.4% | 76.4% (`p=1.00`) | **84.7%** (`p=0.070`) | **86.1%** (`p=0.039`) | **`88.9%` (`p=0.0039`, 0 broken)** | 88.9% |
| **`K = 32`** (2,048 tok = 12.8% of 16K) | 88.9% | 76.4% | 76.4% (`p=1.00`) | **86.1%** (`p=0.039`) | **87.5%** (`p=0.022`) | **`88.9%` (`p=0.012`)** | 88.9% |

- At `K = 16`, **`lex_reload` matches full-precision `exact` KV (`64/72 = 88.9%`, 9 fixed, 0 broken, McNemar `p = 0.0039`)** while leaving ~90% of the context compressed.
- At `K = 32`, **`hybrid_reload` achieves `100.0%` gold-block recall (72/72)**.
- On `test-en-4000-3` (`560210 → 560216` near-miss), `attn_reload`, `lex_reload`, and `hybrid_reload` all restore **12/13 → 13/13 (100%)** (`rand_reload`: 12/13).
- On Chinese 16K (`test-zh-16000-1`, `K = 16`, `n = 18`): `plain` 15/18 (83.3%) → **`lex_reload` 16/18 (88.9%, 94.4% block recall)**; `max_entropy` AUROC **0.956**.

### 2. Ultra-Aggressive ~5% KV Rescue (`B64m2k4W256a1u`, `K = 16`, `n = 54`, 3 EN+LOG docs)

| Variant | Accuracy | vs 5% Plain | `plain→right` | `right→wrong` | McNemar `p` | Fixed / 25 |
|---|---:|---:|---:|---:|---:|---:|
| `exact` (100% KV) | 50/54 (92.6%) | +40.7 pts | — | — | — | — |
| `plain` (5% KV) | 28/54 (51.9%) | — | — | — | — | — |
| `rand_reload` | 27/54 (50.0%) | -1.9 pts | 0 | 1 | `1.0000` | 0/25 |
| `attn_reload` | 39/54 (72.2%) | +20.4 pts | 14 | 3 | `0.0127` | 14/25 |
| `hybrid_reload` | 42/54 (77.8%) | +25.9 pts | 17 | 3 | `0.0026` | 17/25 |
| **`lex_reload`** | **45/54 (83.3%)** | **+31.5 pts** | **19** | **2** | **`0.0002`** | **18/25** |
| `gold_all` (oracle) | 52/54 (96.3%) | +44.4 pts | 24 | 0 | `<0.0001` | 23/25 |

### 3. Diffuse-Layer Selective Reload (Half Pass-2 Memory & Bandwidth, 5% KV, `n = 72`)

| Variant | Accuracy | vs 5% Plain | Fixed | Broken | Avg Pinned (Blk × Layer) |
|---|---:|---:|---:|---:|---:|
| `plain` (5% KV) | 36/72 (50.0%) | — | — | — | 0 |
| `salience_single_pass` (5% rare-ID pinned, 0% Pass-2) | 42/72 (58.3%) | +8.3 pts | 5 | 0 | 12 |
| `hybrid_sharp_top2` (2 lowest-entropy layers) | 39/72 (54.2%) | +4.2 pts | 6 | 2 | 32 |
| `hybrid_sharp_top4` (4 lowest-entropy layers) | 42/72 (58.3%) | +8.3 pts | 9 | 1 | 64 |
| **`hybrid_flat_bot4` (4 *highest-entropy* layers)** | **50/72 (69.4%)** | **+19.4 pts** | **15** | **1** | **64 (50% bandwidth)** |
| `hybrid_all_layers` (all 8 layers) | 54/72 (75.0%) | +25.0 pts | 23 | 2 | 128 |

Pinning the 4 most diffuse (highest-entropy) layers outperforms pinning the 4 sharpest layers by **+11.1 pts** at the exact same block × layer budget, capturing **78%** of the full 8-layer gain at **half the Pass-2 KV reload cost**.

### 4. Ground-Truth-Free Silent-Error Detection

1. **Exact-ID Copy-Verify Gate (0 GPU cost, CPU set lookup)** — [`results/copy_verify_gate.json`](results/copy_verify_gate.json):
   Across **2,500+ questions × 3 models × 8 compression configs**:
   - **0 false positives** on every model and configuration.
   - Catches **11/11 (100%)** `NM` errors on `Qwen3.5-4B`, **3/3 (100%)** on `Llama-3.1-8B-Instruct`, **1/1 (100%)** on `Qwen3-VL-4B`, and **9/11 (82%)** on `quest10+xp`.
   - Triggers Pass 2 on only **0.2%–4.4%** of queries.
2. **Pass-1 Logit Uncertainty (`Qwen3.5-4B`, `n = 72`):**
   - `max_entropy` AUROC: **0.882** (10% KV), **0.886** (5% KV), **0.956** (ZH 16K).
   - Pass-1 ↔ Pass-2 disagreement (`lex_reload`): AUROC **0.901** (10% KV), **0.911** (5% KV).
   - **Confidence-gated Pass 2** (10% KV, gated by `max_entropy`): triggering on only **25%** of queries fixes **6/8** recoverable errors (`+9.7 pts`); **40%** fixes **8/8** (**88.9%**, matching exact KV at **2.5× lower Pass-2 cost**).

### 5. Asymmetric K/V Quantization (`n = 72`, 4 EN+LOG docs)

`q4k_q8v` (4-bit `K`, 8-bit `V`; 6.0 avg bits — **62.5% smaller than `bf16`**) matched `exact` (`64/72 = 88.9%`). Across all 4 docs, differences between `K`-heavy and `V`-heavy schemes (`q8k_q4v`: 63/72, `fpk_q4v`: 64/72, `q4k_fpv`: 63/72) were within ±1 question (noise floor).

### 6. Cross-Model Block-Recall Analysis (`B64m4k8W256a1u` stored failures)

Using question + real stored Pass-1 compressed outputs (no ground truth) — [`results/cpu_analysis.json`](results/cpu_analysis.json):

| Model | Real Failures | `K=8` (`q_only → q+draft`) | `K=16` (`q_only → q+draft`) | `K=32` (`q_only → q+draft`) |
|---|---:|---:|---:|---:|
| `Qwen3.5-4B` | 57 | 52.6% → **57.9%** | 61.4% → **73.7%** | 77.2% → **91.2%** |
| `Llama-3.1-8B-Instruct` | 37 | 62.2% → **73.0%** | 81.1% → **89.2%** | 86.5% → **97.3%** |
| `Qwen3-VL-4B` | 46 | 34.8% → **50.0%** | 67.4% → **80.4%** | 71.7% → **84.8%** |

---

## Repository Structure

```text
selective-kv-reload/
├── selective_kv_reload/
│   ├── __init__.py          # Package exports
│   ├── retriever.py         # CPU BM25 + numeric-prefix + draft-expanded block index
│   ├── signals.py           # Logit uncertainty, exact-ID copy-verify gate, AUROC
│   ├── runner.py            # Two-step selective reload runner (ExactRecall-KV harness)
│   └── innovations.py       # Asymmetric K/V, salience pinning, diffuse-layer reload
├── scripts/
│   ├── analyze_baseline.py      # CPU failure taxonomy & block-recall analysis
│   ├── analyze_copy_verify.py   # Zero-FP exact-ID verifier evaluation
│   ├── summarize_results.py     # Convert signals_and_stats.json -> Markdown table
│   └── aggregate_results.py     # Aggregate stage outputs -> results/gpu_summary.json
├── notebooks/
│   └── run_selective_kv_reload.ipynb
├── results/
│   ├── gpu_summary.json         # Compact verified GPU metrics
│   ├── copy_verify_gate.json    # Copy-verify gate evaluation across 3 models / 8 configs
│   └── cpu_analysis.json        # Baseline failure breakdown & cross-model block recall
├── tests/
│   ├── test_retriever.py
│   ├── test_signals.py
│   └── test_innovations.py
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### Install & Run Tests
```bash
pip install -e ".[dev]"
pytest
```

### CPU Analyses (against a local clone of `m2g-ai/exact-recall-kv`)
```bash
git clone --depth 1 https://github.com/m2g-ai/exact-recall-kv.git ../exact-recall-kv

python scripts/analyze_baseline.py --erkv ../exact-recall-kv --ks 4,8,16,32 --out-dir results
python scripts/analyze_copy_verify.py --erkv ../exact-recall-kv --out results/copy_verify_gate.json
```

### GPU Evaluation (16 GB+ GPU recommended)
```bash
ERKV_EMPTY_CACHE=1 ERKV_PREFILL_EMPTY_CACHE=4 python -m selective_kv_reload.runner \
    --erkv ../exact-recall-kv \
    --model Qwen/Qwen3.5-4B \
    --docs test-en-16000-2,test-en-16000-4,test-en-16000-5,test-log-16000-2 \
    --cfg B64m4k8W256a1u \
    --budget-k 16 \
    --empty-think \
    --dtype bf16 \
    --out out/q35_16k_k16

python scripts/summarize_results.py out/q35_16k_k16/signals_and_stats.json
```

Score outputs with ExactRecall-KV's official scorer:
```bash
python ../exact-recall-kv/bench/score.py \
    --eval out/q35_16k_k16 \
    --prefix probe_sr_ \
    --meta ../exact-recall-kv/results/docs_meta.json \
    --out out/q35_16k_k16/score
```

---

## Limitations & Next Steps

- `exact-recall-kv/baselines/store.py` simulates block-summary KV compression with a masked dense path; real wall-clock latency savings require a sparse paged-KV gather kernel.
- GPU experiments focus on high-signal failure documents (`n = 72` EN+LOG 16K, `n = 18` ZH 16K, `n = 54` at 5% KV). Full 38-document / 812-question sweeps across `Llama-3.1-8B-Instruct` and `Qwen3-VL-4B` are natural next steps.
- Pure semantic paraphrases with zero lexical overlap rely more heavily on `attn_reload` / `hybrid_reload`.

## Citation & Attribution

This repository builds on the **ExactRecall-KV** benchmark, dataset, scorer, and harness:

```bibtex
@misc{chueh2026perplexity,
  title  = {When Perplexity Misleads: Error Cancellation and Silent Corruption in KV Cache Compression},
  author = {Chueh, Chin-Chen and Huang, Yu-Tien and Fei, Tsung-Ju},
  year   = {2026},
  doi    = {10.5281/zenodo.24965163},
  url    = {https://doi.org/10.5281/zenodo.24965163}
}
```

- ExactRecall-KV code: Apache-2.0 (`https://github.com/m2g-ai/exact-recall-kv`)
- ExactRecall-KV dataset: CC BY-SA 4.0 (`https://huggingface.co/datasets/m2g-ai/exact-recall-kv`)
- This repository's code: Apache-2.0 (see [`LICENSE`](LICENSE)).
