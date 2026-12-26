# Loom

**Zero-distillation, plug-and-play Knowledge & Skill Cartridges for small language models — across completely different model families, tokenizers, and MoE donor architectures.**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Runtime](https://img.shields.io/badge/MLX-Self--Contained%20Pure%20MLX-black.svg)](src/loom/qwen4_backbone.py)
[![Showcase](https://img.shields.io/badge/Showcase-rogueweights.com-00d4aa.svg)](https://rogueweights.com)
[![Hugging Face](https://img.shields.io/badge/Weights-huggingface.co%2FRogueWeights-ffcc00.svg)](https://huggingface.co/RogueWeights)
[![scry](https://img.shields.io/badge/Weight%20Scanner-rogueweights%2Fscry-8b5cf6.svg)](https://github.com/rogueweights/scry)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25643571.svg)](https://doi.org/10.5281/zenodo.25643571)

Snap **`~906 MB` Q4 skill cartridges** (`94.4%` pruned from a 35B MoE — or **`~253 MB`** as lossless delta packs) onto a **1B open-weight model** like AllenAI `OLMo-2-1B` or Google `Gemma-3-1B` in **`~145 ms`** — with **zero fine-tuning, zero distillation, zero modification of host weights, zero 35B model in RAM, and zero external patches**.

- **Runs on a base 16 GB MacBook:** `4.45–4.76 GB` peak RAM (1 cartridge) · `6.69 GB` (5 stacked) · `7.24 GB` (8-cartridge Chimera stack)
- **Fast streaming decode:** `44–68 tok/s` sustained multi-token decode (`28–33 tok/s` on 2–3 token single-word answers due to step-1 warmup) via true O(1) incremental KV-cached cross-family decoding (`TTFT ~100 ms`), powered by a **self-contained pure-MLX runtime** (no `omlx` or `mlx-vlm` required)
- **Cross-family host portability:** Cartridges harvested **once** using Google `Gemma-3-1B` (SentencePiece 262K) plug straight into AllenAI `OLMo-2-1B` (BPE 100K) — swap only a `96 MB` linear `.loomkey` adapter
- **3-architecture MoE donor universality:** Verified across **Alibaba `Qwen4-35B-A3B`** (GatedDeltaNet + 4-Bus HC), **Google `Gemma-4-26B-A4B`** (Post-Norm Transformer), and **NVIDIA `Nemotron-3-30B-A3B`** (Mamba-2 SSM) — with **`0.0%` random controls** on unseen domains
- **Built-in falsification:** Every cartridge ships with its exact layer-matched disjoint **Random Control** (`.ctrl`) — press `[R]` live in `loom console` and watch unseen skills (`Swahili`, `Finnish`, `Korean`, `Music`) collapse to **`0.0%`** (`0.0–37.5%` across all 10 starter domains)

---

## 30-Second Quickstart (Apple Silicon / MLX)

```bash
# 1. Install Loom with self-contained MLX runtime support
git clone https://github.com/rogueweights/loom.git
cd loom
pip install -e ".[mlx]"

# (Or install directly from GitHub without cloning:)
# pip install "rogueweights-loom[mlx] @ git+https://github.com/rogueweights/loom.git"

# 2. Quick try (~4.8 GB: LoomCore Lite + OLMo-2 key + Swahili + .ctrl)
loom pull --bundle starter

# Or pull the full 8-cartridge Chimera demo bundle (~17.5 GB with .ctrl controls; add --no-controls for ~10.2 GB)
# (First `loom console` run also downloads ~3 GB ungated allenai/OLMo-2-0425-1B via mlx-lm; Gemma-3 requires HF gate approval.)
loom pull --bundle chimera

# 3. Launch the interactive Cartridge Console (toggle [1-9,M], [A] 8-Cart Chimera, [R] Random Ctrl)
loom console

# Or run the scripted 5-act showstopper demo (requires `--bundle chimera`):
loom console --demo
```

One-shot CLI generation with stacked cartridges:

```bash
loom run --mount swahili finnish kanji hangul \
  --prompt "Word: water\n- Swahili: maji\n- Finnish: vesi\n- Japanese: 水\n- Korean: 물\n\nWord: hospital\n- Swahili:"
```

Factor a local cartridge library into one shared `base_glue` + **`~253 MB` lossless delta cartridges** (pure CPU, bit-exact `BF16`/`U32` safetensors slicing; auto-discovered by `loom list` / `loom console` in `cartridges_delta`):

```bash
LOOM_DIR="${LOOM_HOME:-$HOME/.cache/loom}"
loom delta-pack --carts "$LOOM_DIR"/cartridges_q4/*.loomcart --out "$LOOM_DIR/cartridges_delta" --min-freq 3
```

---

## How Loom Works

```mermaid
flowchart LR
    H["Small Host (1B–3B)<br/>OLMo-2 / Gemma-3 / SmolLM3<br/>~0.85 GB Q4"]
    K[".loomkey<br/>Scaled FP16 Linear Adapter<br/>54–96 MB"]
    L0["LoomCore L00 Tape Forge<br/>Verbatim Token Stream s3<br/>0.45 GB Q4"]
    CORE["LoomCore v1.1 Lite<br/>4-Bus Structural OS (L04..L39)<br/>2.39 GB · Zero 17.9 GB PLE"]
    C1[".loomcart Swahili<br/>906 MB Q4 · 5.6% of donor"]
    C2[".loomcart Kanji<br/>906 MB Q4 · 145 ms swap"]
    C3[".loomcart Rust / Music / SQL<br/>Associative Set Union"]

    H -- "Full-depth semantic taps" --> K
    K -- "s0, s1, s2 (Universal Semantics)" --> CORE
    L0 -- "s3 (Tokenizer-Local Tape)" --> CORE
    C1 -. "Zero-Masked Native Gating" .-> CORE
    C2 -. "Hot-Swap / Union Stack" .-> CORE
    C3 -. "Zero Weight Averaging" .-> CORE
    CORE --> OUT["Live Cross-Family Stream<br/>44–68 tok/s · 4.5–7.2 GB RAM"]
```

**Four architectural laws power Loom:**
1. **Semantics are universal; spelling is tokenizer-local.** Across unrelated model families and tokenizers, a single linear ridge bridge (`.loomkey`) aligns semantic streams (`s0, s1, s2`), while a tiny `L00` layer supplies the verbatim token tape (`s3`). On standard 1-stream MoEs, predicting `(h_cut − h_L00)` and adding Donor `embed_tokens` (`1-Stream Embed+Delta Law`) reproduces the same split across Transformer → Mamba-2 SSM boundaries.
2. **A 1B host literally replaces a 35B model's `17.9 GB` `L01 PLE` memory table.** Tapping a 1B host across full depth (`0%, 28%, 56%, 83%`) into `LoomCore L04` recovers every tested domain without ever loading `L01 PLE` or the 35B dense MoE.
3. **`Zero-Masked` native gating makes cartridges associative.** Keeping each surviving expert's original router probability (and outputting exact `0.0` for pruned experts) beats `-inf` forced rerouting `12/12` times and lets arbitrary cartridges compose via exact set union ($\mathcal{S}_A \cup \mathcal{S}_B$). On Post-Norm MoEs (like Gemma-4), scaling post-norm output by `kept_mass = sum(w_kept)/sum(w_orig)` preserves exact silence proportionality.
4. **Shared glue separates cleanly from domain banks.** Across 22 harvested `L04_k512` cartridges, `67.5%` of slots are shared mid-depth glue (`L04–L23`), while late layers (`L24–L39`) are `90–93%` domain-specific — enabling lossless `base_glue` + `delta_of` cartridges (`60.3%` library savings, exact `base_expert_map` slicing).

---

## Proof That Neither Half Works Alone

A common first question is: *"Is the 1B Host actually doing anything, or is `LoomCore` doing all the work?"*

Zeroing `Qwen4-35B`'s `17.9 GB` `L01 PLE` table collapses native `Qwen4` even with **all 256 dense experts intact** (`0.0%` Swahili, `4.2%` Niche Regions, `8.3%` Rare Medicine, `37.5%` 2×2 Multiplication). Plugging a foreign 1B host into PLE-less `LoomCore` (`0` PLE) recovers and beats both halves:

| Domain | `OLMo-2-1B` Alone | Native `Qwen4-35B` *(Zero PLE, 256E)* | Disjoint Rand Ctrl | **`OLMo-2-1B` + `LoomCore` + `.loomcart`** |
|---|---:|---:|---:|---:|
| **`swahili_vocab`** | `4.2%` | **`0.0%`** | `0.0%` | **`87.5%`** |
| **`hard_mult_2x2`** | `58.3%` | `37.5%` | `25.0%` | **`100.0%`** |
| **`finnish_vocab`** | `12.5%` | `66.7%` | `0.0%` | **`91.7%`** |
| **`python_unix_cli`** | `83.3%` | `66.7%` | `4.2%` | **`95.8%`** |
| **`sql_patterns`** | `50.0%` | `62.5%` | `12.5%` | **`87.5%`** |

**Why modular cartridges instead of a single dense 7B Q4 model?** `LoomCore` handles back-half decoding in Qwen4's backbone/vocab while the foreign 1B host supplies universal semantics—giving you three capabilities a monolithic 7B lacks: (1) hot-swappable, associative skill composition ($\mathcal{S}_A \cup \mathcal{S}_B$) with zero retraining or catastrophic forgetting, (2) live falsifiable proof (`0.0%` random controls) that domain skills live inside `5.6%` of sparse experts, and (3) cross-family linear representation portability across unrelated tokenizers and 3 MoE donor architectures.

---

## Verified Benchmarks (`LoomCore v1.1 Lite` + Q4 Cartridges, Zero 35B Loaded)

Every cartridge (`k=512`, `94.4%` of donor experts deleted) is harvested strictly via 24 probe prompts (zero probe/eval overlap) and evaluated on **first-token (`tok0`) exact match across `n=24` held-out 2-shot prompts per domain**, paired with its own layer-matched disjoint **Random Control** (`.ctrl`). *(Note: `loom` v0.1.0 ships the standalone runtime, CLI, interactive console, and lossless delta packer; `scry` provides static weight-geometry diagnostics, and the harvesting/key-fitting scripts are planned for a follow-up release.)*

### Starter 10-Cartridge Bay (`OLMo-2-1B` + `LoomCore v1.1 Lite`)

| Skill Cartridge (`906 MB` Q4, `145 ms` swap) | `OLMo-2-1B` Unplugged | **`+Loom` Single** | **`+Loom` Stacked** | **Disjoint Rand Ctrl** |
|---|---:|---:|---:|---:|
| **`swahili_vocab`** *(Swahili)* | `4.2%` | **`87.5%`** | `79.2%` | **`0.0%`** |
| **`finnish_vocab`** *(Finnish)* | `12.5%` | **`91.7%`** | `83.3%` | **`0.0%`** |
| **`korean_hangul`** *(Korean Script)* | `29.2%` | **`91.7%`** | **`91.7%`** | **`0.0%`** |
| **`japanese_kanji`** *(Japanese Kanji)* | `66.7%` | `87.5%` | **`91.7%`** | `37.5%` |
| **`rust_systems`** *(Rust Systems)* | `25.0%` | `66.7%` | **`87.5%`** | `4.2%` |
| **`music_theory`** *(Jazz & Harmony)* | `16.7%` | `75.0%` | **`83.3%`** | **`0.0%`** |
| **`hex_binary_math`** *(Hex / Bitwise)* | `20.8%` | **`79.2%`** | **`79.2%`** | `16.7%` |
| **`sql_patterns`** *(SQL)* | `50.0%` | `70.8%` | **`87.5%`** | `12.5%` |
| **`python_unix_cli`** *(Python / CLI)* | `83.3%` | **`95.8%`** | **`95.8%`** | `4.2%` |
| **`hard_mult_2x2`** *(2×2 Multiplication)* | `58.3%` | **`100.0%`** | **`100.0%`** | `25.0%` |

- **Cross-family portability (`Gemma-3-1B` → `OLMo-2-1B`, zero re-harvesting):** The 5 core cartridges harvested once on `Gemma-3-1B` lift `OLMo-2-1B` 5-skill mean **`41.7% → 89.2%`** and `Gemma-3-1B` **`60.0% → 90.0%`**.
- **Extended 12-Domain Wild & Specialist Suite (verified on `LoomCore Lite`):** `linux_kernel` **`45.8% → 100.0%`**, `tarot_arcana` **`16.7% → 91.7%`**, `rna_codons` **`16.7% → 91.7%`** (`0.0%` ctrl), `arabic_vocab` **`37.5% → 87.5%`** (`0.0%` ctrl), `esoteric_traditions` **`66.7% → 87.5%`**, `aviation_metar` **`50.0% → 75.0%`**.

### 3-Architecture MoE Donor Universality (`OLMo-2-1B` Host)

| MoE Donor Architecture | Structural OS | Interface / Gating Law | Sparse Cartridge (`85–94%` Pruned) | Disjoint Rand Ctrl |
|---|---:|---|---|---|
| **Alibaba `Qwen4-35B-A3B`** *(DeltaNet + 4-HC, 256E)* | `2.39 GB` (Lite) | 4-Bus `split_bus` + `zero_masked` | **`87.5–100.0%`** across 15+ domains | **`0.0%`** |
| **Google `Gemma-4-26B-A4B`** *(Post-Norm Transformer, 128E)* | `2.55 GB` (8-bit) | **`Post-Norm kept_mass` Scaling Law** | **`50.0%`** Arabic, **`41.7%`** Linux (`85.2%` pruned) | **`0.0%`** (6/6) |
| **NVIDIA `Nemotron-3-30B-A3B`** *(52L Mamba-2 SSM, 128E)* | `2.35 GB` (oQ6e) | **`1-Stream Embed+Delta` Law** | **`70.8%`** Linux, **`58.3%`** Arabic, **`45.8%`** Finnish (`90.5%` pruned) | **`0.0%`** (6/6) |

### Live Incremental KV-Cached Streaming (Apple Silicon Unified Memory)

| Live Configuration | Active RAM | Peak MLX RAM | Decode Speed | Multi-Token Hits |
|---|---:|---:|---:|---:|
| `OLMo-2-1B (Q4)` + `LoomCore Lite` + **1 Cart** | `4.45 GB` | **`4.76 GB`** | `32–33 tok/s` | `1/1` (`samaki`) |
| `OLMo-2-1B (Q4)` + `LoomCore Lite` + **5-Way Stack** | `6.57 GB` | **`6.69 GB`** | **`49.4 tok/s`** | `4/4` (`samaki`, `sairaala`, `1081`, `DISTINCT`) |
| `OLMo-2-1B (Q4)` + `LoomCore Lite` + **8-Cart Chimera** | `6.93 GB` | **`7.24 GB`** | **`52–68 tok/s`** | **`9/9`** (Py+Swahili `68.3 t/s`, 4-Lang `68.1 t/s`) |
| `Gemma-3-1B (BF16)` + `LoomCore Lite` + **5-Way Stack** | `7.44 GB` | **`7.60 GB`** | **`44.2 tok/s`** | `4/4` (`samaki`, `sairaala`, `1081`, `DISTINCT`) |

Full benchmark tables, ablations, and negative findings live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/SPEC.md](docs/SPEC.md).

---

## Honest Limitations

- **Multi-symbol compositional decoding nulls:** Fine-grained chess move-sequence naming (`chess_openings`, `12.5%`) and multi-letter Morse decoding (`morse_code`, `12.5%`) did not transfer as sparse `k=512` lookup circuits, cleanly bounding where associative expert cartridges end and multi-step compositional decoding begins.
- **Rare multi-subword continuation drift:** When a multi-subword answer (`Cysteine`, `Kybalion`, `io_uring`) is completely outside the 1B host's pretraining prior, feeding subword #1 back into the 1B host can tug subword #2 back toward the host's prior; host-tap damping / native continuation after `tok0` is an active improvement target.
- **Host quantization sensitivity:** `OLMo-2-1B` quantizes cleanly in-place to Q4 (`~0.85 GB`), whereas naive in-place Q4 quantization of `Gemma-3-1B` degrades math/SQL due to Gemma-3's `>65504` activation outliers (so `loom` keeps `Gemma-3-1B` in BF16 by default).
- **Platform focus today:** Pure-CPU package verification, inspection, delta packing, and Hugging Face pulls work on any OS; live inference currently targets Apple Silicon via MLX (`pip install -e ".[mlx]"`).

---

## Pure-CPU Tests

```bash
python -m unittest discover -s tests -v
```

---

## Ecosystem, Citation & Attribution

- **Foundational Paper:** [Reading Circuits from Static Weights](https://github.com/ROGUEWEIGHTS/reading-circuits-from-static-weights) ([DOI: 10.5281/zenodo.25643571](https://doi.org/10.5281/zenodo.25643571))
- **Showcase & Browsable Cartridge Library:** [rogueweights.com](https://rogueweights.com)
- **Hugging Face Weights:** [huggingface.co/RogueWeights](https://huggingface.co/RogueWeights)
- **Weight-Geometry Scanner:** [github.com/rogueweights/scry](https://github.com/rogueweights/scry)
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md) · **Citation:** [CITATION.cff](CITATION.cff)
- **Contact:** [ROGUEWEIGHTS@tutamail.com](mailto:ROGUEWEIGHTS@tutamail.com)

Code is licensed under **Apache-2.0** ([LICENSE](LICENSE)). See [NOTICE](NOTICE) for upstream open-weight model attributions.
