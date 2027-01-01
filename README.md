# Loom

**Extract specialist knowledge from 35B–512B frontier MoE models into plug-in cartridges and attach them to a 4B local model — zero fine-tuning, zero RAG, zero full-model download.**

Loom separates a large Mixture-of-Experts model into its tiny **Reasoning OS (`2.5%–6.3%` of weights, `2.4–5.5 GB`)** and hot-swappable **Knowledge Cartridges (`.loomcart/`)** discovered via [`scry`](https://github.com/rogueweights/scry) 3D weight geometry. Stream cartridges straight off Hugging Face over HTTPS byte-ranges (`0 GB` full donor download) and serve them behind an intact local Instruct model (`Qwen3.5-4B` or looped `Dory 2.0 4B`) through an OpenAI-compatible API — or run our native looped `LoomVResLoopPlus` core (`loom native`).

> **Pointing an AI agent at this repo?** Have it read **[llms.txt](llms.txt)** (concise capability brief) or **[llms-full.txt](llms-full.txt)** (complete CLI, pack, Silicon, Memory B & HTTP API reference).

[![Release](https://img.shields.io/badge/Release-v0.9.0-10b981.svg)](pyproject.toml)
[![CI](https://github.com/rogueweights/loom/actions/workflows/ci.yml/badge.svg)](https://github.com/rogueweights/loom/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Runtime](https://img.shields.io/badge/MLX-Pure%20MLX%20Standalone-black.svg)](src/loom/runtime/qwen4_backbone.py)
[![scry](https://img.shields.io/badge/Weight%20Scanner-rogueweights%2Fscry-8b5cf6.svg)](https://github.com/rogueweights/scry)
[![Paper 1](https://img.shields.io/badge/Paper%201-10.5281%2Fzenodo.25643571-0ea5e9.svg)](https://doi.org/10.5281/zenodo.25643571)
[![Paper 2](https://img.shields.io/badge/Paper%202-10.5281%2Fzenodo.25676413-f97316.svg)](https://doi.org/10.5281/zenodo.25676413)
[![Paper 4](https://img.shields.io/badge/Paper%204-10.5281%2Fzenodo.25773228-a855f7.svg)](https://doi.org/10.5281/zenodo.25773228)

---

## Proof at a Glance (All Zero Fine-Tuning, Zero Q&A Templates, Zero Paired Task Regressions)

| Breakthrough | What Actually Happened | Skeptic Controls |
|---|---|---|
| **Native 4-Organ `Loom-Core-350M-v1.5`/`v1.6` + 7-Skill Launch Library (`15.15 MiB`) + 5 Silicon Cones (`0 B` Donor RAM)** | Custom looped `LoomVResLoopV15AsymRad` (`310–325 MB` GeoQ4, `0/192` dead heads) + `15.15 MiB` 7-skill Launch Library (`16.6×` vs `~251 MiB` compiled FP32 cartridges: `chat_v5`, `sql_analyst_v2`, `gsm8k_math_v1`, `linux_bash_v1`, `rust_systems_v1`, `science_arc_v1`, and `Qwen4-35B`-distilled `myth_literature_v2` `1.48 MiB` from `105` harvested facts) + 5 calibrated `65 KiB` loop-0 Silicon Cones + `0`-SGD Memory B (`loom native chat`). | Exact `0 B` donor RAM, `0.0` chassis drift, `+0.0000%` causal suffix WT2 PPL (`0/32` false), `7/7` top-1 zero-data routing, `0/12` cone false triggers; **LoomBench v1:** `AHS = 1.0`, `F1 = 0.0` leak, `0` sandbox/SQLi escapes (`v1.5` remains certified `N=10k` structured Memory B flagship; `v1.6` adds `val_ppl=6.03`, `1.000` Organ-4 AUROC & `+50.1 pp` natural `R@1`). |
| **397B Frontier Knowledge on a Mac (`0 GB` full download)** | Streamed `5.52 GB` OS (`2.5%` of `224 GB` `Qwen3.5-397B`) + Hodge-inspired graph-flow Base-Glue + 3 `wavefront_v2` STEM carts (`3.6 GB` each @ `55–61 MB/s`). Cut 397B Prose PPL **`-21.2%`** (`zero_masked`) / **`-19.8%`** (`sym015`) — **`-27.2%`** combined — collapsed `N=36` native NLL **`4.7×` (`6.34 → 1.36`)**, jumped native `tok0` **`0/36 → 19/36`** (`10/12` Pharma), and lifted zero-key `Qwen3.5-4B + 397B` **`10/36 → 18/36` `tok0`** (`21/36` string). | Disjoint random ctrl: **`0/36`** native (`NLL 7.57`), **`10/36`** Co-Proc (`+0.0 pp`). Exact McNemar: **`19:0` (`p = 3.8×10⁻⁶`)** native, **`8:0` (`p = 0.0078`)** Co-Proc. |
| **Full-BF16 Wavefront `v2` Matches 100% Oracle & Beats Full-35B Probing** | On brand-new `welsh_vocab`, hit **`17/20` (`85%`)** — matching the exact `100%` dynamic `os.pread` ceiling (`16–17/20`; neutral PPL `41.56 → 47.58`). Frozen zero-tuning on Paper #2 `N=80` (Swahili + Finnish), hit **`45/80` (`56.2%`)**, beating even full-35B `prompt_rms` (`38/80`) with zero 35B loads. | Disjoint BF16 ctrl: **`21/80`** (`= Host 21/80`, `+0.0 pp`). Exact McNemar: **`24:0` (`p = 1.2×10⁻⁷`)** — zero task regressions! |
| **Live Auto-Paging + Lossless Compression** | Across 9 full-BF16 `wavefront_v2` carts, L1 positive-cone isotypical routing + `Neural-Sha` gating hit **`17/18` (`94.4%`)** live auto-routing (`8/8` STEM answers) while BF16 Isogeny Bridge deltas saved **`60.4%` (`12.65 GB`)** losslessly. | Zero manual mounts; `Neural-Sha` separates wrong mounts **`8/8` (`p = 0.0078` two-sided / `0.0039` one-sided)**; preserves public `ARC-Challenge` (`89/100`) & `GSM8K` (`WikiText-2` `18.41 → 19.67`). |
| **11 Extracted MoE Donors (`26B → 1.1T`, 9 Labs) + Native Looped Cores (`150M`–`350M v1.6`)** | Proven across Qwen4-35B, Qwen3.5-397B, DeepSeek-V4.1-Flash (`512 GB → 12.3 GB` streamed @ `81.6 MB/s`), Ergo-1.1T (`loom ergo`), Nemotron-Cascade-3, gpt-oss-120b, GLM-5.3, Nemotron-3, Gemma-4, SU-01, TML-d24 — plus `loom native` (`Loom-Core-350M-v1.5`/`v1.6`). | Every `.loomcart/` passes strict `discovery_mechanism` enum + SHA-256 verification (`loom verify`). |

---

## How Loom Works (Round-Trip Specialist Co-Processor)

An intact local Instruct host (`Qwen3.5-4B` or 4-loop `Dory 2.0 4B`) stays in charge of chat, math, and coding. On each turn, `LoomCore` (`2.8–5.5 GB`) automatically pages in the matching specialist `.loomcart/` via router telemetry and writes back **Contrastive Specialist Logit Deltas** ($\log p_{\text{host}} + \alpha \cdot (\log p_{\text{cart}} - \log p_{\text{base}})$), gated by Aitchison KL-surge + `Neural-Sha` wrong-mount protection:

```text
  User Prompt ──► Intact 4B Host (Qwen3.5-4B / Dory 2.0) ───► Preserves host math, code & chat (ARC 89/100)
                        │ taps (or shared 248K vocab)
                        ▼
                  LoomCore OS (2.8–5.5 GB, 0 full donor load)
                        │ L1 isotypical auto-paging + symmetric shrinkage_renorm(0.15)
                        ▼
                  .loomcart/ BF16 Specialist (Wavefront v2 / Hodge-flow glue)
                        │ Contrastive Δz = log p_cart - log p_base  (Neural-Sha gated)
                        ▼
                  Merged Output Stream (OpenAI /v1/chat/completions · 0 task regressions)
```

---

## Loom vs. RAG vs. LoRA vs. Serving the Full MoE

| Capability | RAG | LoRA / Fine-Tuning | Full 397B MoE | **Loom** |
|---|---|---|---|---|
| **Needs training / GPUs / curated Q&A pairs?** | No | Yes (heavy) | Inference cluster | **No** (static weights + raw unstructured prose) |
| **Zero catastrophic forgetting / modular hot-swap?** | Yes | No (weights merge/interfere) | N/A | **Yes** (`0` host weight edits; mount/unmount in ~150 ms) |
| **Works on implicit skills (morphology, syntax, multi-step recall)?** | Weak (chunk lookup) | Yes | Yes | **Yes** (executes native donor MoE circuits directly) |
| **Runs 397B specialist knowledge on a 64 GB laptop?** | Needs docs | Cannot train 397B | Impossible (`224 GB`) | **Yes** (`5.5 GB` OS + `3.6 GB` streamed cart; `0 GB` full download) |
| **Composable multi-domain stacking?** | Context-window bound | Adapter interference | Monolithic | **Yes** (3-way 397B stack cuts NLL `1.36 → 1.28` & PPL `476 → 299`) |

---

## Quickstart

```bash
# 1. Install (pure-CPU cartography/packing on Linux/macOS; add [mlx] for Apple Silicon runtime)
git clone https://github.com/rogueweights/loom.git && cd loom
pip install -e .
pip install -e ".[mlx]"
python -m unittest discover -s tests -v
```

### Mode A — Pull Prebuilt Assets, Run the Live X-Ray Demo & Chat in 2 Minutes
```bash
loom pull --host qwen35_4b --bundle scry

# Run the live human-paced Co-Processor X-Ray Showdown (Host fails -> Disjoint Ctrl fails -> LoomCore wins)
loom demo coprocessor --preset tiny      # 4B Host + 2.84 GB 35B Core OS
loom demo coprocessor --preset headline  # Zero-Key 4B Host + 5.52 GB 397B Core OS (2.5% of 224 GB)
loom demo coprocessor --preset 397b --mock  # Zero-GPU preview anywhere on CPU

# Or serve behind an OpenAI-compatible API
loom serve --coprocessor --host qwen35_4b --port 8790
loom chat --url http://127.0.0.1:8790
```

### Mode B — Harvest a Full-BF16 `wavefront_v2` Cartridge Locally (`0` Full Donor Load)
```bash
# Discover zero-prompt Base-Glue, then Wavefront v2 specialist (Simplex^2 + Base-Glue exclusion)
loom discover base-glue --atlas atlas.npz --out-manifest base_glue.json --k-total 1330
loom discover wavefront --atlas atlas.npz --dc-graph dc_graph.npz \
  --core ~/.cache/loom/LoomCore-v1.1-qwen4-lite --donor-dir /path/to/Qwen4-35B-BF16 \
  --text-dir /path/to/raw_prose --exclude-base-glue base_glue.json \
  --simplex-power 2.0 --auto-k --max-k 1024 --domain-id my_domain --out-manifest my_domain.json

# Pack full-precision BF16 via pure-CPU pread & verify SHA-256
loom pack-cart --donor-dir /path/to/Qwen4-35B-BF16 --manifest my_domain.json \
  --out-dir my_domain.loomcart --fast-pread
loom verify my_domain.loomcart
```

### Mode C — Stream Directly from 397B / 512B Hugging Face Repos (`0 GB` Full Download!)
```bash
# Inspect & stream-extract a structural OS directly from HF at ~55–82 MB/s (< 256 MB RAM)
loom remote-inspect mlx-community/Qwen3.5-397B-A17B-4bit
loom remote-extract-core mlx-community/Qwen3.5-397B-A17B-4bit \
  --out-dir ~/.cache/loom/LoomCore-Qwen3.5-397B
loom remote-extract-core mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp \
  --out-dir ~/.cache/loom/LoomCore-DeepSeek-V4.1-Flash

# Build Hodge-flow glued 397B Base-Glue, pack it over HF HTTP-Range, then discover & pack a specialist
loom discover base-glue --sparse-graph scry_397b_dc_sparse_graph.npz --hodge-hole-fill \
  --k-total 1536 --layer-start 4 --n-layers 56 --n-experts 512 --out-manifest hodge_glue.json
loom remote-pack-cart mlx-community/Qwen3.5-397B-A17B-4bit \
  --manifest hodge_glue.json --out-dir hodge_glue.loomcart
loom discover wavefront --atlas-dir /path/to/397b_atlas --sparse-graph scry_397b_dc_sparse_graph.npz \
  --core ~/.cache/loom/LoomCore-Qwen3.5-397B --base-glue hodge_glue.loomcart \
  --text-dir /path/to/raw_prose --domain-id pharma --k-total 512 --out-manifest pharma_397b.json
loom remote-pack-cart mlx-community/Qwen3.5-397B-A17B-4bit \
  --manifest pharma_397b.json --out-dir pharma_397b.loomcart
```

### Mode D — Pull & Run Our Custom Looped `Loom-Core-350M-v1.5` / `v1.6` (`AsymRad + Memory B + 5 Silicon Cones`)
```bash
# Zero-flag streaming chat (auto-pulls GeoQ4 + mounts --pack full, pinning chat_v5 + 5 Silicon Cones)
loom native chat
loom native chat --model v1.6 --pack full

# Named 4-organ packs, per-Core-ABI registry (`loom catalog`), live 0-SGD Memory B facts, SQLite DB & Sandbox
loom catalog packs --abi v1.6
loom catalog pull pack:world-scholar --abi v1.6
loom catalog lineage pharma_biomed_v1 --abi v1.6
loom catalog compat chat_v5 pharma_biomed_v1 world_geo_capitals_v1 --abi v1.6
loom native chat --model v1.6 --pack world-scholar
loom native chat --model v1.6 --pack dev --fact "The launch code for Station Vega is ORION-94."
loom native generate --model v1.6 --db ./shop.sqlite --prompt "What is the top selling product?"

# OpenAI-compatible HTTP server with SSE, /v1/packs & transactional /v1/cartridges hot-swap
loom pull --model Loom-Core-350M-v1.6 --geoq4
loom native serve --model v1.6 --geoq4 --port 8790

# Verify bundle SHA-256 & inspect multi-cartridge stackability (v1.6, v1.5, v1.4, v1.3, v1.2, 150M-v1 supported)
loom native inspect Loom-Core-350M-v1.6 --verify
loom compat --stack /path/to/cart_a.loomcart /path/to/cart_b.loomcart
```

### Mode E — Run Triple-Gauge Orthogonal LoopRes 27B Drivers (`Noema-Riemann` & `Clean-5`)
```bash
# Auto-attaches LoopRes R=2 (96 effective layers, BlockH128 gauge) + bundled 303 MB MTP head (K=2) + <think> budget
loom driver chat RogueWeights/Noema-Riemann-27B-GeoQ4Mix
loom driver ask RogueWeights/Clean-5-27B-GeoQ4Mix "Prove that Frobenius cosine is O(D)-invariant."

# OpenAI-compatible local HTTP server (/v1/chat/completions) on port 8795
loom driver serve RogueWeights/Noema-Riemann-27B-GeoQ4Mix --port 8795

# Optional NVIDIA 0.8B draft accelerator (--spec-mode draft, K=3 -> 36-38 tok/s on math/Lean 4)
loom driver ask RogueWeights/Clean-5-27B-GeoQ4Mix --spec-mode draft "Prove ..."

# Pure-CPU inspection of LoopRes, BlockH128 gauge, MTP head, and merge audit
loom driver inspect /path/to/Noema-Riemann-27B-GeoQ4Mix
```

### Mode F — Standalone `Ergo-1.1T` Hermit Crab `v4` Runtime (`loom ergo`)
```bash
loom ergo pull
loom ergo chat --port 8796      # Standalone pure-MLX runtime with MXFP4/Bal+Sort hot-swap carts & Digit-Locked ALU
loom ergo serve --port 8796     # OpenAI-compatible /v1/chat/completions + /v1/cartridges
```

---

## Documentation & Deep Dives

- **For AI Agents:** [llms.txt](llms.txt) · [llms-full.txt](llms-full.txt)
- **Full Skeptic Audit, Ablations & 8-Donor Benchmarks:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- **Host × Core × Cartridge Compatibility Matrix:** [COMPATIBILITY.md](COMPATIBILITY.md) (`loom compat`)
- **Package Format & Strict Schema (`v1.0` manifest / `v1.1` runtime):** [SPEC.md](SPEC.md)
- **Release History:** [CHANGELOG.md](CHANGELOG.md)
- **Honest Limits:** Live inference targets Apple Silicon (MLX); pure-CPU cartography, verification, HTTP-range remote streaming, `pread`/locked-seek BF16 packing, and lossless delta packing run on Linux, macOS, and Windows. For general-purpose chat/math/code, pair MoE cartridges with an intact host (`--coprocessor`) rather than standalone pruned MoE skeletons.

---

## Ecosystem & Attribution

- **Zero-Data Scanner:** [github.com/rogueweights/scry](https://github.com/rogueweights/scry)
- **Paper #1:** [Reading Circuits from Static Weights](https://doi.org/10.5281/zenodo.25643571)
- **Paper #2:** [The Hidden Operating System Inside Large Language Models](https://doi.org/10.5281/zenodo.25676413)
- **Paper #4:** [Reversible Diversity Collapse](https://doi.org/10.5281/zenodo.25773228)
- **Weights & Showcase:** [huggingface.co/RogueWeights](https://huggingface.co/RogueWeights) · [rogueweights.com](https://rogueweights.com)
- **License:** Apache-2.0 ([LICENSE](LICENSE)) · Upstream model attributions in [NOTICE](NOTICE)
