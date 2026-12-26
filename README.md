# Loom

**Zero-data 3D weight-geometry MoE cartography, standalone `~2.8 GB` `LoomCore` Reasoning OS, and cross-family hot-swappable `.loomcart/` Knowledge Cartridges.**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Runtime](https://img.shields.io/badge/MLX-Pure%20MLX%20Standalone-black.svg)](src/loom/runtime/qwen4_backbone.py)
[![scry](https://img.shields.io/badge/Weight%20Scanner-rogueweights%2Fscry-8b5cf6.svg)](https://github.com/rogueweights/scry)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25643571.svg)](https://doi.org/10.5281/zenodo.25643571)

---

## 1. The Core Insight

Inside a large Mixture-of-Experts model (`Qwen4-35B-A3B`, `Qwen3.5-397B-A17B`, `gpt-oss-120b`, `Nemotron-3-30B`, `Gemma-4-26B`), the connected **Reasoning / Control OS** (`~2.5%–6.3%` of weights: `~2.4–5.5 GB`) is physically separable from the **Routed Specialist Knowledge Banks** (`93.6%–97.5%` of weights).

Loom extracts that `~2.8 GB` Structural OS (`LoomCore`) one shard at a time (`< 3 GB` RAM, zero full donor load), maps domain and blind specialist circuits out of static weights via **`scry` 3D tensor geometry**, and drives `LoomCore` cross-family from a tiny `1B` host (`OLMo-2-1B`, `Gemma-3-1B`) through a `54–96 MB` linear **Plato's Key** (`.loomkey`) with hot-swappable Q4 `.loomcart/` cartridges (`906 MB` standalone / `~253 MB` lossless delta) — **zero fine-tuning, zero distillation, zero host weight modification**.

```text
  +---------------------------+      +-------------------------+
  | 1B Host (OLMo-2 / Gemma3) |----->| .loomkey (Plato's Key)  |
  | ~0.85 GB Q4, untouched    | taps | 54-96 MB scaled FP16    |
  +---------------------------+      +------------+------------+
                                                  | [s0, s1, s2] universal semantics
  +---------------------------+                   v
  | LoomCore L00 Tape Forge   |---- s3 ----> +------------------------------------+
  | 0.45 GB Q4 (verbatim IDs) |  (verbatim)  | LoomCore Structural OS (L04..L39)  |
  +---------------------------+              | 2.39 GB pure-MLX 4-Bus Backbone    |
                                             | Zero 17.9 GB PLE · Zero 35B load   |
  +---------------------------+              +-----------------+------------------+
  | scry 3D MoE Cartographer  |                                ^
  | static_scry_3d_dc (0 txt) |---- .loomcart/ Q4 -------------+
  | manifold_scry_3d (raw txt)|    zero_masked native gating   |
  +---------------------------+    associative union (A u B)   v
                                             Live Stream: 44-68 tok/s · 4.5-7.2 GB RAM
```

---

## 2. Three-Tier Truthful Discovery Taxonomy

Every `.loomcart/` manifest in Loom enforces a strict `discovery_mechanism` enum (`loom verify` rejects legacy or misleading labels). We explicitly separate our geometric methods from standard prompt-probing baselines:

| Tier / `discovery_mechanism` | Input Data & Compute | What It Solves (Verified on Standalone `LoomCore` + `OLMo-2-1B`) |
|---|---|---|
| **`static_scry_3d_dc`** *(Zero-data weight geometry)* | **0 prompts, 0 text, 0 forward passes.** Gauge-invariant 3D SwiGLU/GeGLU sketches (`E_3d`, `U_out`, `U_in`, `mu_out`) + per-layer DC-cleaned cross-layer circuit graph (`A_rw_dc` + `A_cf_dc`). | **Zero-prompt `Base-Glue`:** `180.33` docked English prose PPL (**beats 22-prompt empirical `Base-Glue` `180.74`**).<br>**Blind cross-layer cartography:** `Qwen4` (`Q=0.652`, 28 communities), `Gemma-4` (`Q=0.629`, 24 communities).<br>**Vocab-seeded static domains:** `83.3%` Python, `54.2%` Arabic, `50.0%` SQL (`43.8%` 6-domain mean vs `6.9%` random ctrl). |
| **`manifold_scry_3d`** *(Unstructured text on 2.84 GB OS + static `scry` Atlas)* | **Unstructured raw `.txt` paragraphs only** (0 Q&A templates, 0 eval collisions, **0 35B donor forward passes**; `5.55 GB` peak MLX on Standalone `LoomCore` OS). | **6-domain `tok0` mean:** **`67.4%`** vs `54.9%` `unstructured_router_only_baseline` (**`+12.5 pp`**).<br>**`hard_mult_2x2`:** **`87.5%`** vs **`25.0%`** router-only (**`+62.5 pp`**).<br>**`arabic_vocab`:** **`87.5%`** (ties 35B `prompt_rms_baseline`).<br>**True zero-shot panel:** **`4/6`** (`7/10` with blind prompts), **beating 35B `prompt_rms_baseline` (`3/6`)**. |
| **`prompt_rms_baseline`** *(Explicitly labeled comparator)* | 24 hand-crafted Q&A probe prompts run forward through the **full 35B donor**. | Higher on matching 2-shot Q&A `tok0` templates (`89.6%`), but **loses to `manifold_scry_3d + static_glue` on true zero-shot open-ended generation (`3/6` vs `4/6`)** and collateral English PPL (`151.5` vs `142.6`). |

### Ablation Ladder on `hard_mult_2x2` (Proving `scry` 3D Geometry + Graph Diffusion Drives the Gain)

On disjoint unstructured arithmetic prose (`0` eval operands or products in the text, `0` 35B donor forward passes):

| Discovery Arm (`k=512` Q4, Standalone `LoomCore` + `OLMo-2-1B`) | `hard_mult_2x2` `tok0` EM | 6-Domain Mean EM |
|---|---:|---:|
| `random_ctrl` (layer-matched disjoint) | `20.8%` | `6.9%` |
| `unstructured_router_only_baseline` *(raw router top-k probs only)* | `25.0%` | `54.9%` |
| `manifold_uin_only_no_router` *(pure un-routed static 3D `U_in`)* | `58.3%` | `44.5%` |
| `manifold_scry_3d_nograph` *(router-cone-gated 3D `U_in`, no graph)* | `75.0%` | `65.3%` |
| **`manifold_scry_3d`** *(3D `U_in` + `A_rw_dc` + `A_cf_dc` diffusion)* | **`87.5%`** | **`67.4%`** |

---

## 3. Skeptic-Preemption Audit (Every Control Side-by-Side)

All numbers below are from Standalone pure-MLX `LoomCore-v1.1-qwen4-lite` (`2.84 GB`, verified `logit_cos = 0.9995` parity against reference) + `OLMo-2-1B Q4` (`0.85 GB`) with zero 35B donor loaded.

### 3.1 Five-Core 4-Way Component Dissociation

Does neither the `1B` Host alone nor Native `LoomCore` alone (zero Host, zero `17.9 GB` PLE) explain the score?

| Condition (5 Core Domains: Swahili, Finnish, Mult 2×2, Python, SQL) | `Host Alone` (`OLMo-2-1B`) | `Native LoomCore Alone` *(No Host)* | `Random Ctrl` *(Disjoint)* | **`Host + LoomCore + .loomcart`** | Beats Both Halves |
|---|---:|---:|---:|---:|:---:|
| **`manifold_scry_3d`** *(unstructured text, 0 donor fwd)* | `37.5%` | `8.3%` | `5.8%` | **`63.3%`** | **`5/5`** |
| **`prompt_rms_baseline`** *(24-prompt 35B comparator)* | `37.5%` | `31.7%` | `9.2%` | **`90.0%`** | **`5/5`** |

### 3.2 True Zero-Shot Open-Ended Panel (`53–62 tok/s`, Zero Few-Shot Templates)

Evaluated on 6 open-ended multi-sentence tasks (Swahili, Finnish, Rust `Arc<Mutex<T>>`, Music Theory, SQL `SELECT DISTINCT`, and 4-language Chimera) with **zero shared prompt templates**:

| System Configuration | Zero-Shot Panel (6 Standard) | With 4 Blind-Community Prompts (10 Total) | Decode Speed |
|---|---:|---:|---:|
| `Random Ctrl` (`disjoint + static_glue`) | `0/6` | `0/10` | `~55 tok/s` |
| `Host Alone` (`OLMo-2-1B Q4`) | `1/6` | `4/10` | — |
| `prompt_rms_baseline` *(35B 24-prompt comparator)* | `3/6` | — | `~55 tok/s` |
| **`manifold_scry_3d + static_base_glue_dc_rwcf`** | **`4/6`** | **`7/10`** | **`53–62 tok/s`** |

Notably, `manifold_scry_3d + static_base_glue_dc_rwcf` solved `zs_finnish_sentence` (`hospital = sairaala`) and `zs_chimera_polyglot` (`Maji` + `vesi`) where template-harvested `prompt_rms_baseline` echoed.

### 3.3 Zero-Data Blind Cartography (`Qwen4-35B` & `Gemma-4-26B`) — Honest Framing

Running orthogonal Base-Glue peeling + spectral/Louvain clustering on **static weights alone (0 prompts, 0 text)** recovered modular cross-layer specialist communities in two unrelated architectures:
- **Alibaba `Qwen4-35B-A3B`** (`9,216` SwiGLU experts): `28` blind communities, modularity **`Q = 0.652`**, `mean non-base orth_frac = 0.881`.
- **Google `Gemma-4-26B-A4B`** (`3,840` GeGLU experts): `24` blind communities, modularity **`Q = 0.629`**, `mean non-base orth_frac = 0.793` (Code/API, STEM/Econ, SQL, Math, Indic/CJK).

On `Qwen4`, mounting blind `Comm #16` (auto-labeled Law/Economics from $W_U$) and `Comm #10` (auto-labeled Biochemistry/Medicine from $W_U$) alongside zero-prompt `static_base_glue_dc_rwcf` demonstrates **zero-data causal specialist isolation & routing inside Qwen4**:
- **Causal isolation inside `Host + LoomCore`:** `random_ctrl + static_glue` collapses to **`0.0%`** on both probes (`Native LoomCore + glue = 0.0%`), whereas mounting blind `Comm #16` restores **`87.5%`** (`7/8`) and `Comm #10` restores **`75.0%`** (`6/8`, up from `50.0%` after DC-cleaned static glue cured stutter).
- **Honest Host-alone caveat:** On those 8 basic English definition items, `OLMo-2-1B` Host alone already scores `87.5%` (Law/Econ) and `100.0%` (Biochem/Med). We therefore frame `Comm #16`/`#10` strictly as **blind causal routing isolation inside Qwen4** — not as teaching `OLMo-2-1B` new English trivia — with the one genuine zero-shot lift over Host occurring on `zs_blind_c10_insulin` (`Host=False`, `Loom+Comm#10=True`, `random_ctrl=False`).

### 3.4 Zero Collateral Damage on Neutral English Prose PPL

Mounting `scry` cartridges + zero-prompt `static_base_glue_dc_rwcf` **improves** docked neutral English prose perplexity rather than degrading it:

| Mounted Stack on Standalone `LoomCore` + `OLMo-2-1B` | Docked Neutral English Prose PPL |
|---|---:|
| Bare `LoomCore` (0 experts mounted) | `491.7` |
| `1 × manifold_scry_3d` cartridge | `329.5` |
| `5 × manifold_scry_3d` cartridges | `283.1` |
| Zero-prompt `static_base_glue_dc_rwcf` alone (`0` prompts) | `193.1` *(on this 4-passage panel; `180.3` vs `180.7` 22-prompt empirical on Gate 1A prose)* |
| `5 × prompt_rms_baseline` stack | `151.5` |
| **`5 × manifold_scry_3d` + `static_base_glue_dc_rwcf`** | **`142.6`** *(zero collateral damage)* |

### 3.5 Cross-Donor Scaling Summary (`26B → 397B`, 5 Labs)

| MoE Donor | Total Size → OS Size | Architecture & Interface Law | Runtime Status |
|---|---:|---|---|
| **Alibaba `Qwen4-35B-A3B`** | `46 GB → 2.84 GB` (`6.2%`) | DeltaNet + QSA + 4-Bus HC (`split_bus` + `zero_masked`) | **Supported in v0.2 standalone runtime + `scry_moe` atlas** |
| **Google `Gemma-4-26B-A4B`** | `28 GB → 2.55 GB` | Post-Norm GeGLU Transformer (`kept_mass` law) | **`scry_moe` atlas supported**; runtime consolidation planned |
| **NVIDIA `Nemotron-3-30B-A3B`** | `30 GB → 2.35 GB` | 52L Mamba-2 SSM (`1-Stream Embed+Delta` law) | Verified research proof (`95.8%` Linux / `58.3%` Arabic, `0%` ctrl) |
| **OpenAI `gpt-oss-120b`** | `63 GB → 2.39 GB` (`26.5×`) | No-shared-expert MoE (`renorm_if_hit` law) | Verified research proof (`91.7%` Arabic / `95.8%` stack, `0%` ctrl) |
| **Alibaba `Qwen3.5-397B-A17B`** | `224 GB → 5.52 GB` (`2.5%`) | 60L Hybrid MoE (`14.7 MB` SVD-600 key, `40–58 tok/s`) | Verified research proof (`88.9%` 6-way mean; runtime consolidation next) |
| **Zhipu `GLM-5.3-Flash`** | `204 GB → 14.36 GB` | 4-stream mHC (`s0` semantic vs `s1–s3` verbatim) | Verified research proof (`66.7%` Arabic vs `-41.7 pp` `s3` ablation) |

---

## 4. Quickstart & Unified `loom` CLI

```bash
# Install pure-CPU tools & tests (works on Linux / macOS)
pip install -e .
python -m unittest discover -s tests -v

# Install with Apple Silicon MLX runtime
pip install -e ".[mlx]"

# 1. Stream-extract standalone LoomCore OS (< 3 GB RAM, zero 35B load)
loom extract-core --donor-dir /path/to/qwen4-mlx --out-dir ~/.cache/loom/LoomCore-qwen4

# 2. Scan reusable zero-prompt scry 3D MoE Atlas (Qwen4 SwiGLU or Gemma-4 GeGLU)
loom scan-atlas --donor-dir /path/to/qwen4-mlx --out-dir /path/to/atlas

# 3. Discover zero-prompt Base-Glue, blind communities, or unstructured-text manifold cartridges
loom discover base-glue --atlas /path/to/atlas/scry_moe_atlas_L04_L39.npz --out-manifest base_glue.json
loom discover blind --atlas /path/to/atlas/scry_moe_atlas_L04_L39.npz --out-dir /path/to/blind
loom discover manifold --atlas /path/to/atlas/scry_moe_atlas_L04_L39.npz \
  --core ~/.cache/loom/LoomCore-qwen4 --text-dir /path/to/raw_txt \
  --domain-id my_domain --out-manifest my_domain.json

# 4. Pack direct Q4 safetensors .loomcart/ and compress libraries with lossless Base-Glue + Delta
loom pack-cart --donor-dir /path/to/qwen4-mlx --manifest my_domain.json --out-dir my_domain.loomcart
loom delta-pack --base-glue base_glue.loomcart --cartridges *.loomcart --out-dir ./delta_lib

# 5. Verify strict discovery_mechanism + SHA-256, stream generate, or launch interactive deck
loom verify my_domain.loomcart
loom inspect my_domain.loomcart
loom generate --models-dir ~/.cache/loom --mount base_glue.loomcart my_domain.loomcart \
  --prompt "In Finnish, what is the exact word for 'hospital'?\nAnswer:" --stats
loom console --models-dir ~/.cache/loom

# 6. Start OpenAI-compatible HTTP/SSE server with Automatic Cartridge Paging & chat client
loom serve --models-dir ~/.cache/loom --port 8790   # or --mock for zero-GPU dry-run
loom chat --url http://127.0.0.1:8790
```

Set `LOOM_HOME` (default `~/.cache/loom`) or pass `--models-dir` to point `loom` at any local asset root.

---

## 5. Honest Limitations & Roadmap

- **Latin-BPE subword limit on pure 0-text static seeds:** Zero-prompt `static_scry_3d_dc` excels on Base-Glue (`180.3` PPL), blind communities (`Q=0.652`), code (`83.3%` Python, `50.0%` SQL), and non-Latin scripts (`54.2%` Arabic), but struggles on Latin-script agglutinative languages (`swahili`/`finnish` `8–29%`) and multi-digit arithmetic (`37.5%`) because generic subwords overlap English. Adding lightweight unstructured raw text on the `2.84 GB` `LoomCore` OS (`manifold_scry_3d`, 0 templates, 0 donor forwards) lifts arithmetic to `87.5%` and closes much of that gap, while Swahili/Finnish few-shot `tok0` (`45.8–62.5%`) still trails 35B `prompt_rms_baseline` (`87.5–91.7%`) despite beating it on true zero-shot prose.
- **Qwen4-first standalone runtime in `v0.2`:** The standalone runtime (`src/loom/runtime/`) currently ships the self-contained pure-MLX Qwen4 4-Bus engine, while `scry_moe.atlas` supports both Qwen4 SwiGLU and Gemma-4 GeGLU. Consolidating the `Qwen3.5-397B` (`5.52 GB` OS + `14.7 MB` SVD-600 key) and multi-donor runtimes into `src/loom/runtime/` is next.
- **Dynamic mid-stream cartridge paging:** Today cartridges are mounted or union-stacked before generation (`≤ 8` active cartridges). Automatic virtual-memory cartridge paging mid-stream across large libraries is on the roadmap.
- **Platform:** Pure-CPU cartography, schema verification, Plato's Key fitting, and lossless delta packing run on any OS; live inference targets Apple Silicon via MLX.

---

## Ecosystem & Attribution

- **Paper:** [Reading Circuits from Static Weights](https://github.com/ROGUEWEIGHTS/reading-circuits-from-static-weights) ([DOI: 10.5281/zenodo.25643571](https://doi.org/10.5281/zenodo.25643571))
- **Zero-Data Scanner:** [github.com/rogueweights/scry](https://github.com/rogueweights/scry)
- **Weights & Showcase:** [huggingface.co/RogueWeights](https://huggingface.co/RogueWeights) · [rogueweights.com](https://rogueweights.com)
- **License:** Apache-2.0 ([LICENSE](LICENSE)) · Upstream model attributions in [NOTICE](NOTICE) · Format spec in [SPEC.md](SPEC.md)
