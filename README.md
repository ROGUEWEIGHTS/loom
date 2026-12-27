# Loom

**Zero-data 3D weight-geometry MoE cartography, standalone `2.8–5.5 GB` `LoomCore` Reasoning OS, Round-Trip Specialist Co-Processor, and OpenAI-compatible hot-swappable `.loomcart/` Knowledge Cartridges.**

[![Release](https://img.shields.io/badge/Release-v0.6.0-10b981.svg)](pyproject.toml)
[![CI](https://github.com/rogueweights/loom/actions/workflows/ci.yml/badge.svg)](https://github.com/rogueweights/loom/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Runtime](https://img.shields.io/badge/MLX-Pure%20MLX%20Standalone-black.svg)](src/loom/runtime/qwen4_backbone.py)
[![scry](https://img.shields.io/badge/Weight%20Scanner-rogueweights%2Fscry-8b5cf6.svg)](https://github.com/rogueweights/scry)
[![Paper 1](https://img.shields.io/badge/Paper%201-10.5281%2Fzenodo.25643571-0ea5e9.svg)](https://doi.org/10.5281/zenodo.25643571)
[![Paper 2](https://img.shields.io/badge/Paper%202-10.5281%2Fzenodo.25676413-f97316.svg)](https://doi.org/10.5281/zenodo.25676413)

---

## What's New in `v0.6.0`

- **Our First Custom From-Scratch Looped Core OS (`Loom-Core-150M-v1` / `loom native`):** Built a `144.33M`-parameter **Contractive Looped Reasoning Core (`LoomVResLoopPlus`: `2L + 3L×k + 2L`)** from the exact laws we reverse-engineered out of frontier MoEs (`9.44` val PPL on `3B` tok, **`100 / 98.4 / 90.6%`** unseen `1–3`-hop, **`48.4%`** zero-shot `4`-hop, **`100%`** `3×` long verbatim copy flat from `k=2` (`10L`) through `k=16` (`52L`), **`41.2×`** emergent `V0` Split-RAM, `0/112` dead heads in `scry --loop`). Ships with **7 full-FP32 `12.6 MB` zero-FLOP Knowledge Cartridges** (`4` held-out AI-Researcher + `3` Wavefront v2 BF16 distilled: `tarot_wf2`, `welsh_wf2`, `finnish_wf2`, `Regulator = 0.99062`), inline **Weber–Fechner 3D SwiGLU cartridge routing** (**`24/24` (`100%`)** exact routing, **`0.00000` neutral English KL**, **`162.3 tok/s`**), and **`canonical_loop_height` per-token adaptive early halting** (`--adaptive-halt`, `3.49` mean loops):
  ```bash
  loom native inspect ./Loom-Core-150M-v1 --verify
  loom native generate --model ./Loom-Core-150M-v1 --mount-all --adaptive-halt \
    --prompt "The Welsh word for river is"
  loom native console --model ./Loom-Core-150M-v1 --mount-all --adaptive-halt
  ```
- **Wavefront `v2` Full-BF16 Extraction & Symmetric `shrinkage_renorm(0.15)`:** Combining full-BF16 `os.pread` + `k=1,330` BF16 Base-Glue + unsupervised `Simplex^2` token weighting + zero-overlap Base-Glue exclusion + symmetric `shrinkage_renorm` pushed Welsh extraction to **`17/20` (`85%`, matching the `100%` dynamic oracle ceiling)**, lifted Paper #2 `N=80` (Swahili+Finnish) to **`45/80` (`24:0`, `p=1.2e-7`, `+8.7 pp` over full-35B `prompt_rms`)**, hit **`18/18` (`100%`)** live BF16 auto-routing, and drove **`19:0` native / `8:0` zero-key Co-Processor wins** on `N=36` `Qwen3.5-397B` STEM cartridges (`0 GB` full download via HTTP Range streaming).
- **Cohomological, Regulator, Selmer/Laplace & `Neural-Sha` Rescue (`83` Pure-CPU Tests):** Added Hodge $H^1$ hole-filling (`--sparse-graph`), lossless BF16 **Isogeny Bridge** delta compression (`41–60%` disk cut), `loom compat --stack`, Selmer/Laplace dark-layer maps (`66%` I/O cut, `+15 pp` Welsh), and live `Neural-Sha` dark-layer NVMe `os.pread` rescue.

---

## Previous Release Highlights (`v0.5.0`)

- **Zero-Full-Download Hugging Face HTTP-Range Streaming (`loom remote-{inspect,extract-core,pack-cart}`):** Stream-extract standalone `LoomCore` backbones and sparse `.loomcart/` cartridges directly from 200 GB–512 GB+ Hugging Face safetensors repos at **`55–81.6 MB/s`** in **`< 256 MB` RAM** using pure-CPU stdlib TLS keep-alive + CDN redirect caching + macro-batched HTTP Range reads. Streamed **`DeepSeek-V4.1-Flash`** (`511.91 GB → 12.32 GB` OS in `151.2s`, `41.54×`) and 3 frontier **`Qwen3.5-397B`** `r3d_raw` technical cartridges (`22.1–22.8×` held-out `kept_mass`, `16/18` native NLL wins, live zero-key `4B+397B` `CYP2C9 → VKORC1` flip).
- **8 Extracted MoE Donors Across 7 Labs (`26B → 512B`) + 22× Faster `loom scan-atlas`:** Added standalone `DeepSeekV41LoomRuntime` (`strict=True` MXFP8 core + MXFP4 `gather_qmm`, proving 3rd-lab rotating 4-stream `mHC` Split-RAM) and `Qwen3MoeLoomRuntime` (`SU-01` `32.5 GB → 1.64 GB`, `19.8×`, `6,144E` scanned in `40.7s` via batched GPU subspace SVD with record blind modularity **`Q = 0.7704`**), auto-dispatched in `loom serve` via `LiveNativeCoreBackend`.
- **Algebraic & Geometric Upgrades (`52` Pure-CPU Tests):** Added **Plato's Key Groupoid** (`ProcrustesKey` exact `O(r)` inverse `Q^T` + hub composition + cocycle audits), **Free-Monoid Prefix-Homomorphism Static $W_U$**, **Quotient-Space Biorthogonal Routing & Aitchison KL-Surge Contrastive Gating**, **Zero-Data Cartridge Algebra** (`||[G_A, G_B]||_F` commutator interference + orthogonal-complement $W_{\text{down}}$ guard), and **Kempf-Ness SwiGLU Monomial Balancing** for Q4 packing.
- **8 New Charter-Pure Qwen4 `scry` Cartridges on Hugging Face + Paper #2 Zenodo Release:** Published [*The Hidden Operating System Inside Large Language Models*](https://doi.org/10.5281/zenodo.25676413) (`DOI: 10.5281/zenodo.25676413`) and expanded `loom pull` with `--bundle ai-research`, `--bundle stem-demos`, and 5 zero-prompt blind communities (`--bundle blind`).

---

## Previous Release Highlights (`v0.4.0`)

- **Looped Cross-Tokenizer Co-Processor (`--host dory2_4b`) & Compatibility Matrix ([COMPATIBILITY.md](COMPATIBILITY.md) / `loom compat`):** Supports 4-loop `NVIDIA Dory 2.0 4B` (`131K ↔ 248K` zero-data static $W_U$ `post_norm` write-back over `97,397` shared tokens, `2.43×` lift `7/36 → 17/36` vs `7/36` ctrl with `100%` 4-loop math/code IQ) and documents the exact Host × Core × Mode × Cartridge compatibility matrix (with `/carts` host tags in `loom chat`).
- **Round-Trip Co-Processor (`loom serve --coprocessor --host qwen35_4b`) + `N=120` Statistical & Public-Benchmark Validation:** Keeps an **intact Instruct model (`Qwen3.5-4B Q4`, `2.37 GB`)** in charge of general math, coding, and chat while **`LoomCore` (`2.84 GB`) + auto-paged 35B cartridges** inject **per-token Contrastive Specialist Logit Deltas** ($\log p_{\text{host}} + \alpha \cdot (\log p_{\text{cart}} - \log p_{\text{base}})$) in **`7.7–8.9 GB` RAM** at **`35–48 tok/s`**. On a zero-leakage **`N=120`** natural-chat panel, Charter-pure `manifold_scry_3d` significantly beats both Host Alone (`53.3%` vs `44.2%`, `p = 0.0127`) and disjoint controls (`p = 0.0118`; weak-host Swahili+Finnish `38.8%` vs `21.3%`, `p = 0.0013`) while preserving forced-mount public **`WikiText-2` PPL (`18.41 → 19.67` vs `31.16` direct)**, **`ARC-Challenge` (`89/100`, `0` discordant)**, and **`GSM8K` CoT (`13/50` vs `12/50`)**.
- **OpenAI-Compatible `loom serve` & `loom chat` + Automatic Router-Guided Paging + Unified `--host` CLI:** Zero-dependency HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/v1/loom/{status,cartridges,mount,autopage}`) with live squared-IDF router telemetry paging (`~112–380 ms` hot-swap), repetition-loop guard, and unified `--host` across all subcommands (`serve`, `pull`, `console`, `generate`, `list`, `compat`).
- **Standalone `5.52 GB` `LoomCore-Qwen3.5-397B` Runtime + Zero-Copy L1+L2 `os.pread` Dynamic Paging:** Multi-donor `detect_core_arch`, `28,672E` sparse `scry` cross-layer circuit lookahead, pure-CPU zero-shard-load `loom pack-cart --fast-pread`, and `loom compress-key` (`14.7 MB` SVD-600 Plato's Keys).
- **100% Schema-1.0 Charter-Clean Hugging Face Hub Bundles:** `loom pull --bundle starter` now defaults to `scry`-discovered cartridges (`static_scry_3d_dc` + `manifold_scry_3d`), and every published `.loomcart/` and `.loomkey/` on Hugging Face passes strict `loom verify` with SHA-256 verification.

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

### 3.5 Cross-Donor Scaling Summary (`26B → 512B`, 8 Donors Across 7 Labs)

| MoE Donor | Total Size → OS Size | Architecture & Interface Law | Runtime Status |
|---|---:|---|---|
| **Alibaba `Qwen4-35B-A3B`** | `46 GB → 2.84 GB` (`6.2%`) | DeltaNet + QSA + 4-Bus HC (`split_bus` + `zero_masked`) | **Supported in standalone runtime + `scry_moe` atlas** |
| **Google `Gemma-4-26B-A4B`** | `28 GB → 2.55 GB` | Post-Norm GeGLU Transformer (`kept_mass` law) | **`scry_moe` atlas supported** (`Q=0.629`) |
| **NVIDIA `Nemotron-3-30B-A3B`** | `30 GB → 2.35 GB` | 52L Mamba-2 SSM (`1-Stream Embed+Delta` law) | Verified research proof (`95.8%` Linux / `58.3%` Arabic, `0%` ctrl) |
| **OpenAI `gpt-oss-120b`** | `63 GB → 2.39 GB` (`26.5×`) | No-shared-expert MoE (`renorm_if_hit` law) | Verified research proof (`91.7%` Arabic / `95.8%` stack, `0%` ctrl) |
| **Alibaba `Qwen3.5-397B-A17B`** | `224 GB → 5.52 GB` (`2.5%`) | 60L Hybrid MoE (`14.7 MB` SVD-600 key, `40–58 tok/s`, zero-copy `os.pread` + remote HF Range) | **Supported in standalone runtime + `28,672E` sparse `scry`** (`22.8×` `r3d_raw` `kept_mass`; live `4B+397B` `VKORC1` flip) |
| **Zhipu `GLM-5.3-Flash`** | `204 GB → 14.36 GB` | 4-stream mHC (`s0` semantic vs `s1–s3` verbatim) | Verified research proof (`66.7%` Arabic vs `-41.7 pp` `s3` ablation) |
| **DeepSeek `DeepSeek-V4.1-Flash`** | `512 GB → 12.32 GB` (`41.5×`) | 4-stream Sinkhorn `mHC` (rotating Split-RAM `s2→s3`) + MXFP8/MXFP4 | **Supported in standalone runtime (`DeepSeekV41LoomRuntime`)**; remote-streamed in `151s` at `81.6 MB/s` |
| **Simplified-Reasoning `SU-01`** | `32.5 GB → 1.64 GB` (`19.8×`) | 48L Qwen3-MoE (`6,144` SwiGLU experts, `renorm_if_hit`/`zero_masked`) | **Supported in standalone runtime (`Qwen3MoeLoomRuntime`) + `scry_moe` atlas** (record **`Q = 0.7704`** in `40.7s`) |

### 3.6 Round-Trip Co-Processor Dissociation (Greater Than the Sum of Its Parts)

One-way handoff into a heavily pruned MoE skeleton hits the **MoE Load-Balancing Wall** on general math and coding (even `2,944` dynamically paged 397B experts at `66.9%` `kept_mass` still zero `33%` of smeared ALU mass). Pairing an **intact dense Instruct host (`Qwen3.5-4B Q4`, `2.37 GB`)** with **`LoomCore-v1.1-qwen4-lite` (`2.84 GB`) + 30 auto-paged 35B cartridges** via Contrastive Specialist Logit-Delta write-back ($\log p_{\text{host}} + \alpha \cdot (\log p_{\text{cart}} - \log p_{\text{base}})$) solves both at once in **`7.7–8.9 GB` RAM** (`35–48 tok/s`):

| System (`~8.9 GB` peak RAM) | General IQ (`17*23`, `47*83`, AST-tested `merge_intervals`) | 18-Item Zero-Shot Specialist (Swahili / Finnish / Tarot) | Finnish `'turtle'` | Tarot XIII / XII | Collateral Neutral Prose PPL |
|---|---|---:|---|---|---:|
| **Host Alone (`Qwen3.5-4B Q4`)** | **`3/3` (100%)** | `7/18` (`38.9%`) | `'kauri'` | `'The World'` / `'The Fool'` | `41.85` |
| **One-Way Pruned `LoomCore + Cart`** | Broken ALU / loops | `10/18` (`55.6%`) | `'kilpikko...'` | loops / echo | — |
| **Round-Trip Co-Processor + Random Ctrl** | **`3/3` (100%)** | `8/18` (`44.4%`) | `'kauri'` | `'The World'` / `'The Fool'` | — |
| **Round-Trip Co-Processor (30-Cart Auto-Paged)** | **`3/3` (100%, `4/4` unit tests PASS)** | **`13/18` (`72.2%`, `+33.3 pp` vs Host)** | **`'kilpikonna'`** *(super-additive)* | **`'Death'` / `'The Hanged Man'`** | **`45.10`** *(contrastive vs `119.55` direct)* |

Neither `Qwen3.5-4B` alone (`'kauri'`, `'The Fool'`) nor One-Way Pruned `LoomCore` alone could produce Finnish **`'kilpikonna'`** or Tarot XII **`'The Hanged Man'`** — combined via contrastive write-back, they produce both cleanly while preserving `100%` of the host's math and Python IQ.

---

## 4. Quickstart & Unified `loom` CLI

```bash
# Install pure-CPU tools & tests (works on Linux / macOS)
pip install -e .
python -m unittest discover -s tests -v

# Install with Apple Silicon MLX runtime
pip install -e ".[mlx]"

# 0. Quickest start: pull prebuilt LoomCore + .loomkey + scry cartridges from Hugging Face (SHA-256 verified)
loom pull --host qwen35_4b --bundle scry        # Co-Processor bundle (static Base-Glue + 6 manifold_scry_3d carts)
loom pull --host qwen35_4b --bundle ai-research # AI-research stack (mech interp + ML math + GPU kernels + Base-Glue)
loom pull --host olmo2_1b --bundle starter      # compact starter (zero-prompt Base-Glue + Swahili scry cartridge)
loom console --host olmo2_1b                    # interactive cartridge deck (use --bundle chimera for 8-cart [R] toggle)

# 1. Or stream-extract standalone LoomCore OS locally (< 3 GB RAM) OR remotely from Hugging Face (zero full download!)
loom extract-core --donor-dir /path/to/qwen4-mlx --out-dir ~/.cache/loom/LoomCore-qwen4
loom remote-inspect mlx-community/Qwen3.5-397B-A17B-4bit
loom remote-extract-core mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp --out-dir ~/.cache/loom/LoomCore-DeepSeek-V4.1-Flash
loom remote-pack-cart mlx-community/Qwen3.5-397B-A17B-4bit --manifest my_397b.json --out-dir my_397b.loomcart

# 2. Scan reusable zero-prompt scry 3D MoE Atlas (Qwen4 SwiGLU or Gemma-4 GeGLU)
loom scan-atlas --donor-dir /path/to/qwen4-mlx --out-dir /path/to/atlas

# 3. Discover zero-prompt Base-Glue, blind communities, or unstructured-text manifold cartridges
loom discover base-glue --atlas /path/to/atlas/scry_moe_atlas_L04_L39.npz --out-manifest base_glue.json
loom discover blind --atlas /path/to/atlas/scry_moe_atlas_L04_L39.npz --out-dir /path/to/blind
loom discover manifold --atlas /path/to/atlas/scry_moe_atlas_L04_L39.npz \
  --core ~/.cache/loom/LoomCore-qwen4 --text-dir /path/to/raw_txt \
  --domain-id my_domain --out-manifest my_domain.json

# 4. Pack direct Q4 safetensors .loomcart/ (pure-CPU --fast-pread or MLX) & SVD-compress keys
loom pack-cart --donor-dir /path/to/qwen4-mlx --manifest my_domain.json --out-dir my_domain.loomcart --fast-pread
loom compress-key --in-key olmo2_1b__to__qwen35_397b.loomkey --out-key svd600.loomkey --rank 600
loom delta-pack --base-glue base_glue.loomcart --cartridges *.loomcart --out-dir ./delta_lib

# 5. Verify strict discovery_mechanism + SHA-256, stream generate, or launch interactive deck
loom verify my_domain.loomcart
loom inspect my_domain.loomcart
loom generate --models-dir ~/.cache/loom --mount base_glue.loomcart my_domain.loomcart \
  --prompt "In Finnish, what is the exact word for 'hospital'?\nAnswer:" --stats
loom console --models-dir ~/.cache/loom

# 6. Start OpenAI-compatible HTTP/SSE server + interactive chat client
#    (a) Round-Trip Co-Processor (recommended: intact Qwen3.5-4B or looped Dory 2.0 4B + auto-paged cartridges)
loom serve --coprocessor --host qwen35_4b --models-dir ~/.cache/loom --port 8790
loom serve --coprocessor --host dory2_4b --models-dir ~/.cache/loom --port 8790
#    (b) Standalone 5.52 GB LoomCore-Qwen3.5-397B with zero-copy L1+L2 os.pread NVMe dynamic paging
loom serve --core ~/.cache/loom/LoomCore-Qwen3.5-397B --base-glue /path/to/l1_glue.loomcart \
  --scry-graph /path/to/scry_397b_dc_sparse_graph.npz --donor-dir /path/to/qwen35_397b_4bit --budget-k 768
#    (c) Zero-GPU mock server (real CartridgePager dry-run) + interactive chat client
loom serve --mock --port 8790
loom chat --url http://127.0.0.1:8790
loom compat
```

Set `LOOM_HOME` (default `~/.cache/loom`) or pass `--models-dir` to point `loom` at any local asset root.

---

## 5. Honest Limitations & Roadmap

- **MoE Load-Balancing Wall on standalone pruned frontier MoEs:** Pretrained load-balanced MoEs (`E=256–512`, `top_k=8–10`) smear general arithmetic and everyday reasoning uniformly across all routed experts. Even mounting `12.1%` of `Qwen3.5-397B` (`3,464` experts, `26.3 GB` Q4 → `48.8%` `kept_mass`, `174.6` PPL, first executable Python PASS) or dynamically paging `2,944` experts (`66.9%` `kept_mass`) still zeroes `33–55%` of FFN mass per token, breaking exact arithmetic (`17*23=34`). Practical general-purpose usage today should pair cartridges with an intact dense host (`--coprocessor`), while long-term standalone small-core reasoning requires non-load-balanced native looped cores.
- **Cross-tokenizer Subword-Segmentation Boundary & auto-routing margins:** On `N=60` non-English vocabulary items, zero-data static $W_U$ write-back cleanly exposes the **Subword-Segmentation Boundary Law**: cross-tokenizer `Dory 2.0 4B` (`131K ↔ 248K`) excels on shared-subword English/STEM/code domains (`7/36 → 17/36` vs `7/36` ctrl) and isolated foreign terms, while fluent multi-sentence foreign prose requires a shared-vocab host (`--host qwen35_4b`) or One-Way mode (`--host olmo2_1b`). Across 30 cartridges, focused user-span routing hits `100%` on Tarot, Math, and Python and `83%` on Finnish, while all-English Swahili queries can occasionally nudge `arabic_vocab` by `<0.001` margin due to Arabic loanword overlap.
- **Latin-BPE subword limit on pure 0-text static seeds:** Zero-prompt `static_scry_3d_dc` excels on Base-Glue (`180.3` PPL), blind communities (`Q=0.652`), code (`83.3%` Python, `50.0%` SQL), and non-Latin scripts (`54.2%` Arabic), while Latin-script agglutinative languages (`swahili`/`finnish`) benefit from lightweight unstructured raw text (`manifold_scry_3d`, 0 templates, 0 donor forwards).
- **Platform:** Pure-CPU cartography, schema verification, Plato's Key fitting, `os.pread` packing, and lossless delta packing run on any OS; live inference targets Apple Silicon via MLX.

---

## Ecosystem & Attribution

- **Paper #1:** [Reading Circuits from Static Weights](https://github.com/rogueweights/reading-circuits-from-static-weights) ([DOI: 10.5281/zenodo.25643571](https://doi.org/10.5281/zenodo.25643571))
- **Paper #2:** [The Hidden Operating System Inside Large Language Models](https://doi.org/10.5281/zenodo.25676413) ([Zenodo Record 25676413](https://zenodo.org/record/25676413))
- **Zero-Data Scanner:** [github.com/rogueweights/scry](https://github.com/rogueweights/scry)
- **Weights & Showcase:** [huggingface.co/RogueWeights](https://huggingface.co/RogueWeights) · [rogueweights.com](https://rogueweights.com)
- **License:** Apache-2.0 ([LICENSE](LICENSE)) · Upstream model attributions in [NOTICE](NOTICE) · Format spec in [SPEC.md](SPEC.md)
