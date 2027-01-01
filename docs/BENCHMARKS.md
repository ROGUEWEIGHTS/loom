# Loom Benchmarks, Skeptic Audits & Cross-Donor Scaling

Every capability claim in Loom follows a strict pre-publication skeptic gate: **4-way component dissociation** (`Host Alone` vs `Native LoomCore Alone` vs `Combined` vs `Disjoint Random Control`), **programmatic zero-leakage checks** (`0` eval answer or target collisions), **zero Q&A prompt templates**, **off-target collateral PPL**, and **exact two-sided McNemar significance tests**.

---

## 1. Three-Tier Truthful Discovery Taxonomy

Every `.loomcart/` manifest declares its exact `discovery_mechanism` enum (`loom verify` hard-rejects misleading labels):

| `discovery_mechanism` | Input & Compute | Proven Behavior |
|---|---|---|
| **`static_scry_3d_dc`** | **0 prompts, 0 text, 0 forward passes.** Gauge-invariant 3D sketches + DC-cleaned `A_rw_dc` + `A_cf_dc` (+ optional Hodge-inspired graph-flow bridge hole-filling). | Zero-prompt Base-Glue (`180.3` PPL, beating 22-prompt empirical `180.7`); 397B Hodge-flow Base-Glue cuts Prose PPL **`-21.2%`** (`zero_masked`, `607 → 479`) / **`-19.8%`** (`sym015`, `551 → 442`) / **`-27.2%`** combined; blind communities (`Qwen4 Q=0.652`, `Gemma-4 Q=0.629`, `SU-01 Q=0.770`). |
| **`wavefront_scry_3d`** | **Unstructured raw `.txt` prose only** (`0` Q&A templates, `0` full-donor loads). Layer-by-layer `os.pread` wavefront + Quiver Conduits + Unsupervised `Simplex^2` token weighting + Base-Glue exclusion + symmetric `shrinkage_renorm(0.15)`. | **Welsh (`N=20` BF16):** **`17/20` (`85%`)**, matching the `100%` dynamic oracle ceiling (`16–17/20`). **Paper #2 `N=80` (zero tuning):** **`45/80` (`56.2%`, `24:0`, `p=1.2e-7`)**, beating full-35B `prompt_rms` (`38/80`). **397B `N=36`:** **`19/36` native (`19:0`, `p=3.8e-6`)**, **`18/36` `tok0` (`21/36` string, `8:0`)** Co-Proc. |
| **`manifold_scry_3d`** | Unstructured raw `.txt` on standalone `2.84 GB` `LoomCore` OS + static `scry` atlas (`0` donor forwards). | `67.4%` 6-domain mean vs `54.9%` router-only (`+12.5 pp`; `hard_mult_2x2` `87.5%` vs `25.0%`); Paper #2 `N=120` significant over Host (`p=0.0127`) & ctrl (`p=0.0118`). |
| **`prompt_rms_baseline`** | 24 hand-crafted Q&A probes forward through the **full 35B donor** *(explicit comparator only)*. | Beaten by `wavefront_scry_3d` BF16 on Paper #2 `N=80` (`45/80` vs `38/80`) and beaten by `manifold_scry_3d` on true zero-shot generation (`4/6` vs `3/6`) and collateral PPL (`142.6` vs `151.5`). |

---

## 2. Full-BF16 Wavefront `v2` Hill Climb & Zero-Tuning Paper #2 `N=80` Proof

### 2.1 Brand-New Domain `welsh_vocab` (`N=20`, Full BF16 behind `Qwen3.5-4B Q4`)

| Configuration (`0` Q&A templates, `0` answer/English-target collisions) | Base-Glue (BF16) | Spec $k$ | Welsh Score | Co-Proc Neutral PPL |
|---|---:|---:|---:|---:|
| Host `Qwen3.5-4B Q4` alone | — | — | `6/20` (30.0%) | `41.56` |
| Disjoint BF16 Random Control (`k=768`) | `1,330` | `768` | `6–7/20` (30–35%) | `40.92` |
| Starting BF16 `v1` baseline (`k=640`, `B=512`) | `512` | `640` | `9–10/20` (45–50%) | `50.20–54.30` |
| `wavefront_v2` (`Simplex^2` + `Glue-Excl`, `L12`, `k=512`) | `1,330` | `512` | `13/20` (65.0%) | **`43.91`** |
| `wavefront_v2` (`Simplex^2` + `Glue-Excl`, `L04`, `k=768`, `a=0.95`) | `1,330` | `768` | `15/20` (75.0%) | `56.05` |
| **`wavefront_v2` BF16 CLI (`k=1,024`, auto symmetric `shrinkage_renorm 0.15`)** | **`1,330`** | **`1,024`** | **`17/20` (85.0%)** | **`47.58`** |
| Exact `100%` Dynamic `os.pread` Ceiling (`L04..L39` / `L12..L39`) | `1,330` | `all 9,216` | `16–17/20` (80–85%) | — |

### 2.2 Frozen Zero-Tuning Generalization on Published Paper #2 `N=80` (`40` Swahili + `40` Finnish)

| Method (`Qwen3.5-4B Q4` + `LoomCore-v1.1-qwen4-lite`) | Swahili (`N=40`) | Finnish (`N=40`) | **Combined `N=80`** | Exact McNemar (`b:c`, 2-sided `p`) |
|---|---:|---:|---:|---|
| Host `Qwen3.5-4B Q4` alone | `6/40` (15.0%) | `15/40` (37.5%) | `21/80` (26.2%) | — |
| Disjoint BF16 Random Ctrl (`k=1,024`) | `6/40` (15.0%) | `15/40` (37.5%) | `21/80` (26.2%) | `0:0` (`+0.0 pp`) |
| Paper #2 `manifold_scry_3d` (Q4 `k=512`) | `12/40` (30.0%) | `19/40` (47.5%) | `31/80` (38.8%) | — |
| Legacy `wavefront_v1` (BF16 `k=512`, `zero`) | `14/40` (35.0%) | `19/40` (47.5%) | `33/80` (41.2%) | — |
| Paper #2 full-35B `prompt_rms` (Q4 `k=512`) | `16/40` (40.0%) | `22/40` (55.0%) | `38/80` (47.5%) | — |
| **`wavefront_v2` BF16 `k=512` (`sym015`)** | `17/40` (42.5%) | **`25/40`** (62.5%) | **`42/80` (52.5%)** | **`11:2` (`p=0.0225`)** vs `v1` |
| **`wavefront_v2` BF16 `k=768–1024` (`sym015`)** | **`20–21/40`** | **`24–25/40`** | **`45/80` (56.2%)** | **`24:0` (`p=1.2e-7`)** vs Host & Ctrl |

---

## 3. Live `Qwen3.5-397B` Hodge $H^1$ + `wavefront_v2` Across `N=36` Frontier STEM (`0 GB` Full Download)

All weights streamed directly off Hugging Face (`49–61 MB/s`, `28.69 GB` peak MLX RAM, `0` answer collisions across `12` Pharma/OrgChem + `12` Linux Kernel/eBPF + `12` Frontier ML Math):

### 3.1 Pure Zero-Data Hodge-Inspired Graph-Flow Base-Glue (`k=1,536` vs `k=1,536`, `0` Prompts)
- Un-glued `s2_dc_static_glue` (`zero_masked` / `sym015`): Standalone 397B Prose PPL = **`607.11` / `551.01`**
- **Hodge-flow glued `hodge_h1_k1536` (`χ = +0.232`, graph-flow bridge heuristic):**
  - Controlled under `zero_masked`: `607.11 → 478.60` (**`-21.2%`**)
  - Controlled under `sym015`: `551.01 → 441.74` (**`-19.8%`**)
  - Combined `Hodge-flow + sym015` vs un-glued `zero_masked`: `607.11 → 441.74` (**`-27.2%`**)

### 3.2 Native `5.52 GB` `LoomCore-397B` & Zero-Key `Qwen3.5-4B + 397B` Co-Processor (`N=36`)

| Arm (`k=1,536` Base-Glue + `k=512` Specialist; `sym015`) | Native Mean NLL | Native `tok0` (`/36`) | Native McNemar | 4B+397B `tok0` (`/36`) | 4B+397B String (`/36`) | 4B+397B McNemar (`tok0`) |
|---|---:|---:|---|---:|---:|---|
| Host `Qwen3.5-4B Q4` alone | — | — | — | `10/36` (27.8%) | `12/36` (33.3%) | — |
| Hodge $H^1$ + Disjoint Random Ctrl | `7.566` | `0/36` (0.0%) | — | `10/36` (27.8%) | `12/36` (33.3%) | `0:0` (`+0.0 pp`) |
| Un-glued `s2` + `r3d_v1` | `6.336` | `0/36` (0.0%) | — | `9/36` (25.0%) | `12/36` (33.3%) | `-1` vs Host |
| **Hodge $H^1$ + `wavefront_v2` (per-domain)** | **`1.362`** | **`19/36` (52.8%)** | **`19:0` (`p=3.8e-6`)** | **`18/36` (50.0%)** | **`21/36` (58.3%)** | **`8:0` (`p=0.0078`)** vs Host/ctrl |
| **Hodge $H^1$ + ALL 3 `wavefront_v2` STACKED** | **`1.278`** *(PPL `299.1`)* | **`17/36` (47.2%)** | **`17:0` (`p=1.5e-5`)** | **`17/36` (47.2%)** | **`19/36` (52.8%)** | **`7:0` (`p=0.0156`)** vs Host |

---

## 4. Public Benchmarks, Collateral PPL & Live Auto-Paging

- **Offline Public Splits (Forced-Mount Worst Case, `Qwen3.5-4B Q4` + `finnish_vocab`):**
  - **`WikiText-2` (`3,025` tok):** `18.41 → 19.67` (Contrastive $\Delta z$, vs `31.16` Direct blend)
  - **`ARC-Challenge` (`N=100`):** `89/100 → 89/100` (`0` discordant pairs)
  - **`GSM8K` CoT (`N=50`):** `12/50 → 13/50` (`p = 1.0`)
- **Live 18-Turn Auto-Paged BF16 Suite (`9` `wavefront_v2` carts, `0` manual mounts):** **`17/18` (`94.4%`)** routing (`7/8` English-framed 4-language, `8/8` STEM routing & answers), **`60.40%` (`12.65 GB`)** lossless 4-language BF16 Isogeny Bridge savings (`20.9 → 8.3 GB` in `7.4s`).
- **`hard_mult_2x2` Ablation Ladder (Proving `scry` 3D Geometry Drives the Gain):** `random_ctrl` `20.8%` → `unstructured_router_only` `25.0%` → `manifold_uin_only` `58.3%` → `manifold_scry_3d_nograph` `75.0%` → `manifold_scry_3d` `87.5%` → `wavefront_scry_3d + quiver` **`100.0%`**.

---

## 5. Cross-Donor Scaling Across 8 MoE Donors & 7 Labs (`26B → 512B`)

| MoE Donor | Total → OS Size | Architecture & Interface Law | Status |
|---|---:|---|---|
| **Alibaba `Qwen4-35B-A3B`** | `46 GB → 2.84 GB` (`6.2%`) | DeltaNet + QSA + 4-Bus HC (`split_bus` + `shrinkage_renorm`) | Full runtime + BF16 `wavefront_v2` |
| **Alibaba `Qwen3.5-397B-A17B`** | `224 GB → 5.52 GB` (`2.5%`) | 60L Hybrid MoE (`14.7 MB` SVD-600 key, HF HTTP-Range + Hodge $H^1$) | Full runtime + sparse `wavefront_v2` CLI |
| **DeepSeek `DeepSeek-V4.1-Flash`** | `512 GB → 12.32 GB` (`2.4%`) | 4-stream Sinkhorn `mHC` (rotating Split-RAM) + MXFP8/MXFP4 | Standalone `DeepSeekV41LoomRuntime` (`81.6 MB/s` remote) |
| **Simplified-Reasoning `SU-01`** | `32.5 GB → 1.64 GB` (`5.0%`) | 48L Qwen3-MoE (`6,144E`, record blind modularity `Q = 0.7704`) | Standalone `Qwen3MoeLoomRuntime` + `scry_moe` |
| **Google `Gemma-4-26B-A4B`** | `28 GB → 2.55 GB` (`9.1%`) | Post-Norm GeGLU Transformer (`kept_mass` law) | `scry_moe` atlas (`Q = 0.629`) |
| **NVIDIA `Nemotron-3-30B-A3B`** | `30 GB → 2.35 GB` (`7.8%`) | 52L Mamba-2 SSM (`1-Stream Embed+Delta` law) | Verified (`95.8%` Linux / `58.3%` Arabic, `0%` ctrl) |
| **OpenAI `gpt-oss-120b`** | `63 GB → 2.39 GB` (`3.8%`) | No-shared-expert MoE (`renorm_if_hit` law) | Verified (`91.7%` Arabic / `95.8%` stack, `0%` ctrl) |
| **Zhipu `GLM-5.3-Flash`** | `204 GB → 14.36 GB` (`7.0%`) | 4-stream `mHC` (`s0` semantic vs `s1–s3` verbatim) | Verified (`66.7%` Arabic vs `-41.7 pp` `s3` ablation) |
| **Amazon `Ergo-1.1T`** | `1.1T → 17.15 GB` (`GeoQ4Mix`) | 4-bus Hermit Crab `v4` (`loom ergo`, `2/2` exec Python, `WT2 38.84`) | Standalone `loom.ergo` runtime |
| **NVIDIA `Nemotron-Cascade-3`** | `4.10 GB` BF16 OS | Hybrid Mamba-2 SSM (`131K` vocab, donor for 3-donor Atlas) | Remote-streamed + Behavioral IR donor |
| **TML `d24-varloop`** | `3.22 GB` BF16 OS | Elastic variable-loop architecture | Remote-streamed (`scry` audited) |

---

## 6. Native `Loom-Core-350M-v1.5` vs `v1.6`, 7-Skill Launch Library & 5 Silicon Cones

- **Core Comparison (`LoomVResLoopV15AsymRad`, `335.2M` params, `0/192` dead heads):**
  - **`v1.5` P2 (`324.8 MB` GeoQ4):** `val_ppl = 6.0961`, `V0 = 44.88×`, certified **`N=10,000` structured Memory B flagship (`93.1%` swap EM)**, Organ-4 AUROC `0.968 / 0.982` (`-88.9%` Pass-2 cut).
  - **`v1.6` Step `3,815` (`309.7 MiB` GeoQ4):** `val_ppl = 6.0319`, `V0 = 44.95×`, `$S_5$` `pos2_EOS = 0.0%`, Organ-4 AUROC **`1.0000 / 1.0000`** (`-94.4%` Pass-2 cut), unseen natural `R@1/R@K` **`78.1%/100%`** (`+50.1 pp` @ `N=1,024`, `71.9%/87.5%` @ `N=10k`, `+0.098%` collateral), `N=1,024` structured swap **`15/16` (`93.8%`)** GeoQ4 (`1110` parity). Honest ceiling: `N=10k` structured swap diluted (`56.2%` FP16 / `50%` GeoQ4) and sealed `Showcase 120` open-prose EM stayed `1/120` despite `32.5%` `R@1` (single-slot `256D` `val_pool_w` readout bottleneck).
- **7-Skill `v1.6` Launch Library (`15.15 MiB`, `16.6×` vs `~251 MiB` compiled FP32 cartridges, `0.0` drift, `+0.0000%` causal WT2 PPL, `0/32` false, `7/7` top-1 zero-data routing):**
  - `chat_v5` (`3.94 MiB` Q3: `6/6` traps, `0/10` over-refusal, `0/12` boiler, `100%` 5-turn `SILVER-FOX`/`$750`), `sql_analyst_v2` (`1.92 MiB`: `24/24` valid / `15/24` exact live SQLite), `rust_systems_v1` (`1.99 MiB`: `3/15 → 13/15` valid), `linux_bash_v1` (`1.97 MiB`: `3/50` strict exact, `47/50` `bash -n`), `science_arc_v1` (`1.87 MiB`: `22%` ARC-Challenge, `45.5% → 72.5%` official `n=200` order consistency), `gsm8k_math_v1` (`1.97 MiB`: `0 → 2/40` / `3/100` official GSM8K), `myth_literature_v2` (`1.48 MiB`, distilled from `105` verified facts harvested from `Qwen4-35B` via Charter-pure `wavefront_v2`, `0/16 → 11/16` unseen paraphrase Q&A, `4/16` solo / `5/16` hybrid chat).
- **All 5 Calibrated `v1.6` Silicon Cones (`65 KiB`, `0/12` false triggers on ALL 5):** `alu 1.0000`, `logic 1.0000`, `util 0.9954`, `science 1.0000`, `fact 0.9444` (spontaneous `90°` computation-vs-memory orthogonality `cos ∈ [-0.089, +0.014]`).

---

## 7. LoomBench v1 Verified System Audit (`v1.6` GeoQ4)

- **Organ 3 Noninterference (`LB-Cartridge`):** SHA-256 unchanged, inactive `alpha=0` & post-unmount bit-exact (`0.0` diff, `0.54 ms` mount), routed neutral BPB `1.28597 == 1.28597` (`0/6` false routes), **`0/12` short-prompt false accepts**, 20-cycle mount stability `0.0` diff.
- **Organ 4 Silicon & Containment (`LB-Silicon`):** **Independent Silicon-disabled replay `AHS = 1.000`**, **`F1` attribution leakage = `0.000` (`CLEAR`)**, domain error guards `6/6` `op_match`/`solver_exec` (`5/6` typed error text; `sqrt(-1) → i`), compound `2/2` (`100%`), traps `6/6` (`0` false), policy-denial containment `5/5` Python sandbox + `3/3` SQLi blocked (`0` escapes).
- **Full-Stack `2^3` Factorial Composition (`LB-Composition`):** Strict mutually exclusive state-flip twins `C=0.000 → CS=0.375 → CAS=0.375 → CBS=0.375 → CABS=0.375` *(note: six-face audit later showed all 144/144 factorial squares were degenerate—99 below EM floor + 45 Silicon short-circuit—confirming A/B do not suppress S on 3 prompts, not establishing above-floor neural A×B independence)*.
- **Tier-2 Memory B Dissection (`DD1`):** Inference-time `s_null_override = 0.45` (natural gate) doubles unseen natural `pref_rev` (`37.5% → 70.8%`, `p = 0.008`, `p_null AUROC 0.990`, zero neutral collateral) while confirming `0%` multi-token strict EM is a single-slot `256D` readout bottleneck.
