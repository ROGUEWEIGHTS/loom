# Loom Reproducible Benchmarks & Ablations (`v1.1`)

All standalone measurements below were recorded on Apple Silicon unified memory with **zero 35B donor model loaded** during inference.

## 1. Compression & Mount Latency (`v1.0` Q6 vs `v1.1` Lite/Q4 vs Delta Packs)

| Asset | `v1.0` Baseline | `v1.1` Standalone Q4 | `v1.1` Lossless Delta (`min_freq=3`) | Notes |
|---|---:|---:|---:|---|
| `LoomCore` + `L00` Forge | `3.65 GB` (`8b` OS + `Q6` L00) | **`2.84 GB`** (`Q6` OS + `Q8` HC + `Q4` L00) | `2.84 GB` | Loads in `2.68s`; full-Q4 variant is `2.06 GB` |
| Single `.loomcart` (`k=512`) | `1,308 MB` (`Q6` `.npz`) | **`906 MB`** (`Q4` `.safetensors`) | **`~253 MB`** avg *(+ shared `base_glue`)* | Cold SSD mount `~2,500 ms → 142–156 ms` (`17×` faster) |
| 5-Way Union Stack (`k=1680`) | `4,300 MB` | **`2,973 MB`** | `2,973 MB` (bit-exact union) | `~400 ms` cold mount |
| 8-Way Chimera Stack (`k=2013`) | `~5,300 MB` | **`3,562 MB`** | `3,562 MB` (bit-exact union) | `~476 ms` cold mount |
| `.loomkey` (`OLMo-2` / `Gemma-3`) | `192 MB` / `108 MB` (FP32) | **`96 MB` / `54 MB`** (Scaled FP16) | `96 MB` / `54 MB` | `max_abs/16384` scale prevents Gemma-3 `1e-5` underflow |

## 2. 4-Way Causality Control (1B Host vs Native PLE-Less Qwen4)

Removing `Qwen4-35B`'s `17.9 GB` `L01 PLE` phrase table collapses native `Qwen4` even with all 256 dense experts intact. Driving `LoomCore L04` (`0` PLE) with a foreign 1B host recovers and beats both halves:

| Domain | `OLMo-2-1B` Alone | Native `Qwen4-35B` *(Zero PLE, 256E)* | Disjoint Rand Ctrl | **`OLMo-2-1B` + `LoomCore` + `.loomcart`** |
|---|---:|---:|---:|---:|
| `swahili_vocab` | `4.2%` | **`0.0%`** | `0.0%` | **`87.5%`** |
| `hard_mult_2x2` | `58.3%` | `37.5%` | `25.0%` | **`100.0%`** |
| `finnish_vocab` | `12.5%` | `66.7%` | `0.0%` | **`91.7%`** |
| `python_unix_cli` | `83.3%` | `66.7%` | `4.2%` | **`95.8%`** |
| `sql_patterns` | `50.0%` | `62.5%` | `12.5%` | **`87.5%`** |

## 3. Cross-Family Portability & `0%` Disjoint Random Controls (10 Core + WOW Cartridges)

Five cartridges harvested **once** on Google `Gemma-3-1B` (SentencePiece 262K) and plugged zero-shot into AllenAI `OLMo-2-1B` (BPE 100K), plus 5 high-contrast WOW cartridges (`LoomCore v1.1 Lite` + Q4 cartridges + Scaled FP16 keys):

| Suite | Stacked Mean `tok0` | Per-Domain Stacked `tok0` | Single-Cart Disjoint Rand Ctrl |
|---|---:|---|---|
| `OLMo-2-1B` 5-Core (`k=1680`) | **`89.2%`** | Swah `79.2%`, Finn `83.3%`, Mult `100%`, Py `95.8%`, SQL `87.5%` | Swah `0.0%`, Finn `0.0%`, Py `4.2%`, SQL `12.5%`, Mult `25.0%` |
| `Gemma-3-1B` 5-Core (`k=1680`) | **`90.0%`** | Swah `83.3%`, Finn `87.5%`, Mult `100%`, Py `100%`, SQL `79.2%` | Finn `0.0%`, Py `0.0%`, Swah `8.3%`, SQL `8.3%`, Mult `16.7%` |
| `OLMo-2-1B` 5-WOW (`k=1654`) | **`86.7%`** | Korean `91.7%`, Kanji `91.7%`, Rust `87.5%`, Music `83.3%`, Hex `79.2%` | Korean `0.0%`, Music `0.0%`, Rust `4.2%`, Hex `16.7%`, Kanji `37.5%` |

## 4. Extended 12-Domain Specialist & Occult Suite (`LoomCore Lite` + `OLMo-2-1B`)

| Domain (`L04_k512` Q4) | Category | Unplugged 1B | `+Loom` Single | `+Loom` Stacked | Disjoint Rand Ctrl |
|---|---|---:|---:|---:|---:|
| **`linux_kernel`** *(Syscalls / `errno`)* | Systems | `45.8%` | `95.8%` | **`100.0%`** | `4.2%` |
| **`tarot_arcana`** *(Major Arcana)* | Occult | `16.7%` | **`91.7%`** | **`91.7%`** | `4.2%` |
| **`rna_codons`** *(Genetic Code ROM)* | Biology | `16.7%` | `87.5%` | **`91.7%`** | **`0.0%`** |
| **`arabic_vocab`** *(RTL Arabic)* | Script | `37.5%` | **`87.5%`** | `83.3%` | **`0.0%`** |
| **`esoteric_traditions`** *(I Ching / Gnostic)* | Occult | `66.7%` | **`87.5%`** | `79.2%` | `4.2%` |
| **`aviation_metar`** *(METAR / Q-codes)* | Craft | `50.0%` | `62.5%` | **`75.0%`** | `8.3%` |
| **`elder_futhark_runes`** *(24 Norse Runes)* | Occult | `33.3%` | `54.2%` | **`58.3%`** | `8.3%` |
| **`hermetic_qabalah_alchemy`** *(Qabalah)* | Occult | `16.7%` | `25.0%` | **`45.8%`** | **`0.0%`** |
| `morse_code` *(Multi-letter decode — NULL)* | Symbolic | `8.3%` | `8.3%` | `12.5%` | `4.2%` |

## 5. 3-Architecture MoE Donor Universality (`OLMo-2-1B` Host)

| MoE Donor Architecture | Structural OS | Discovered Law | Unpruned Cross-Family | Sparse Cartridge (`85–94%` Pruned) | Disjoint Rand Ctrl |
|---|---:|---|---|---|---|
| **Alibaba `Qwen4-35B-A3B`** *(DeltaNet + 4-HC, 256E)* | `2.39 GB` (Lite) | 4-Bus `split_bus` + `zero_masked` | `79–100%` | **`87.5–100%`** (`94.4%` pruned) | **`0.0%`** |
| **Google `Gemma-4-26B-A4B`** *(Post-Norm Transformer, 128E)* | `2.55 GB` (8b) | **`Post-Norm kept_mass` Scaling** | `54.2%` Linux/Arabic, `45.8%` Tarot | **`50.0%`** Arabic, **`41.7%`** Linux (`85.2%` pruned) | **`0.0%`** (6/6) |
| **NVIDIA `Nemotron-3-30B-A3B`** *(52L Mamba-2 SSM, 128E)* | `2.35 GB` (oQ6e) | **`1-Stream Embed+Delta` Law** | **`95.8%`** Linux, `54.2%` Finnish, `45.8%` Arabic | **`70.8%`** Linux, **`58.3%`** Arabic, **`45.8%`** Finnish (`90.5%` pruned) | **`0.0%`** (6/6) |

## 6. 22-Cartridge Base-Glue / Delta Compression Audit

Across all 22 harvested `L04_k512` cartridges (`11,264` raw slots = `19.94 GB` Q4), only **`3,656` unique experts** exist (`67.5%` duplication):

| `min_freq` Threshold | Shared `base_glue` Experts (`MB` Q4) | Avg Domain Delta (`MB` Q4) | 22-Cart Library (`Raw → Factored`) | Savings |
|---:|---:|---:|---:|---:|
| `>= 3` | `1,330` (`2,354 MB`) | **`142.8`** (**`253 MB`**) | `19.94 GB → 7.91 GB` | **`60.3%`** |
| `>= 4` | `912` (`1,614 MB`) | `199.8` (`354 MB`) | `19.94 GB → 9.39 GB` | `52.9%` |
| `>= 5` | `654` (`1,158 MB`) | `246.7` (`437 MB`) | `19.94 GB → 10.76 GB` | `46.0%` |

## 7. Key Ablations & Honest Negative Findings

1. **4-Stream Hyper-Connection (`HC`) Precision:** Quantizing the 40-layer hyper-connection mixing matrices and DeltaNet `linear_attn` to 4-bit caused a `Gemma-3` 5-way Swahili stack drop (`83.3% → 41.7%`). Keeping `Q8 HC + Q6 OS + Q4 L00` (`LoomCore Lite`, `2.84 GB`) eliminated the regression (`90.0%` Gemma-3, `18/18` live hits) while keeping 8-cartridge Chimera peak RAM at `7.24 GB`.
2. **`L00` Forge Ablation:** Unloading `L00` routed experts keeps Swahili (`87.5%`) and Python (`95.8%`) intact but crashes `hard_mult_2x2` `100% → 16.7%`, proving `L00` experts are load-bearing for numeric `s3` tape forging.
3. **Negative Findings (`chess_openings` & `morse_code`):** Both stayed at `12.5%` `tok0` at `k=512`, showing multi-symbol compositional sequence decoding does not live as a simple sparse MoE lookup circuit.
