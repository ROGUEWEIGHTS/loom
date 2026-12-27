# Changelog

All notable changes to `rogueweights-loom` are documented in this file.

## [0.5.0] — 2026-12-26

### Added
- **Zero-Full-Download Hugging Face HTTP-Range Streaming (`loom remote-{inspect,extract-core,pack-cart}`):** Pure-CPU stdlib `RemoteRangeClient` + `RemoteShardStreamReader` (`src/loom/pack/{remote_http,remote_stream}.py`) with per-thread TLS keep-alive, 15-minute CDN redirect caching, header caching, and cross-tensor macro-batched HTTP Range reads (`55–81.6 MB/s`, `<256 MB` RAM) across `switch_mlp`, `ffn_experts`, `packed_experts`, and `per_expert` safetensors repositories. Streamed **`DeepSeek-V4.1-Flash`** (`511.91 GB → 12.32 GB` OS in `151.2s`, `41.54×`) and 3 frontier **`Qwen3.5-397B`** `r3d_raw` technical cartridges (`223.86 GB → 3.62 GB` each, `22.1–22.8×` held-out `kept_mass`, `16/18` native NLL wins, live zero-key `4B+397B` `CYP2C9 → VKORC1` flip).
- **Standalone Runtimes for Donors #7 & #8 (`DeepSeekV41LoomRuntime`, `Qwen3MoeLoomRuntime`, `LiveNativeCoreBackend`):** Auto-detected and dispatched in `loom serve` via `loom.runtime.arch.detect_core_arch`:
  - **Donor #7 `DeepSeek-V4.1-Flash` (`511.91 GB → 12.32 GB`, `41.54×`):** `strict=True` MXFP8 core + MXFP4 `mx.gather_qmm` expert bank; proved 3rd-lab rotating 4-stream `mHC` Split-RAM (`Cut L02` `s2` `R²=0.9925` → `Cut L15` `s3` `R²=0.7054`).
  - **Donor #8 `SU-01` (`32.5 GB → 1.64 GB`, `19.8×`):** `Qwen3MoeLoomRuntime` (`renorm_if_hit` / `zero_masked`), `qwen3_swiglu` atlas auto-detection, and **`22×+` faster batched GPU subspace SVD** in `loom scan-atlas` (`6,144E` scanned in `40.7s`, record blind modularity **`Q = 0.7704`**).
- **Algebraic & Geometric Upgrades (Pure-CPU FP64 + Runtime):**
  - **Plato's Key Groupoid (`loom.pack.key_groupoid`):** Exact `O(r)` orthogonal Procrustes keys (`ProcrustesKey`) with free norm-preserving reverse key `Q^T`, `O(H+D)` universal hub composition, and zero-data cocycle audits.
  - **Free-Monoid Prefix-Homomorphism Static $W_U$ (`loom.runtime.monoid_wu`):** Extends zero-data cross-tokenizer write-back beyond exact shared strings via clean multi-subword round-trip anchors.
  - **Quotient-Space Biorthogonal Routing & Aitchison Contrastive Gating (`loom.runtime.quotient_routing`):** Neutral-English coset subtraction + biorthogonal dual basis in `CartridgePager` (canceling pairwise sibling overlap like Swahili/Arabic) and Aitchison KL-surge contrastive logit-delta gating (`D_KL(p_cart || p_base)`).
  - **Zero-Data Cartridge Algebra & Kempf-Ness SwiGLU Balancing (`loom.scry_moe.cartridge_algebra`, `loom.pack.quantize`):** Static commutator interference detection `||[G_A, G_B]||_F`, orthogonal-complement $W_{\text{down}}$ guard, signed skill arithmetic, and optional exact monomial balancing during Q4 quantization.
- **8 New Charter-Pure Qwen4 `scry` Cartridges & Bundles (`--bundle ai-research`, `--bundle stem-demos`, expanded `--bundle blind`):** Added `ai_mech_interp_transformers`, `ml_math_spectral_stats`, `gpu_kernels_mlx_triton`, `cybersec_exploit_appsec`, `quantum_info_physics` (`manifold_scry_3d`) and `blind_c23_prob_stats_math`, `blind_c26_engineering_physics`, `blind_c18_fiction_film_games` (`static_scry_3d_blind`) to `loom pull` and `RogueWeights/loom-cartridges-qwen4-q4`.
- **Paper #2 Zenodo Citation:** Added [*The Hidden Operating System Inside Large Language Models*](https://doi.org/10.5281/zenodo.25676413) (`DOI: 10.5281/zenodo.25676413`) to `pyproject.toml` and `README.md`.

### Changed
- **Expanded `VALID_DISCOVERY_MECHANISMS`:** Added explicitly labeled `unstructured_router_only_baseline` to `loom.pack.schema` for truthful ablation and bare-router baseline manifests.
- **Expanded unit & hygiene coverage:** `52` passing pure-CPU tests (`test_remote_stream.py`, `test_new_donors.py`, `test_key_groupoid.py`, `test_monoid_wu.py`, `test_quotient_routing.py`, `test_cartridge_algebra.py`, plus expanded `pure_cpu_rel` isolation in `test_hygiene.py`).

## [0.4.0] — 2026-12-26

### Added
- **Looped cross-tokenizer Co-Processor (`--host dory2_4b`):** Pairs 4-loop `NVIDIA Dory 2.0 4B` (`131K` vocab) with `LoomCore-Qwen4` (`248K` vocab) via a SHA-256-verified zero-data static $W_U$ Reverse Plato's Key (`static_wu_reverse.npz`, `97,397` exact shared tokens, `0` prompts), achieving `2.43×` zero-shot specialist lift (`7/36 → 17/36` vs `7/36` ctrl) with `100%` intact 4-loop math/code IQ.
- **Compatibility Matrix (`COMPATIBILITY.md` & `loom compat`):** Deterministic Host × Core × Mode × Cartridge compatibility matrix plus `/carts` host-compatibility tags in `loom chat`.
- **Full-scale statistical & public-benchmark validation:** Zero-leakage `N=120` natural-chat significance for Charter-pure `manifold_scry_3d` (`p = 0.0127` vs Host, `p = 0.0118` vs disjoint ctrl; `p = 0.0013` on weak-host Swahili/Finnish), plus forced-mount public benchmark preservation (`WikiText-2`, `ARC-Challenge`, `GSM8K`).

### Changed
- **Unified `--host` flag across every CLI subcommand:** Replaced `loom serve --host-model` with `loom serve --host` so `serve`, `pull`, `console`, `generate`, `list`, and `compat` share one consistent flag.
- **Charter-pure default bundles & strict Hugging Face verification:** `loom pull --bundle starter` now defaults to `scry`-discovered cartridges (`static_scry_3d_dc` + `manifold_scry_3d`); all 29 cartridges and 5 keys on Hugging Face are upgraded to `schema_version: "1.0"` with strict `validate_package` enforcement everywhere and zero `silence_gate.npz` or `dual_phase_scry` artifacts.
- **Expanded `VALID_ROUTING_POLICIES`:** `loom.pack.schema` now accepts `zero_masked`, `renorm_if_hit`, and `kept_mass` in alignment with `SPEC.md`.
- **Hardened CLI & hygiene:** Removed dead `--core-variant q4` and `--allow-legacy` flags, fixed `zs_chimera_polyglot` expected token (`maji`), added friendly missing-MLX install hints, added `RawSafetensorsExpertStore.__del__` FD cleanup, updated `CONTRIBUTING.md`, and expanded CI & `test_hygiene.py` (version parity + full CLI smoke checks).

## [0.3.1] — 2026-12-26

- Restored `loom pull` Hugging Face Hub downloads with SHA-256 verification and `loom console --pull`.

## [0.3.0] — 2026-12-26

- Added Round-Trip Co-Processor (`loom serve --coprocessor`), OpenAI-compatible `loom serve` + `loom chat` with automatic router-guided cartridge paging, standalone `LoomCore-Qwen3.5-397B` runtime + zero-copy L1+L2 `os.pread` dynamic paging, pure-CPU `loom pack-cart --fast-pread`, and `loom compress-key` SVD compression.

## [0.2.0] — 2026-12-26

- Initial clean public release of `rogueweights-loom`: zero-data `scry_moe` 3D cartography (`static_scry_3d_dc`, `manifold_scry_3d`, blind communities), standalone pure-MLX `LoomCore` runtime, lossless Base-Glue + Delta packing, and pre-publication skeptic audit.
