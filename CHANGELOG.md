# Changelog

All notable changes to `rogueweights-loom` are documented in this file.

## [Unreleased]

### Added
- **`Loom-Core-350M-v1.6` Bundle Aliases & 7-Skill Launch Library Support (`loom.native.{bundle,packs}`):** Added `Loom-Core-350M-v1.6` / `v1.6` aliases in `NATIVE_MODEL_ALIASES` (`v1.5` remains default as the certified `N=10k` structured Memory B flagship) and `"myth"` / `"literature"` short aliases for the `Qwen4-35B`-extracted `myth_literature_v2` cartridge.
- **Named Cartridge Packs & Transactional Hot-Swap (`loom.native.packs`, `cli.py`, `server.py`):** Added conflict-free family/version deduplication, named packs (`full`, `launch7`/`launch6`, `dev`, `stem`, `sql`, `chat`, `bare` + `manifest.json["packs"]` overlay), `--pack` / `--bare` flags, auto-SQL attachment on `--db`/`/db`, REPL `/pack`/`/packs`/`/mount all`/`/unmount all`, and `GET /v1/packs` + transactional `"pack"` hot-swap on `POST /v1/cartridges`.
- **Unified Organ-4 `SiliconCoprocessorDeck` CLI/REPL/Server Integration (`loom.native.silicon_runtime`):** Wired all 5 calibrated loop-0 Silicon Cones (`alu`, `logic`, `util`, `science`, `fact`) + read-only SQLite (`--db`/`/db`) + OS-isolated Python Sandbox (`--code-fn`/`/exec`) + compound multi-clause triggers + live `<=32`-tok Memory B (`--fact`/`--facts-cache`) end-to-end across `loom native chat|generate|console|serve`.
- **LoomBench v1 Runtime Instrumentation (`loom.native.eval_instrumentation`, `memory_b.py`):** Added Astra P0-3 zero-leakage routed continuation scoring, single-pass `k=1..16` loop surface extraction, unified-memory accounting, and `MemoryBReaderMLX` `s_null_override` + `pass_aux_history` telemetry.

### Fixed
- **`NativeCartridgeRouter` Short-Prompt Guard (`loom.native.router`):** Fixed 1-token BOS scoring (`_drop_bos` returns empty slice on `len <= 1`) and added statistical sample-size sufficiency (`min_non_bos_tokens=5`), eliminating short-greeting false accepts (`"hi"`, `"hello"`, `"thanks!"`, `"ok"`, `"goodbye"`) while preserving pinned `chat_v5` and specialist routing.

## [0.9.0] — 2026-12-30

### Added
- **Universal Behavioral Knowledge Compiler (`loom.compiler`, `loom native compile`):** Tokenizer-free reversible-byte Behavioral Knowledge IR ($R_D, B_D, K_D$ invariants, exact additive-bias cancellation, SHA-256 verification), donor-agnostic complete-span harvester (`harvest_behavioral_ir`), and frozen-chassis `binding_plus_realize` compiler (`compile_ir_to_cartridge`, `0.0` chassis drift, `0 B` donor RAM) with one-step `--shrinkwrap` into `~112 KB` Tucker micro-cartridges (`14.16 MB` folded FP32 baseline; verified across 3 heterogeneous donors: `Qwen3.5-397B`, `Ergo-1.1T`, `Nemotron-Cascade-3`).
- **`126×–158×` Composite-Tucker Shrinkwrap & Sub-2-MB Multi-Donor Knowledge Atlases (`loom.native.tucker_cartridge`, `loom native shrinkwrap`, `loom native pack-atlas`):** Directly executable quantized `TuckerSwiGLUCartridgeMLX` (`14.16 MB → 112.1 KB`, `126.3×` vs folded FP32) and `SharedReadAtlasMLX` (`699.5 KiB` 8-domain / `1.53 MB` 16-domain 3-donor Atlas), with `<50 ms` `save_packed_cartridge` / `load_packed_cartridge` serialization (compression requires `rogueweights-scry`; packed loading is pure MLX).
- **Arbitrary-$M$ Open-Set Geometric Router (`loom.native.open_set_router`, `loom.native.open_set_stages`):** Zero-retraining, independent frozen-core whitened-peeled covector routing (`7.6e-16` leakage), shortlist-exclusive novelty gates (`26–27/29` on our 8-domain benchmark and `33/57` on our 16-domain 3-donor Atlas, `+0.0000%` causal suffix WikiText PPL), FP16 PCA-128D/256D compact keys (`0.27 ms` warm Stage-1 at `M=1,000`), and live 3-species tiered dispatch.
- **`Loom-Core v1.5` Native Runtime (`loom.native.v15_blocks`, `loom.native.memory_b`, `loom.native.loader`):** Full pure-MLX support for `AsymmetricAnchoredRadialGateMLX` (`[0.497, 1.284] * ||x_pre||`), `MemoryBReaderMLX` sparse Top-K associative fact reader + FP16 `.safetensors` fact banks (`save_fact_bank`/`load_fact_bank`, `--facts`, `/facts`), `CausalKeyShiftMLX`, and exit+`mem_b`-protected `GeoQ4` export/load.
- **Gradient-Free Vision Sensory Cartridge & 1-Row `<eos>` Verbosity Dial (`loom.native.sensory`):** Donor-agnostic closed-form FP64 Plato's Key Optic Nerve (`fit_vision_sensory_cartridge`, `project_visual_prefix`, `~8.0 MB` FP16) plugging frozen visual encoders onto Loom-Core's `W_E` hypersphere via `prefix_embeds` (`100%` unseen shapes, `75%` strictly unseen Color×Shape vs `2.1%` shuffled on our `N=48` controlled geometry eval, `0.0` weight edits) plus reversible 1-row `<eos>` dial (`solve_chat_eos_dial`, `set_eos_dial`, `--eos-dial`, `/eos`, FP32 & GeoQ4 safe).
- **Exact Pre-Allocated MLX KV Cache (`3.78×` Prefill / `1.89×` Decode) & Pass-Selective Cartridge Masks (`loom.native.kv_cache`, `--pass-mask`, `/mask`):** Pre-allocated step-grown KV + native GQA Softmax1 SDPA on native loop caches (`4K` prefill `1,284 → 340 ms`, decode `30.1 → 15.9 ms/tok`, peak RAM `6.32 → 2.44 GB`), ROLM `hybrid64_c13` shared-loop layout, and `set_cartridge_pass_mask` (`0011`, `0.5`).
- **Human & Agent Ergonomics (`loom native chat`, `loom native serve`, `loom.native.stream`):** Zero-flag streaming `loom native chat` (defaults to `Loom-Core-350M-v1.5` GeoQ4 + packed cartridge auto-discovery) with real-time token deltas, TTFT & routing telemetry, `/compare` side-by-side base-vs-cartridge demo, and an OpenAI-compatible HTTP server (`loom native serve`) with SSE `stream: true` and catalog-scoped live `GET/POST /v1/cartridges` hot-swap.
- **7 Organ-4 Silicon Co-Processors (5 Cone-Gated + 2 Explicit-Attach, `loom.native.silicon_{alu,logic,sqlite,util,science,sandbox,oracle_cache}`):** Zero-weight loop-0 geometric cone routing (`0.9974–1.0000` held-out AUROC, `0/12` false triggers on prose/code/SQL) gating hardened deterministic pure-CPU peripherals on frozen `Loom-Core-350M-v1.5`: Silicon ALU (`31/32` math, `8/8` hard), Silicon Logic / Z3 SMT / SymPy (`32/32` exact, pure AST compilers + bounded budgets/deadlines), Live Read-Only SQLite Schema-Linker & Self-Repair (`0/24 → 20/24` valid / `11/24` exact live DB, isolated zero-UDF read-only connections, `4/4` SQLi blocked), Zero-Dep Silicon Utility Belt (`35/36` bitwise/CIDR/calendar/SHA-256/regex/BPE-counting with ReDoS guards & hard deadlines), Physics & Chemistry Dimensional-Analysis (`32/32` exact IUPAC/stoichiometry/SI/CODATA), AST-Guarded Isolated Python Sandbox (`7/20` visible / `5/20` hidden, stripped allowlisted module namespaces & completion sentinel, `7/7` attacks blocked), and Epistemic Oracle Auto-Cache (`18/18` unknown detection → `3.89 ms` zero-SGD `Memory B` caching → `-88.9%` offline escalations).
- **Standalone `LoomCore-Ergo-1.1T` Runtime (`loom.ergo`, `loom ergo {pull,chat,generate,serve,carts}`):** Pure-MLX runtime with Hermit Crab `v4`, heterogeneous MXFP4 + Bal+Sort Q2/Q3/Q4 cartridge hot-swap, Digit-Locked Silicon ALU (`32/32` math), and catalog-scoped OpenAI HTTP server.

### Changed
- **Default native model updated to `Loom-Core-350M-v1.5`** (`v1.4`, `v1.3`, `v1.2`, and `150m` remain available via `--model`).
- `discover_native_cartridges()` now auto-discovers both folded (`cart_*_folded.safetensors`) and packed shrinkwrap cartridges (`.safetensors` + sidecar `.json`).

## [0.8.0] — 2026-12-29

### Added
- **Triple-Gauge Orthogonal `LoopRes R>=2` + Zero-Replay Speculative Drivers (`loom.drivers`, `loom driver {ask, chat, serve, inspect}`):** Pure-MLX runtime for `BlockH128` Triple-Gauge `GeoQ4Mix` drivers (`RogueWeights/Noema-Riemann-27B-GeoQ4Mix`, `RogueWeights/Clean-5-27B-GeoQ4Mix`) featuring `LoopRes R=2` (96 effective layers), zero-replay hybrid-DeltaNet speculative decoding with bundled `303 MB` MTP head or NVIDIA `0.8B` draft (`31–38 tok/s`), conflict-free orthogonal merging (`orthogonal_merge.py`), and an OpenAI-compatible HTTP server (`loom driver serve`).
- **Custom Looped `Loom-Core v1.3 / v1.4` (`SO(2)` Pythagorean) Runtime & Diversity Dial (`loom.native`):** Added full pure-MLX support for `LoomVResLoopV13Induct` and `LoomVResLoopV14SO2` (`RogueWeights/Loom-Core-350M-v1.4`, `319.2 MB` exit-protected `GeoQ4` at `264.6 tok/s` `k=2` / `165.6 tok/s` `k=4`, `62.5%` `py4`, `0/192` dead heads), `protect_exit=True` GeoQ4 export, and Paper #4 (`10.5281/zenodo.25773228`) cartridge gain diversity dial (`--cart-alpha` / `/alpha`, `set_cartridge_alpha()`).
- **Zero-Overhead `Bal+Sort` Gauge & `OptMSE` Affine Packer (`loom.pack.opt_mse`):** Pure-CPU exact SwiGLU & cubic `ReLU²` monomial balancing + scale-sorted neuron permutation (`0.00 ms` runtime overhead) and Lloyd-Max MSE-optimal affine quantization for compact Q2/Q3/2-2-3 `.loomcart/` packing across `35B`, `397B`, `512B`, and `1.1T` MoE donors.
- **Polynomial Stack Interaction Spectrum & Harder–Narasimhan Redundancy Filtration (`loom.scry_moe.{stack_polynomial,hn_filtration}`):** Pure-CPU multi-cartridge stack diagnostics detecting collective-only subspace crowding and blind redundancy splits.

### Changed
- **Default native model updated to `Loom-Core-350M-v1.4`** (`Loom-Core-350M-v1.3`, `v1.2`, and `150M-v1` remain available via `--model v1.3|v1.2|150m`).

## [0.7.0] — 2026-12-28

### Added
- **Loom-Core `v1.2` (`LoomVResLoopV12` / `Loom-Core-350M-v1.2`) Runtime & Aliases:** Added pure-MLX `CartanHouseholderGateMLX` (Option-B Cartan–Dieudonné KM-Householder `SO(d)` reflection pairs) in `loom.native.{blocks,vresloop}`, auto-inference of `v1.1`/`v1.2` safetensors configs, forward-compatible `GeoQ4` loading, and `Loom-Core-350M-v1.2` (`350m`, `v1.2`) aliases in `loom.native.bundle` (`6.67` val PPL, `100/100/100%` unseen `1–3`-hop & copy flat to `k=16` (`68L`), `62.1×` Split-RAM, `0/192` dead heads, `249 MB` `GeoQ4`).
- **Cached Exit-Probe Dynamic Looping (`self_confidence` / `hybrid`) & `--chat` Pinned Routing:** Upgraded `loom.native.{adaptive_halt,mlx_hooks,router,cli}` with cached exit-probe logits (`2.0–2.5×` `GeoQ4` speedup → `165–172 tok/s`, `<1e-5` parity), pinned driver routing (`--pin` / `--chat` auto-pinning `chat_instruct` alongside routed domain cartridges), repetition penalty (`--rep-penalty`), and `/history` + `/clear` console commands.
- **Live X-Ray Co-Processor Terminal Demo (`loom demo coprocessor`):** Added human-paced side-by-side X-Ray terminal showdown (`--preset tiny|headline|397b [--mock]`) showing Host vs. Random Control vs. LoomCore live token-by-token.
- **Grassmannian Polar Regulator & Remote HTTP FD Fix:** Added `normalize_mode="grassmann_polar"` in `loom.scry_moe.regulator` (eliminating 397B massive-activation outlier collapse: `0.0198 → 0.7999`) and bounded keep-alive connection pooling in `loom.pack.remote_http` (fixing macOS 256-FD exhaustion).

### Changed
- **Default native model updated to `Loom-Core-350M-v1.2`** (`Loom-Core-150M-v1` remains supported via `--model 150m`).
- **Updated `NOTICE`** to reflect `rogueweights/scry`'s move to Apache-2.0.

## [0.6.0] — 2026-12-27

### Added
- **First Custom From-Scratch Looped Core OS (`loom.native` & `loom native {generate, console, inspect, export-geoq4}`):** Pure-MLX runtime for our custom `144.33M` Contractive Looped Reasoning Core (`LoomVResLoopPlus` / `Loom-Core-150M-v1`, `2L + 3L×k + 2L`, `9.44` val PPL, `100/98.4/90.6%` unseen `1–3`-hop, `48.4%` zero-shot `4`-hop, `100%` `3×` copy flat from `k=2` (`10L`) to `k=16` (`52L`), `41.2×` emergent `V0` Split-RAM, `0/112` dead heads) shipping both full FP32 (`551 MiB`) and Geometry-Aware `GeoQ4` (`100 MiB`) weights plus 7 full-FP32 `12.6 MB` folded SwiGLU Knowledge Cartridges (`0` extra layers, `Regulator stackability = 0.99062`, `7/7` diagonal dissociation).
  - **Weber–Fechner Inline Cartridge Router (`loom.native.router`):** Zero-template, zero-extra-weight loop-0 3D SwiGLU write-energy router hitting **`24/24` (`100%`)** exact top-1 routing across Wavefront v2 distilled cartridges, **`0.00000` neutral English KL**, and **`162.3 tok/s`** with all 7 FP32 cartridges mounted simultaneously.
  - **Canonical-Loop-Height Adaptive Early Halting (`loom.native.adaptive_halt`, `--adaptive-halt`):** Zero-learned-gate per-token early halting allocating `1.84–1.90×` more loops to hard multi-hop answers than easy prose (`3.49` mean loops, matching/beating fixed `k=4` at up to `+11%` speed).
  - **SHA-256 Native Bundle Schema (`loom.native.bundle`):** Strict `kind="loom_native"`, `schema_version="1.0"` verification (`loom native inspect <bundle> --verify`).
- **Wavefront `v2` Full-BF16 Extraction & Symmetric `shrinkage_renorm`:** Added `--simplex-power 2.0`, `--exclude-base-glue`, `--sparse-graph`, unquantized BF16 `pread` (`gate_up_proj` splitting + Metal `mx.gather_mm`), and symmetric `shrinkage_renorm(λ=0.15, max_gain=1.6)` across both `Qwen4-35B` and `Qwen3.5-397B` (`17/20` Welsh oracle parity; `45/80` Paper #2 `N=80` with `24:0` zero task regressions, `p=1.2e-7`, beating 35B `prompt_rms` by `+8.7 pp`; `17/18` (`94.4%`) full-BF16 live auto-routing; `19:0` native / `8:0` zero-key Co-Proc wins on `N=36` 397B STEM expansion).
- **Cohomological-Inspired, Regulator, Selmer/Laplace & `Neural-Sha` Dark-Layer Rescue:** Added Hodge-inspired graph-flow hole-filling (`loom discover base-glue --sparse-graph --hodge-hole-fill`), $m$-way Cartridge Regulator & lossless Isogeny Bridge delta packing (`40.8–60.4%` BF16 disk savings), `loom compat --stack` stackability audits, L1 positive-cone Isotypical routing, Selmer/Laplace dark-layer filtering (`66%` I/O cut, `+15 pp` Welsh), and live `Neural-Sha` dark-layer NVMe rescue.

### Changed
- **Full-precision BF16/FP32 recommended for local harvesting & native cores:** Unquantized BF16 Wavefront v2 cartridges and full-FP32 `Loom-Core-150M-v1` + native cartridges are now the recommended local workflows (while published Q4 Hugging Face quickstart bundles remain available via `loom pull --bundle scry` and `GeoQ4` remains an opt-in `--geoq4` edge format).
- **Expanded pure-CPU test & hygiene suite:** `84` passing pure-CPU unit and AST hygiene tests verified with `mlx`/`mlx_lm` absent (`test_native_core.py`, `test_wavefront.py`, `test_sheaf_cohomology.py`, `test_equivariant_bsd_gate.py`, `test_selmer_dark_layers.py`, `test_dark_layer_rescue.py`, `test_compat_stack.py`, `test_hygiene.py`).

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
