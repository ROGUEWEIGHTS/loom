# Changelog

All notable changes to `rogueweights-loom` are documented in this file.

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
