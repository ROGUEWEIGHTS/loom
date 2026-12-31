# Contributing to Loom

Thank you for helping push modular local LLMs forward!

## Development Setup

```bash
git clone https://github.com/rogueweights/loom.git
cd loom
pip install -e ".[dev]"          # pure-CPU tests & hygiene gate on any OS
# or on Apple Silicon:
pip install -e ".[mlx,dev]"      # includes self-contained pure-MLX runtime
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

All pure-CPU/MLX unit tests (`184` tests covering `scry_moe`, `pack`, `runtime`, `native`, `ergo`, `drivers`, `remote_stream`, `wavefront`, `sheaf_cohomology`, `eval_instrumentation`, and `test_hygiene.py`) run in ~8 seconds with zero GPU or downloaded model weights required.

## Code & Scientific Standards

1. **Zero external private patches:** Core runtime modules (`src/loom/runtime/qwen4_backbone.py`, `src/loom/runtime/qwen4_gdn.py`, `src/loom/pack/delta.py`, etc.) must never import `omlx` or `mlx_vlm`, and no file may hardcode machine-local paths (enforced by `tests/test_hygiene.py`).
2. **Our methods first & truth in naming:** Start from `scry` 3D weight geometry. Every `.loomcart/` manifest must pass strict `validate_discovery_mechanism` with an explicit enum value (`static_scry_3d_dc`, `static_scry_3d`, `static_scry_3d_blind`, `manifold_scry_3d`, `wavefront_scry_3d`, `prompt_rms_baseline`, `unstructured_router_only_baseline`, `random_ctrl`).
3. **Zero leakage & built-in controls:** Any new `.loomcart/` domain must enforce `probe_eval_overlap == 0` and include a strictly disjoint `control_map`.
4. **No pickle & SHA-256 verification:** Package payloads must use `.safetensors` or `.npz` (`allow_pickle=False`) with exact byte sizes and SHA-256 digests in `manifest.json`.
5. **Small files & honest negative results:** Keep every Python file under 400 lines with a 2-line `# Depends on:` / `# Provides:` header, and document failing domains and ablations openly alongside wins.
