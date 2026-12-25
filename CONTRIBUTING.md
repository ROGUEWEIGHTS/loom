# Contributing to Loom

Thank you for helping push modular local LLMs forward!

## Development Setup

```bash
git clone https://github.com/rogueweights/loom.git
cd loom
pip install -e ".[dev]"          # pure-CPU tests on any OS
# or on Apple Silicon:
pip install -e ".[mlx,dev]"      # includes self-contained pure-MLX runtime
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

Pure-CPU tests (`test_schema.py`, `test_catalog_and_ui.py`, `test_delta_and_hygiene.py`) run on Linux, macOS, and Windows in under a second. MLX GPU tests (`test_mlx_runtime.py`) run automatically on Apple Silicon and skip cleanly on CPU-only machines.

## Code & Scientific Standards

1. **Zero external private patches:** Core runtime modules (`src/loom/qwen4_backbone.py`, `src/loom/qwen4_gdn.py`, `src/loom/delta.py`) must never import `omlx` or `mlx_vlm`.
2. **Zero leakage & built-in controls:** Any new `.loomcart/` domain must enforce `probe_eval_overlap == 0` and include an exact layer-matched disjoint `control_map`.
3. **No pickle & SHA-256 verification:** Package payloads must use `.safetensors` or `.npz` (`allow_pickle=False`) with exact byte sizes and SHA-256 digests in `manifest.json`.
4. **Honest negative results:** Document failing domains and ablations openly alongside wins.
