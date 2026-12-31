# Agent Instructions — `rogueweights/loom`

`CLAUDE.md` is a symlink to this file.

## Research Discipline ("Our Methods First" Charter)

1. **Our methods first — never silent fallback:** Start from our own mathematical instruments (`scry` zero-data 3D weight geometry, gauge-invariant SwiGLU/GeGLU sketches, DC-cleaned static cross-layer circuit graphs `A_rw_dc` + `A_cf_dc`, orthogonal-subspace peeling, and Plato's Key). Industry-standard heuristics (activation/router logging on crafted Q&A prompts, template classifiers) are allowed **only as explicitly labeled baselines/controls**. Never silently substitute a shortcut for our math.
2. **Truth in naming:** Never tag code, manifests, or docs as `scry`, `zero-data`, or `gauge-invariant` unless the code literally computes that mathematical quantity. Every `.loomcart` manifest must pass `loom.pack.schema.validate_discovery_mechanism` with an explicit enum value (`static_scry_3d_dc`, `static_scry_3d`, `static_scry_3d_blind`, `manifold_scry_3d`, `wavefront_scry_3d`, `prompt_rms_baseline`, `unstructured_router_only_baseline`, `random_ctrl`). Legacy misleading labels (`dual_phase_scry`) are hard-rejected.
3. **No prompt-template crutches:** Discovery, routing, and evaluation must not share hand-crafted Q&A templates (`Clue: X -> Answer: Y`) or train linear silence gates on those templates.
4. **Pre-publication skeptic gate:** Any new capability claim requires 4-way component dissociation (`Host Alone` vs `Native LoomCore Alone` vs `Host + LoomCore` vs `Random Ctrl`), true zero-shot open-ended checks, off-target collateral PPL, and naive-baseline ablations.

## Code Structure & Hygiene Rules

- Every authored `.py` file stays **under 400 lines** and opens with a 2-line `# Depends on:` / `# Provides:` header.
- Keep pure-FP64 math (`src/loom/scry_moe/{geometry,graph,communities,discovery}.py`, `src/loom/pack/{schema,bridge,delta}.py`, `src/loom/runtime/{catalog,console_ui}.py`) strictly free of `mlx` / I/O dependencies so `python -m unittest discover -s tests -v` runs fast on pure CPU.
- **Zero private dependencies and zero hardcoded machine paths:** Never import `omlx` or `mlx_vlm`, and never hardcode machine-local user-home or external-volume paths. All model/asset roots come from CLI flags or `LOOM_HOME` (default `~/.cache/loom`).
- Weights, `.npz`, `.npy`, and `.safetensors` files stay outside git (enforced by `.gitignore`).
- Run `python -m unittest discover -s tests -v` (including `tests/test_hygiene.py`) before committing.
