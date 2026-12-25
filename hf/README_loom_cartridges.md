---
license: apache-2.0
library_name: mlx
tags:
  - loom
  - rogueweights
  - knowledge-cartridges
  - moe
  - mlx
  - apple-silicon
---

# Loom Q4 Knowledge & Skill Cartridges (`RogueWeights/loom-cartridges-qwen4-q4`)

Ten plug-and-play **`906 MB` Q4 `safetensors`** Knowledge & Skill Cartridges (`k=512`, **`94.4%` of donor routed experts deleted**), each paired with its exact layer-matched disjoint **Random Control** (`.ctrl`) for instant live falsification.

- **Zero distillation & zero host fine-tuning**
- **145 ms cold swap** (`Zero-Masked` native gating)
- **Associative stacking:** Combine any subset (`A ∪ B ∪ ...`) with zero weight averaging
- **Cross-family portable:** Works across `OLMo-2-1B`, `Gemma-3-1B`, and `SmolLM3-3B` without re-harvesting

## Skill Library (`OLMo-2-1B` + `LoomCore v1.1 Lite`, Zero 35B Loaded)

| Cartridge (`906 MB` Q4) | Category | Unplugged 1B | `+Loom` Single | `+Loom` Stacked | Disjoint Rand Ctrl |
|---|---|---:|---:|---:|---:|
| `swahili_vocab` | Language | `4.2%` | **`87.5%`** | `79.2%` | **`0.0%`** |
| `finnish_vocab` | Language | `12.5%` | **`91.7%`** | `83.3%` | **`0.0%`** |
| `korean_hangul` | Language | `29.2%` | **`91.7%`** | **`91.7%`** | **`0.0%`** |
| `japanese_kanji` | Language | `66.7%` | `87.5%` | **`91.7%`** | `37.5%` |
| `rust_systems` | Code | `25.0%` | `66.7%` | **`87.5%`** | `4.2%` |
| `music_theory` | Arts | `16.7%` | `75.0%` | **`83.3%`** | **`0.0%`** |
| `hex_binary_math` | STEM | `20.8%` | **`79.2%`** | **`79.2%`** | `16.7%` |
| `sql_patterns` | Code | `50.0%` | `70.8%` | **`87.5%`** | `12.5%` |
| `python_unix_cli` | Code | `83.3%` | **`95.8%`** | **`95.8%`** | `4.2%` |
| `hard_mult_2x2` | STEM | `58.3%` | **`100.0%`** | **`100.0%`** | `25.0%` |

See `catalog.json` for machine-readable metadata, prompts, and verified metrics.

## Quickstart

```bash
pip install "rogueweights-loom[mlx] @ git+https://github.com/rogueweights/loom.git"
loom pull --bundle chimera
loom console --demo
```
