---
license: apache-2.0
library_name: mlx
tags:
  - loom
  - rogueweights
  - adapters
  - cross-family
  - modular-ai
---

# Loom Host Adapters (`RogueWeights/loom-keys-qwen4`)

Compact **Scaled FP16** linear Plato's Key adapters (`.loomkey/`) connecting small open-weight host models across completely unrelated model families and tokenizers into [`RogueWeights/loom-core-qwen4-lite`](https://huggingface.co/RogueWeights/loom-core-qwen4-lite) (`Cut L04`, zero `L01 PLE`).

Each adapter is fit purely on CPU via ridge regression over `~13K` neutral English calibration tokens (zero target-domain words, zero fine-tuning of host weights).

## Included `.loomkey` Adapters

| Host Model | Family / Tokenizer | Tap Layers | Size (Scaled FP16) | Directory |
|---|---|---|---:|---|
| **AllenAI `OLMo-2-0425-1B`** | OLMo-2 (100K BPE) | `[0, 4, 9, 13]` | `96 MB` | `olmo2_1b__to__qwen4__L04.loomkey/` |
| **Google `Gemma-3-1B-PT`** | Gemma-3 (262K SentencePiece) | `[0, 7, 15, 22]` | `54 MB` | `gemma3_1b__to__qwen4__L04.loomkey/` |
| **HuggingFace `SmolLM3-3B-Base`** | SmolLM3 (128K Llama-3 BPE) | `[0, 10, 20, 30]` | `96 MB` | `smollm3_full_depth__to__qwen4__L04.loomkey/` |

## Quickstart

```bash
pip install "rogueweights-loom[mlx] @ git+https://github.com/rogueweights/loom.git"
loom pull --host olmo2_1b --bundle starter
loom console
```
