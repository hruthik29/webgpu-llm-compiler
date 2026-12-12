# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "transformers", "gguf", "numpy", "accelerate", "sentencepiece"]
# [[tool.uv.index]]
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# name = "cpu"
# [tool.uv.sources]
# torch = { index = "cpu" }
# ///
"""Check our scores against Hugging Face Transformers at full precision, from the same file.

node bench/exact.ts && uv run bench/exact.py
"""

import json

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

for name, ours in json.load(open("models/scores.json")).items():
    file = {"gguf_file": f"{name}.gguf"}
    config = AutoConfig.from_pretrained("models", **file)
    config.pad_token_id = None  # one file names a token that doesn't exist
    model = AutoModelForCausalLM.from_pretrained("models", config=config, dtype=torch.float32, **file)
    if name == "stories15M":
        # This old file doesn't say how many key heads it has (the same as its query heads), and then
        # Transformers skips putting the query and key weights back in the order it expects.
        for layer in model.model.layers:
            for part in (layer.self_attn.q_proj, layer.self_attn.k_proj):
                rows = part.weight.data.reshape(config.num_attention_heads, -1, 2, config.hidden_size)
                part.weight.data = rows.swapaxes(1, 2).reshape(part.weight.shape)
    with torch.no_grad():
        theirs = model(torch.tensor([ours["tokens"]])).logits[0].numpy()
    mine = np.array(ours["scores"])
    gap = np.abs(mine - theirs)
    print(
        f"{name}: {mine.size:,} scores after {len(mine)} tokens; they range over {np.ptp(theirs):.0f}; "
        f"largest difference {gap.max():.5f}; same favourite {np.mean(mine.argmax(1) == theirs.argmax(1)):.0%}"
    )
