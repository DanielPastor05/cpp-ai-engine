#!/usr/bin/env python3
"""Generates the tiny Qwen3 that validates the engine's against Transformers.

The published model is 1.5 GB and cannot sit in a repository, so what CI checks is
the same architecture with random weights and every size small and different from
the others: a head is not hidden / heads wide, which is true of the real one and is
the mistake a loader written from memory makes.

What comes out is what a published model looks like -- config.json and
model.safetensors, in bfloat16 -- and a file of what Transformers computes from it
in float32: the hidden state after every layer, the logits, and a greedy
continuation. tools/qwen3_reference.py does the same for the real weights.

Usage:
    pip install torch transformers safetensors
    python3 tools/generate_qwen3_fixture.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from generate_reference import FIXTURES, write_fixture  # noqa: E402

CONFIG = dict(
    vocab_size=96,
    hidden_size=24,
    intermediate_size=40,
    num_hidden_layers=3,
    num_attention_heads=6,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=64,
    rms_norm_eps=1e-6,
    rope_theta=1000000.0,
    tie_word_embeddings=True,
    attention_bias=False,
    use_sliding_window=False,
    # Larger than the default, so that the logits are far enough apart for the
    # argmax to mean something.
    initializer_range=0.5,
    bos_token_id=None,
    eos_token_id=None,
)


def main():
    torch.manual_seed(20261225)
    folder = os.path.join(FIXTURES, "qwen3_tiny")
    model = Qwen3ForCausalLM(Qwen3Config(**CONFIG)).to(torch.bfloat16)
    model.save_pretrained(folder)
    os.remove(os.path.join(folder, "generation_config.json"))

    # The published config.json, field for field, rather than the one this version
    # of Transformers writes: it is what the engine has to be able to read.
    published = dict(CONFIG, model_type="qwen3", architectures=["Qwen3ForCausalLM"],
                     hidden_act="silu", rope_scaling=None, torch_dtype="bfloat16")
    with open(os.path.join(folder, "config.json"), "w", newline="\n") as f:
        json.dump(published, f, indent=2, sort_keys=True)
        f.write("\n")

    model = Qwen3ForCausalLM.from_pretrained(folder, dtype=torch.float32,
                                             attn_implementation="eager").eval()
    ids = torch.randint(0, CONFIG["vocab_size"], (2, 13))
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
        greedy = model.generate(ids[:1], max_new_tokens=24, do_sample=False)

    # hidden_states is the embedding, then each layer's output, except that the last
    # one has already been through the final norm.
    tensors = {"ids": ids, "logits": out.logits, "greedy": greedy}
    for i, state in enumerate(out.hidden_states):
        tensors[f"state.{i}"] = state
    write_fixture(os.path.join("qwen3_tiny", "expected"), tensors)
    print(folder, sum(p.numel() for p in model.parameters()), "parameters;", greedy[0, 13:].tolist())


if __name__ == "__main__":
    main()
