#!/usr/bin/env python3
"""Runs a published Qwen3 in Transformers and writes down what it computes.

examples/qwen3_check.cpp runs the same inputs through the engine and compares. What
is written, in the engine's own weight format:

  ids, lengths    a hundred prompts, padded on the right, and how long each is
  logits          the logits after each prompt's last id
  greedy          the ids a greedy generation continues each prompt with
  state.N         the hidden state after every layer, for the first prompt
  text            windows of WikiText-2's test split
  nll             the mean negative log-likelihood Transformers gives each window

The prompts are taken from the same split, cut at random lengths, and from a list of
things that are not English prose: the other places a mistake would show.

float32 on both sides, with the attention written out rather than a fused kernel, so
that what is compared is the model and not two precisions of it.

Usage:
    pip install torch transformers safetensors
    python3 tools/qwen3_reference.py <model directory> <wikitext test split> out.bin
"""

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import generate_reference  # noqa: E402

OTHER = [
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "SELECT name, COUNT(*) FROM orders WHERE",
    "La capital de Francia es",
    "\u4e2d\u56fd\u7684\u9996\u90fd\u662f",
    "\u0421\u0442\u043e\u043b\u0438\u0446\u0430 \u0420\u043e\u0441\u0441\u0438\u0438 \u2014",
    "3 + 4 * 12 =",
    "{\"name\": \"Ada\", \"born\":",
    "<|im_start|>user\nWhat is a mutex?<|im_end|>\n<|im_start|>assistant\n",
    "a",
    "\U0001f600\U0001f680 e\u0301 \ufb01n",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model")
    parser.add_argument("text")
    parser.add_argument("out")
    parser.add_argument("--prompts", type=int, default=100)
    parser.add_argument("--new", type=int, default=32)
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--window", type=int, default=512)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager").to(device).eval()

    with open(args.text, encoding="utf-8") as f:
        corpus = torch.tensor(tokenizer(f.read()).input_ids)
    rng = random.Random(20261225)
    prompts = [tokenizer(t).input_ids for t in OTHER]
    while len(prompts) < args.prompts:
        length = rng.randint(1, 200)
        at = rng.randrange(len(corpus) - length)
        prompts.append(corpus[at:at + length].tolist())

    started = time.time()
    longest = max(map(len, prompts))
    ids = torch.zeros(len(prompts), longest)
    logits, greedy, states = [], torch.zeros(len(prompts), args.new), None
    with torch.no_grad():
        for i, prompt in enumerate(prompts):
            ids[i, :len(prompt)] = torch.tensor(prompt)
            one = torch.tensor([prompt], device=device)
            out = model(one, output_hidden_states=i == 0)
            logits.append(out.logits[0, -1].cpu())
            if i == 0:
                states = [s[0].cpu() for s in out.hidden_states]
            # Without a stopping id: the point is as many comparisons as can be had.
            sequence = model.generate(one, attention_mask=torch.ones_like(one), do_sample=False,
                                      max_new_tokens=args.new, eos_token_id=None,
                                      pad_token_id=0, temperature=None, top_p=None, top_k=None)
            greedy[i] = sequence[0, len(prompt):].cpu()

        step = len(corpus) // args.windows
        text = torch.stack([corpus[w * step:w * step + args.window] for w in range(args.windows)])
        nll = []
        for window in text:
            scores = model(window[None].to(device)).logits[0, :-1]
            nll.append(torch.nn.functional.cross_entropy(scores, window[1:].to(device)).cpu())

    tensors = {"ids": ids, "lengths": torch.tensor([len(p) for p in prompts]),
               "logits": torch.stack(logits), "greedy": greedy, "text": text,
               "nll": torch.stack(nll)}
    for i, state in enumerate(states):
        tensors[f"state.{i}"] = state
    generate_reference.write_tensors(args.out, tensors)
    print(f"{len(prompts)} prompts, {args.windows} windows of {args.window}; perplexity "
          f"{torch.exp(torch.stack(nll).mean()).item():.4f}; {device}, "
          f"{time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
