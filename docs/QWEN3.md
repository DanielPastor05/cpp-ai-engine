# A published model: Qwen3-0.6B

Everything else in this repository is checked against PyTorch one operation or one block
at a time. This runs the 1.5 GB Qwen published, and asks whether what comes out is what
Transformers gets from the same file.

```bash
bash tools/download_qwen3.sh models/qwen3-0.6b          # one revision, by hash
python3 tools/qwen3_reference.py models/qwen3-0.6b wiki.test.raw reference.bin
./build-cuda/qwen3_check models/qwen3-0.6b reference.bin
```

## Whether it is the same model

float32 on both sides; Transformers 5.27.1 on the CPU, this engine on an RTX 5070 Ti
Laptop. The prompts are cut from WikiText-2's test split at random lengths, plus ten
that are not English prose. They run in batches of unequal lengths and through the
key/value cache, because that is how a server runs them and it is where the ways of being
wrong are.

| | Result |
|---|---|
| Hidden state after every layer, one prompt | within 5.9e-7 of its norm |
| Most likely next id | 100 of 100 prompts |
| Logits, 15 million of them | 9.9e-5 apart at most, 7.6e-6 on average |
| Greedy continuation, 32 ids | 100 of 100 prompts |
| Perplexity, 64 windows of 512 ids | 27.1922, and 27.1922 |

`qwen3_check` fails on a different next id or a perplexity 0.05 away. CI has no card and
does not download 1.5 GB: it runs `tests/test_qwen3.cpp`, a three-layer Qwen3 of random
weights whose layers, logits and greedy ids Transformers computed and
`tests/fixtures/qwen3_tiny` keeps.

## What it needed

- **`engine/safetensors.hpp`** reads the format published weights come in, one tensor at a
  time and with every offset checked before it is used. BF16 and F16 are widened, exactly.
- **`engine/decoder.hpp`** has the operations: RMSNorm, the gated SiLU, rotary positions,
  and attention with fewer key/value heads than query heads. They are for inference and
  refuse an input that needs a gradient, because none of them has a backward.
- **`engine/models/qwen3.hpp`** puts them together from a `config.json`, and refuses one
  that asks for something it does not do.

Weights are held in fp32, which is what a `Tensor` is: 2.4 GB for this model, and 224 KiB
of cache per position of a sequence.

## The two kernels that decide a step

A decoding step is one position per sequence. It has almost no arithmetic and has to read
all the weights, so its floor is the memory: 2.4 GB at this card's 672 GB/s is 3.6 ms.

**`project_rows`** is `x Wᵀ` with the weight as the file has it, one output per row. The
engine's `matmul` splits the shared axis over a block and reads a tile at a time, which is
right for a 4096³ product and leaves most of the memory idle for a product of one row. Here
a warp owns an output, reads its row of the weight end to end with eight loads in flight
per thread, and applies it to eight rows of `x`. The 151 936 × 1 024 output matrix went
from 5.3 ms to between 1.0 and 1.7.

**`attention_over_cache`** reads the pool of slots where it lies. As a gather, a product, a
softmax, a product and a scatter, the cache goes through memory four times to be used once.
One block takes up to four queries that read the same keys: heads that share a key/value
head, or neighbouring positions of a prompt.

`tests/test_qwen3.cpp` counts what a step moves over PCIe on a CUDA build: the ids going up,
and nothing coming down until the logits are read.

## How long it takes

RTX 5070 Ti Laptop, fp32, 511 positions already in the cache, medians of 15. The column
for Transformers is SDPA with a static cache on the same card.

**The laptop was saving power** when these were taken, both columns: Windows in its most
efficient mode and the card held to 65 W of the 140 it can take. That moves its clocks
while a program runs, so read the shape of these tables and not the second digit.

| Sequences | A step | Ids per second | Copying the logits back | Transformers, a step |
|---|---|---|---|---|
| 1 | 10.6 ms | 94 | 0.6 ms | 55 ms |
| 4 | 10.0 ms | 400 | 1.7 ms | |
| 8 | 15.8 ms | 510 | 3.2 ms | |
| 16 | 18.9 ms | 850 | 6.5 ms | 60 ms |
| 32 | 34.4 ms | 930 | 12.6 ms | |

| Prompt | This engine | Transformers |
|---|---|---|
| 32 ids | 22 ms | 61 ms |
| 128 | 59 ms | 70 ms |
| 512 | 103 ms | **70 ms** |
| 1 024 | 201 ms | **163 ms** |

**Long prompts are where it loses.** Those are ordinary matrix products, and the distance is
the one between this engine's fp32 kernels and cuBLAS.

**A short step is mostly not the card.** One sequence and four take the same time because a
step is 536 kernel launches, and launching an empty one costs 11 µs on this machine under
Windows' display driver model: 6 ms of the 10 before any weight is read. Fewer, larger
kernels would take that back, and so would recording the step as a CUDA graph. Neither is
done.

**The logits come back whole**, 152 thousand a row, because sampling is on the host. At
sixteen sequences that is a quarter of the step.

## What it does not do

Weights in bf16, checkpoints split over several files, sharing a prefix between sequences,
or paging the cache. A slot is as long as the context whatever the sequence uses of it.
