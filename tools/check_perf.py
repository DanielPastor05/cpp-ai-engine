#!/usr/bin/env python3
"""Re-runs the benchmarks and compares them against docs/performance.json.

The other half of tools/claimcheck.py. That one proves the documents agree
with each other; this one proves they agree with the machine.

**It is deliberately not in CI**, and the reason is worth stating rather than
leaving as an omission. GitHub's runners are shared, virtualised, and have no
GPU. A timing threshold on one drifts by more than the differences being
measured -- this project has the receipts, having once recorded a 3x MNIST
regression that was pure thermal noise, and having found that a benchmark sweep
in a single process is biased by up to 1.6x by the card heating up. A
performance test that fails at random teaches people to ignore a red CI, and a
CI nobody trusts is worse than no CI. So the check that blocks a merge is the
one that cannot flake, and this one runs where the numbers were taken.

It needs: both build trees, a CUDA-capable card, and PyTorch for the comparison
rows. Whatever is missing is skipped and named, never silently passed.

Usage:
    python tools/check_perf.py             # everything available
    python tools/check_perf.py --quick     # skip the 4096-cubed matmul sweep
"""

import argparse
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLAIMS = os.path.join(REPO, "docs", "performance.json")


def binary(tree, name):
    """Release/ on multi-config generators, the tree root otherwise."""
    for candidate in (os.path.join(REPO, tree, "Release", name + ".exe"),
                      os.path.join(REPO, tree, "Release", name),
                      os.path.join(REPO, tree, name + ".exe"),
                      os.path.join(REPO, tree, name)):
        if os.path.exists(candidate):
            return candidate
    return None


def run(cmd, env=None):
    merged = dict(os.environ)
    if env:
        merged.update(env)
    out = subprocess.run(cmd, capture_output=True, text=True, env=merged,
                         cwd=REPO, timeout=1800)
    return out.stdout + out.stderr


def last_epoch_seconds(text):
    """The demo prints cumulative elapsed time, so the last line is the total."""
    times = re.findall(r"Loss = .*?\|\s+([\d.,]+) s", text)
    return float(times[-1].replace(",", ".")) if times else None


def final_accuracy(text):
    m = re.search(r"Final accuracy on the test set: ([\d.,]+)%", text)
    return float(m.group(1).replace(",", ".")) if m else None


# Each measurement returns (value, note) or (None, why it was skipped). Best of
# `reps`, because the minimum is the least contaminated sample: a slow run means
# something else was using the machine, a fast one cannot mean less than the
# work took.
def measure_mnist(tree, reps=3):
    exe = binary(tree, "mnist_demo")
    if exe is None:
        return None, f"{tree}/mnist_demo not built"
    best, acc = None, None
    for _ in range(reps):
        text = run([exe])
        t = last_epoch_seconds(text)
        if t is None:
            return None, "could not parse the demo's output"
        best = t if best is None else min(best, t)
        acc = final_accuracy(text) or acc
    return best, f"best of {reps}, accuracy {acc}%"


def measure_pytorch(args, reps=3):
    python = os.path.join(REPO, ".torch", "Scripts", "python.exe")
    if not os.path.exists(python):
        python = os.path.join(REPO, ".torch", "bin", "python")
    if not os.path.exists(python):
        return None, "no .torch venv; see docs/PERFORMANCE.md for the pip line"
    best = None
    for _ in range(reps):
        text = run([python, os.path.join("tools", "bench_pytorch.py")] + args)
        m = re.search(r"Training time: ([\d.]+) s", text)
        if not m:
            return None, "could not parse bench_pytorch.py output"
        t = float(m.group(1))
        best = t if best is None else min(best, t)
    return best, f"best of {reps}"


# The published claim, and the name bench_matmul's --kernel= takes for it.
KERNELS = {
    "matmul-vectorized": "vectorized",
    "matmul-fp16": "fp16",
    "matmul-tf32": "tensorcore",
    "matmul-cublas": "cublas",
}


def measure_matmul(kernel):
    exe = binary("build-cuda", "bench_matmul")
    if exe is None:
        return None, "build-cuda/bench_matmul not built"
    text = run([exe, "--size=4096", "--kernel=" + kernel])
    m = re.search(r"\d+\.\d+ ms\s+([\d.]+)\s", text)
    return (float(m.group(1)), "4096 cubed") if m else (None, "could not parse output")


def measure_accuracy():
    exe = binary("build", "mnist_demo")
    if exe is None:
        return None, "build/mnist_demo not built"
    value = final_accuracy(run([exe]))
    return (value, "one run") if value is not None else (None, "could not parse output")


MEASUREMENTS = {
    "mnist-engine-cpu": lambda a: measure_mnist("build"),
    "mnist-engine-cuda": lambda a: measure_mnist("build-cuda"),
    "mnist-pytorch-cpu": lambda a: measure_pytorch(["--device", "cpu"]),
    "mnist-pytorch-cuda": lambda a: measure_pytorch([]),
    "mnist-pytorch-cuda-tf32": lambda a: measure_pytorch(["--tf32"]),
    "mnist-accuracy": lambda a: measure_accuracy(),
}
for _claim, _kernel in KERNELS.items():
    MEASUREMENTS[_claim] = lambda a, k=_kernel: (
        (None, "skipped by --quick") if a.quick else measure_matmul(k))

# For each row this project implements, a row on the same device that it does not.
# A regression in one of these kernels cannot also slow PyTorch or cuBLAS down, so
# whatever moves the control is the machine: a loaded box, a warm card, or a
# different one entirely.
CONTROLS = {
    "mnist-engine-cpu": "mnist-pytorch-cpu",
    "mnist-engine-cuda": "mnist-pytorch-cuda",
    "matmul-vectorized": "matmul-cublas",
    "matmul-fp16": "matmul-cublas",
    "matmul-tf32": "matmul-cublas",
}
NOT_OURS = {"mnist-pytorch-cpu", "mnist-pytorch-cuda", "mnist-pytorch-cuda-tf32", "matmul-cublas"}


def slowdown(value, expected, unit):
    """How many times slower than published. Above 1 is always worse, whatever the unit."""
    return expected / value if unit == "GFLOP/s" else value / expected


def judge(rows):
    """{id: (slowdown, tolerance)} -> {id: "ok" | "machine" | "DRIFT"}.

    A row outside its tolerance is forgiven only if its own control moved with it:
    what is left after dividing by the control has to be within tolerance. Without
    a control there is no evidence about the machine, and nothing is forgiven.
    """
    verdict = {}
    for row, (ratio, tolerance) in rows.items():
        control = rows.get(CONTROLS.get(row))
        if abs(ratio - 1) <= tolerance:
            verdict[row] = "ok"
        elif row in NOT_OURS:
            verdict[row] = "machine"
        elif control is not None and abs(ratio / control[0] - 1) <= tolerance:
            verdict[row] = "machine"
        else:
            verdict[row] = "DRIFT"
    return verdict


def load_claims():
    with open(CLAIMS, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="skip the 4096-cubed matmul rows")
    args = ap.parse_args()

    data = load_claims()

    print(f"Machine on record: {data['machine']['cpu']} + {data['machine']['gpu']}")
    print("If yours is not that one, expect these to differ and do not 'fix' the")
    print("documents to match your hardware.\n")

    rows, lines, skipped, failures = {}, [], [], []
    for claim in data["claims"]:
        if claim["id"] not in MEASUREMENTS:
            continue
        value, note = MEASUREMENTS[claim["id"]](args)
        expected, unit = claim["value"], claim["unit"]
        if value is None:
            skipped.append(f"{claim['id']}: {note}")
            continue
        text = f"{claim['id']:<26} {value:9.2f} {unit}, published {expected}  ({note})"
        if "floor" in claim:
            # Accuracy is held to a floor, not to a speed.
            low = value < claim["floor"]
            lines.append(("DRIFT" if low else "ok", text))
            continue
        rows[claim["id"]] = (slowdown(value, expected, unit), claim["tolerance"])
        lines.append((claim["id"], text))

    verdict = judge(rows)
    for key, text in lines:
        mark = verdict.get(key, key)
        print(f"  [{mark:>7}]  {text}")
        if mark == "DRIFT":
            failures.append(text)

    print()
    if skipped:
        print(f"{len(skipped)} claim(s) not measured:")
        for s in skipped:
            print(f"  {s}")
        print()
    if not lines:
        print("Nothing was measured, so nothing was checked.")
        return 2

    if "machine" in verdict.values():
        print("Rows marked 'machine' are out of tolerance together with code this")
        print("project does not implement. Re-run on an idle machine before believing")
        print("any of them, in either direction.\n")

    if failures:
        print("Measurements no longer match what the documents publish, and the machine")
        print("does not explain it:\n")
        for line in failures:
            print(f"  {line}")
        print("\nIf it is real: update docs/performance.json and every file that cites")
        print("the number, then run tools/claimcheck.py to find them all.")
        return 1

    print(f"{len(lines)} claim(s) re-measured, none of them contradicted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
