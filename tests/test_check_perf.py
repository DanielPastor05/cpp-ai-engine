"""The verdict of tools/check_perf.py, without a GPU, a build or a stopwatch.

    python -m unittest discover -s tests

The measuring half cannot run in CI. The judging half can, and it is the half that
was wrong: it forgave any drift as long as no other row had moved the opposite way,
so a single kernel losing half its speed while everything else held still was
reported as a warm machine.
"""

import importlib.util
import pathlib
import unittest

PATH = pathlib.Path(__file__).resolve().parent.parent / "tools" / "check_perf.py"
SPEC = importlib.util.spec_from_file_location("check_perf", PATH)
check_perf = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_perf)


def judge(**slowdowns):
    """Rows named with underscores, each with a 10% tolerance."""
    return check_perf.judge({k.replace("_", "-"): (v, 0.1) for k, v in slowdowns.items()})


class Slowdown(unittest.TestCase):
    def test_more_seconds_and_fewer_gflops_are_both_slower(self):
        self.assertAlmostEqual(check_perf.slowdown(20.0, 10.0, "s"), 2.0)
        self.assertAlmostEqual(check_perf.slowdown(5000.0, 10000.0, "GFLOP/s"), 2.0)


class Judge(unittest.TestCase):
    def test_everything_in_place(self):
        verdict = judge(mnist_engine_cpu=1.02, mnist_pytorch_cpu=0.97)
        self.assertEqual(set(verdict.values()), {"ok"})

    def test_one_regression_among_steady_rows_fails(self):
        verdict = judge(mnist_engine_cpu=1.0, mnist_pytorch_cpu=1.0,
                        matmul_vectorized=2.0, matmul_cublas=1.0)
        self.assertEqual(verdict["matmul-vectorized"], "DRIFT")

    def test_a_slow_machine_is_forgiven(self):
        verdict = judge(mnist_engine_cuda=1.4, mnist_pytorch_cuda=1.38)
        self.assertEqual(verdict["mnist-engine-cuda"], "machine")

    def test_a_regression_on_a_slow_machine_is_not(self):
        verdict = judge(mnist_engine_cuda=2.4, mnist_pytorch_cuda=1.2)
        self.assertEqual(verdict["mnist-engine-cuda"], "DRIFT")

    def test_nothing_is_forgiven_without_its_control(self):
        # The control was skipped: there is no evidence about the machine.
        self.assertEqual(judge(mnist_engine_cuda=1.4)["mnist-engine-cuda"], "DRIFT")

    def test_a_cpu_control_says_nothing_about_the_gpu(self):
        verdict = judge(matmul_vectorized=1.4, mnist_pytorch_cpu=1.4)
        self.assertEqual(verdict["matmul-vectorized"], "DRIFT")

    def test_somebody_elses_code_cannot_fail_this_repository(self):
        self.assertEqual(judge(mnist_pytorch_cuda=1.5)["mnist-pytorch-cuda"], "machine")


class Commands(unittest.TestCase):
    def test_every_kernel_flag_is_one_the_benchmark_accepts(self):
        source = (PATH.parent.parent / "bench" / "bench_matmul.cpp").read_text(encoding="utf-8")
        for kernel in check_perf.KERNELS.values():
            self.assertTrue(f'"--kernel={kernel}"' in source or f'value == "{kernel}"' in source,
                            kernel)

    def test_every_published_kernel_is_measured(self):
        # A claim that names its own machine was taken on another card, and running
        # it on the one on record would say nothing about it.
        claims = check_perf.load_claims()["claims"]
        published = {c["id"] for c in claims if c["unit"] == "GFLOP/s" and "machine" not in c}
        self.assertEqual(published, set(check_perf.KERNELS))


if __name__ == "__main__":
    unittest.main()
