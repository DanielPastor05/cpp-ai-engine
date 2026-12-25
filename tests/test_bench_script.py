"""tools/bench_matmul_isolated.sh, against a benchmark that prints what it is told.

It read the unit of the time column as the GFLOP/s, so it could not compare two
attempts: "best of three" was always the first of them.
"""

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent

# The second attempt is the fastest, and by enough that 900 sorts after 1000 as text.
BENCH = """#!/usr/bin/env bash
kernel="${1#--kernel=}"
echo x >> "attempts-$kernel"
case $(wc -l < "attempts-$kernel") in
    1) row="1.500 ms      900.0        9.0%" ;;
    2) row="1.000 ms     1000.0       10.0%" ;;
    *) row="2.000 ms      500.0        5.0%" ;;
esac
echo "  kernel               time      GFLOP/s   % of peak"
echo "  $kernel   $row"
"""


@unittest.skipUnless(os.name == "posix" or "MSYSTEM" in os.environ, "needs a POSIX shell")
class IsolatedBenchmark(unittest.TestCase):
    def test_the_fastest_attempt_is_the_one_printed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            (tmp / "build-cuda").mkdir()
            (tmp / "bin").mkdir()
            shutil.copy(ROOT / "tools" / "bench_matmul_isolated.sh", tmp)
            for path, text in ((tmp / "build-cuda" / "bench_matmul", BENCH),
                               (tmp / "bin" / "sleep", "#!/bin/sh\n")):
                path.write_text(text, encoding="utf-8", newline="\n")
                path.chmod(0o755)
            env = dict(os.environ, PATH=str(tmp / "bin") + os.pathsep + os.environ["PATH"])
            out = subprocess.run([shutil.which("bash"), "bench_matmul_isolated.sh", "64", "1", "3"],
                                 cwd=tmp, env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        rows = dict(line.split(None, 1) for line in out.stdout.splitlines()
                    if line.startswith("  ") and "GFLOP/s" not in line)
        self.assertIn("cublas-fp16", rows)
        for kernel, row in rows.items():
            self.assertEqual(row.split(), ["1000.0", "10.0%"], kernel)


if __name__ == "__main__":
    unittest.main()
