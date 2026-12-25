"""Facts the documents state about the code, compared with the code.

    ENGINE_TEST_BINARY=build/test_engine python -m unittest discover -s tests

Without ENGINE_TEST_BINARY the count of checks is skipped: it takes a build.
"""

import os
import pathlib
import re
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def only(pattern, text):
    found = re.findall(pattern, text)
    assert len(found) == 1, f"{pattern!r} appears {len(found)} times"
    return found[0]


class PublishedFacts(unittest.TestCase):
    def test_version(self):
        self.assertEqual(only(r"The version is `([\d.]+)`", read("README.md")),
                         only(r"project\(cpp_ai_engine VERSION ([\d.]+)", read("CMakeLists.txt")))

    @unittest.skipUnless("ENGINE_TEST_BINARY" in os.environ, "ENGINE_TEST_BINARY is not set")
    def test_number_of_checks(self):
        out = subprocess.run([os.environ["ENGINE_TEST_BINARY"]], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout[-2000:])
        checks = only(r"ALL TESTS PASSED \((\d+) checks\)", out.stdout)
        english, spanish = read("README.md"), read("README.es.md")
        self.assertEqual(only(r"badge/tests-(\d+)%20checks", english), checks)
        self.assertEqual(only(r"(\d+) checks over", english), checks)
        self.assertEqual(only(r"\*\*(\d+) comprobaciones\*\*", spanish), checks)


if __name__ == "__main__":
    unittest.main()
