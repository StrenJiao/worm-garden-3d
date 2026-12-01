"""Automated tests for Worm's Garden Adventure 3D.

The tests live inside the game file (``selftest()``) so the submission can stay a
single source file; this wrapper simply runs them from the tests folder.

    python tests/test_renderer.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import worm_garden_3d as game


def main():
    ok = game.selftest()
    print("ALL TESTS PASSED" if ok else "TESTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
