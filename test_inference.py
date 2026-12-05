#!/usr/bin/env python3
"""Unit tests for PathStrata-Omni v3.0 standalone inference and checkpoint integrity."""
from pathlib import Path
import unittest

from pathstrata_infer import verify_checkpoints_and_smoke_test


class TestPathStrataInference(unittest.TestCase):
    def test_checkpoint_digests_and_inference(self) -> None:
        res = verify_checkpoints_and_smoke_test(Path(__file__).resolve().parent)
        self.assertEqual(res["status"], "verified")
        self.assertEqual(res["pathway_modules"], 16)
        self.assertEqual(res["regimen_groups"], 11)


if __name__ == "__main__":
    unittest.main()
