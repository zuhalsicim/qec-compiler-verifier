"""Unit tests for the PyZX + Z3 SMT + OR-Tools CP-SAT quantum compiler pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import zx_z3_cpsat_pipeline as pipe  # noqa: E402


class TestQuantumCompilerVerifier(unittest.TestCase):
    def test_pyzx_passes_preserve_unitary_and_reduce_t_count(self):
        rows = pipe.run_pyzx_optimization_suite()
        self.assertEqual(len(rows), 4)
        total_before = sum(r["t_count_before"] for r in rows)
        total_after = sum(r["t_count_after"] for r in rows)
        for row in rows:
            self.assertTrue(row["unitary_exact_equiv"], f"Unitary mismatch on {row['circuit']}")
            self.assertLessEqual(row["t_count_after"], row["t_count_before"])
        self.assertLess(total_after, total_before)

    def test_z3_exhaustive_proof_and_bug_witness(self):
        res = pipe.run_z3_exhaustive_equivalence_proofs()
        self.assertTrue(res["valid_pass_proven_exhaustive"])
        self.assertEqual(res["valid_pass_status"], "unsat")
        self.assertTrue(res["mutated_bug_caught"])
        self.assertIsNotNone(res["counterexample_witness"])

    def test_cpsat_pebbling_reduces_ancillas(self):
        res = pipe.run_cpsat_reversible_pebbling(n_stages=7, horizon=28)
        self.assertEqual(res["solver_status"], "OPTIMAL")
        self.assertLess(res["optimal_peak_ancillas"], res["naive_peak_ancillas"])
        self.assertLessEqual(res["optimal_peak_ancillas"], 4)


if __name__ == "__main__":
    unittest.main()
