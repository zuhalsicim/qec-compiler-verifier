"""Formal Quantum Compiler Pass Pipeline: PyZX Clifford+T + Z3 SMT + OR-Tools CP-SAT.

Demonstrates three real formal compiler techniques:
  1. PyZX ZX-calculus T-count reduction + exact unitary tensor verification.
  2. Z3 BitVec exhaustive equivalence proof over all 2^17 inputs (and mutated bug witness).
  3. OR-Tools CP-SAT exact minimum-ancilla reversible pebble-game scheduling.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pyzx as zx
import z3
from ortools.sat.python import cp_model


def _build_pyzx_benchmarks() -> list[tuple[str, zx.Circuit]]:
    # 1. 4-qubit double-Toffoli carry-step circuit
    c1 = zx.Circuit(4)
    c1.add_gate("TOF", 0, 1, 2)
    c1.add_gate("CNOT", 0, 1)
    c1.add_gate("TOF", 1, 2, 3)
    c1.add_gate("T", 2)
    c1.add_gate("CNOT", 2, 3)
    c1.add_gate("T", 3, adjoint=True)
    c1.add_gate("CNOT", 2, 3)
    c1.add_gate("TOF", 0, 1, 2)

    # 2. 5-qubit QROM-style multiplexed select block
    c2 = zx.Circuit(5)
    c2.add_gate("TOF", 0, 1, 3)
    c2.add_gate("CNOT", 3, 4)
    c2.add_gate("NOT", 1)
    c2.add_gate("TOF", 0, 1, 3)
    c2.add_gate("T", 4)
    c2.add_gate("TOF", 1, 2, 4)
    c2.add_gate("NOT", 1)
    c2.add_gate("TOF", 0, 1, 3)

    # 3. 5-qubit phase-polynomial gadget (redundant T/Tdg cancellations across CNOT ladders)
    c3 = zx.Circuit(5)
    for _ in range(2):
        c3.add_gate("CNOT", 0, 1)
        c3.add_gate("T", 1)
        c3.add_gate("CNOT", 1, 2)
        c3.add_gate("T", 2)
        c3.add_gate("CNOT", 2, 3)
        c3.add_gate("T", 3, adjoint=True)
        c3.add_gate("CNOT", 3, 4)
        c3.add_gate("T", 4)
        c3.add_gate("CNOT", 2, 3)
        c3.add_gate("T", 3)
        c3.add_gate("CNOT", 0, 2)
        c3.add_gate("T", 2, adjoint=True)

    # 4. 6-qubit hidden-shift Clifford+T oracle
    c4 = zx.Circuit(6)
    for q in range(6):
        c4.add_gate("HAD", q)
    c4.add_gate("TOF", 0, 1, 2)
    c4.add_gate("TOF", 3, 4, 5)
    c4.add_gate("CNOT", 2, 3)
    c4.add_gate("T", 3)
    c4.add_gate("CNOT", 2, 3)
    c4.add_gate("TOF", 0, 1, 2)
    for q in range(6):
        c4.add_gate("HAD", q)

    return [
        ("toffoli_carry_4q", c1.to_basic_gates()),
        ("qrom_select_5q", c2.to_basic_gates()),
        ("phase_poly_ladder_5q", c3.to_basic_gates()),
        ("hidden_shift_oracle_6q", c4.to_basic_gates()),
    ]


def run_pyzx_optimization_suite() -> list[dict[str, Any]]:
    rows = []
    for name, circ in _build_pyzx_benchmarks():
        t_before = circ.tcount()
        twoq_before = circ.twoqubitcount()
        t0 = time.perf_counter()
        g = circ.to_graph()
        zx.full_reduce(g, quiet=True)
        opt = zx.extract_circuit(g.copy()).to_basic_gates()
        opt = zx.optimize.basic_optimization(opt).to_basic_gates()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        exact_equiv = bool(zx.compare_tensors(circ, opt))
        t_after = opt.tcount()
        twoq_after = opt.twoqubitcount()
        reduction_pct = round(100.0 * (t_before - t_after) / max(t_before, 1), 2)
        rows.append(
            {
                "circuit": name,
                "qubits": circ.qubits,
                "t_count_before": t_before,
                "t_count_after": t_after,
                "t_reduction_pct": reduction_pct,
                "twoq_before": twoq_before,
                "twoq_after": twoq_after,
                "unitary_exact_equiv": exact_equiv,
                "optimize_ms": round(dt_ms, 3),
            }
        )
    return rows


def run_z3_exhaustive_equivalence_proofs() -> dict[str, Any]:
    """Exhaustive Z3 BitVec proofs over all 2^17 = 131,072 inputs of an 8-bit reversible adder."""
    a = z3.BitVec("a", 8)
    b = z3.BitVec("b", 8)
    cin = z3.BitVec("cin", 1)

    def _ripple_gate_network(x: z3.BitVecRef, y: z3.BitVecRef, c0: z3.BitVecRef, inject_bug: bool = False):
        c = c0
        sum_bits = []
        for i in range(8):
            xi = z3.Extract(i, i, x)
            yi = z3.Extract(i, i, y)
            s_i = xi ^ yi ^ c
            # Majority carry gate: (xi & yi) ^ (c & (xi ^ yi))
            if inject_bug and i == 5:
                c_next = (xi & yi) | (c & xi)  # Missing (c & yi) term on bit 5
            else:
                c_next = (xi & yi) ^ (c & (xi ^ yi))
            sum_bits.append(s_i)
            c = c_next
        return z3.Concat(*reversed(sum_bits)), c

    # Spec: 9-bit unsigned sum ZeroExt(1, a) + ZeroExt(1, b) + ZeroExt(8, cin)
    spec_full = z3.ZeroExt(1, a) + z3.ZeroExt(1, b) + z3.ZeroExt(8, cin)
    spec_sum = z3.Extract(7, 0, spec_full)
    spec_cout = z3.Extract(8, 8, spec_full)

    # Proof 1: Correct gate-level reversible adder == mathematical spec across all 2^17 states
    t0 = time.perf_counter()
    gate_sum, gate_cout = _ripple_gate_network(a, b, cin, inject_bug=False)
    s_ok = z3.Solver()
    s_ok.add(z3.Or(gate_sum != spec_sum, gate_cout != spec_cout))
    res_ok = s_ok.check()
    dt_ok_ms = (time.perf_counter() - t0) * 1000.0

    # Proof 2: Mutated gate-level adder -> Z3 finds exact failing input counterexample
    t1 = time.perf_counter()
    bug_sum, bug_cout = _ripple_gate_network(a, b, cin, inject_bug=True)
    s_bug = z3.Solver()
    s_bug.add(z3.Or(bug_sum != spec_sum, bug_cout != spec_cout))
    res_bug = s_bug.check()
    dt_bug_ms = (time.perf_counter() - t1) * 1000.0
    witness = None
    if res_bug == z3.sat:
        m = s_bug.model()
        witness = {
            "a": m.evaluate(a).as_long(),
            "b": m.evaluate(b).as_long(),
            "cin": m.evaluate(cin).as_long(),
        }

    return {
        "input_space_size": 1 << 17,
        "valid_pass_status": str(res_ok),
        "valid_pass_proven_exhaustive": res_ok == z3.unsat,
        "valid_proof_ms": round(dt_ok_ms, 3),
        "mutated_bug_status": str(res_bug),
        "mutated_bug_caught": res_bug == z3.sat,
        "mutated_proof_ms": round(dt_bug_ms, 3),
        "counterexample_witness": witness,
    }


def run_cpsat_reversible_pebbling(n_stages: int = 7, horizon: int = 28) -> dict[str, Any]:
    """Solve exact minimum-ancilla reversible pebble game for an N-stage compute/uncompute DAG."""
    t0 = time.perf_counter()
    model = cp_model.CpModel()
    peb = [[model.NewBoolVar(f"p_{i}_{t}") for t in range(horizon + 1)] for i in range(n_stages)]
    peak = model.NewIntVar(1, n_stages, "peak_ancillas")

    # Initial: all 0
    for i in range(n_stages):
        model.Add(peb[i][0] == 0)

    # Final: target stage n_stages-1 holds output, all intermediate ancillas uncomputed to 0
    for i in range(n_stages - 1):
        model.Add(peb[i][horizon] == 0)
    model.Add(peb[n_stages - 1][horizon] == 1)

    # Peak ancilla tracking
    for t in range(horizon + 1):
        model.Add(sum(peb[i][t] for i in range(n_stages)) <= peak)

    # At most 1 compute/uncompute toggle per step; stage i > 0 requires predecessor i-1 pebbled
    toggle_vars = []
    for t in range(horizon):
        step_toggles = []
        for i in range(n_stages):
            chg = model.NewBoolVar(f"chg_{i}_{t}")
            model.Add(peb[i][t + 1] != peb[i][t]).OnlyEnforceIf(chg)
            model.Add(peb[i][t + 1] == peb[i][t]).OnlyEnforceIf(chg.Not())
            if i > 0:
                model.Add(peb[i - 1][t] == 1).OnlyEnforceIf(chg)
                model.Add(peb[i - 1][t + 1] == 1).OnlyEnforceIf(chg)
            step_toggles.append(chg)
        model.Add(sum(step_toggles) <= 1)
        toggle_vars.extend(step_toggles)

    # Lexicographic weight: minimize peak ancillas primarily, total gate toggles secondarily
    model.Minimize(peak * 1000 + sum(toggle_vars))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    status = solver.Solve(model)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    opt_peak = int(solver.Value(peak))
    total_toggles = int(sum(solver.Value(v) for v in toggle_vars))
    savings_pct = round(100.0 * (n_stages - opt_peak) / n_stages, 2)

    return {
        "n_stages": n_stages,
        "horizon_steps": horizon,
        "solver_status": solver.StatusName(status),
        "naive_peak_ancillas": n_stages,
        "optimal_peak_ancillas": opt_peak,
        "ancilla_reduction_pct": savings_pct,
        "total_compute_uncompute_ops": total_toggles,
        "solve_ms": round(dt_ms, 3),
    }


def run_all() -> dict[str, Any]:
    return {
        "versions": {
            "pyzx": zx.__version__,
            "z3": z3.get_version_string(),
        },
        "pyzx_clifford_t_passes": run_pyzx_optimization_suite(),
        "z3_exhaustive_equivalence": run_z3_exhaustive_equivalence_proofs(),
        "cpsat_reversible_pebbling": run_cpsat_reversible_pebbling(),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_path = root / "results" / "zx_z3_cpsat_compiler.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = run_all()
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
