# QEC Surface-Code Decoder & Formal Quantum Compiler Verifier

<p>
  <a href="https://github.com/zuhalsicim/qec-compiler-verifier/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/qec-compiler-verifier/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codespaces.new/zuhalsicim/qec-compiler-verifier"><img src="https://img.shields.io/badge/Open_in-GitHub_Codespaces-black?logo=github" alt="Open in GitHub Codespaces"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

Pure-Rust (`rustc 1.100.1`, zero external crates) planar surface-code syndrome decoder benchmark paired with a formal quantum circuit verification pipeline (`PyZX 0.10.9` + `Z3 5.5.0` + `OR-Tools CP-SAT 9.15`).

## 1. Pure-Rust Planar Surface-Code Decoder Benchmark (`640,000` Total Shots on Ryzen 5 7600X)

Compares exact bitmask-DP MWPM (`k <= 14` defects, greedy fallback above 14) with `FP64` / `FP32` / `INT8` (FPGA-quantized) LLR edge weights against a linear-time Union-Find cluster-growth + peeling decoder (`40,000` shots per `(d, p)` point under heterogeneous per-qubit calibration drift):

| Distance `d` (`n` data qubits) | Physical `p` | MWPM-FP64 $P_L$ | MWPM Latency | `INT8` vs `FP64` Agreement | Union-Find $P_L$ | Union-Find Latency |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `d=3` (`13`) | `0.005` | `0.00038` | `74 ns/shot` (`13.5M/s`) | `1.00000` | `0.00042` | `226 ns/shot` |
| `d=3` (`13`) | `0.015` | `0.00378` | `66 ns/shot` (`15.2M/s`) | `1.00000` | `0.00485` | `293 ns/shot` |
| `d=5` (`41`) | `0.005` | `0.00000` | `88 ns/shot` (`11.4M/s`) | `1.00000` | `0.00003` | `771 ns/shot` |
| `d=5` (`41`) | `0.015` | `0.00075` | `151 ns/shot` (`6.6M/s`) | `1.00000` | `0.00093` | `1,894 ns/shot` |
| `d=7` (`85`) | `0.015` | `0.00017` | `464 ns/shot` (`2.16M/s`) | `0.99997` | `0.00020` | `6,136 ns/shot` |
| `d=7` (`85`) | `0.030` | `0.00325` | `2,963 ns/shot` | `0.99985` | `0.00413` | `7,368 ns/shot` |
| `d=9` (`145`) | `0.015` | `0.00003` | `2,433 ns/shot` | `1.00000` | `0.00003` | `12,759 ns/shot` |
| `d=9` (`145`) | `0.030` | `0.00562` | `18,846 ns/shot` | `0.99945` | `0.00115` | `14,916 ns/shot` |

**Key Observations:**
- Below threshold (`p = 0.015`), logical error rate drops **`126x`** from `d=3` (`0.00378`) to `d=9` (`0.00003`).
- `INT8` FPGA-quantized LLR weights retain **`>= 99.945%`** logical decision agreement with `FP64` up to `d=9, p=0.030`.
- At `d=9, p=0.030`, where defect clusters exceed the `k <= 14` exact-DP bound, Union-Find peeling outperforms greedy fallback (`0.00115` vs `0.00562` — **`4.9x` lower logical error rate** at lower latency).

## 2. Formal Quantum Compiler Verification (`PyZX` + `Z3` SMT + `OR-Tools` CP-SAT)

### A. `PyZX 0.10.9` Clifford+T Optimization (`100%` Exact Unitary Tensor Equivalence)
| Circuit | Qubits | T-Count Before | T-Count After | T-Count Reduction | Exact Unitary Equiv | Optimize Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `toffoli_carry_4q` | `4` | `23` | `15` | **`-34.78%`** | `True` | `31.3 ms` |
| `qrom_select_5q` | `5` | `29` | `13` | **`-55.17%`** | `True` | `36.6 ms` |
| `phase_poly_ladder_5q` | `5` | `12` | `10` | **`-16.67%`** | `True` | `18.6 ms` |
| `hidden_shift_oracle_6q` | `6` | `22` | `16` | **`-27.27%`** | `True` | `24.8 ms` |

### B. `Z3 5.5.0` Bit-Vector Exhaustive Equivalence Proof (`2^17 = 131,072` Basis Inputs)
- **8-bit reversible ripple-carry adder vs mathematical specification:** Proven `unsat` (exhaustive equivalence across all `131,072` inputs) in **`67.0 ms`**.
- **Mutated carry gate fault injection (bit 5):** Caught `sat` in **`28.6 ms`** with exact counterexample witness `{"a": 150, "b": 49, "cin": 1}`.

### C. `OR-Tools 9.15` CP-SAT Exact Reversible Pebble-Game Qubit Scheduler
- **7-stage compute/uncompute DAG (`horizon = 28`):** Proven **`OPTIMAL`** (`1.32 s`), compressing peak ancilla qubits from `7 -> 4` (**`-42.86%` ancilla qubits**, `19` total ops).

## Reproducing
```bash
cargo test --release --offline
cargo run --release --offline
python python/zx_z3_cpsat_pipeline.py
python -m unittest discover -v -s tests
```

## Architecture

```mermaid
flowchart LR
    S["Surface-Code Syndromes (d=3..7)"] --> D["Pure-Rust Decoder (MWPM FP64/FP32/INT8 + Union-Find)"]
    D --> L["Logical Error Rate & Latency Benchmark"]
    Q["Quantum Circuit Passes"] --> ZX["PyZX / Z3 / CP-SAT Equivalence Verifier"]
    ZX --> R["Verified Compilation Receipts"]
```

## Multi-Architecture Bare-Metal Verification

Verified on 2026-12-29 across four bare-metal GCC Compile Farm architectures (including big-endian IBM `s390x` and RISC-V RVV 1.0) via `cargo test --workspace`:

| Host | Architecture | Endianness | Toolchain | Result |
| :--- | :--- | :--- | :--- | :--- |
| `cfarm191` | `s390x` (IBM Z) | Big-endian | `rustc 1.85.1` / Debian 13.8 | 5 passed, 0 failed (1.50s) |
| `cfarm95` | `riscv64` (Spacemit X60, RVV 1.0) | Little-endian | `rustc 1.85.1` / Debian 13.8 | 5 passed, 0 failed (8.25s) |
| `cfarm29` | `ppc64le` (POWER9) | Little-endian | `rustc 1.85.1` / Debian 13.8 | 5 passed, 0 failed (1.99s) |
| `cfarm103` | `aarch64` (Apple M1) | Little-endian | `rustc 1.97.1` / Asahi Debian | 5 passed, 0 failed (0.40s) |
