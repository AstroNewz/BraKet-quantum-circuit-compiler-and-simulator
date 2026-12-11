<div align="center">

# ⟨ Bra | Ket ⟩

**A small, transparent quantum circuit compiler and state-vector simulator built from scratch in Python.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-197%20passed-2ea44f?logo=pytest&logoColor=white)](#testing-with-pytest)
[![Native Gates](https://img.shields.io/badge/native%20ISA-%7BRZ%2C%20X90%2C%20CNOT%7D-8A2BE2)](#architecture)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

---

**BraKet** parses a human-readable quantum circuit language (`.bkt`), runs it through a multi-stage compiler pipeline—optimization, linear nearest-neighbor hardware routing, and native-gate decomposition—and executes the resulting circuit on a general $2^n$ state-vector simulator.

## Highlights

- **Transparent compiler pipeline**: Lexer → Parser → Optimizer → Hardware Router → Native-Gate Decomposer → State-Vector Simulator, each in its own standalone module under [`braket/`](braket/).
- **Located compiler diagnostics**: Helpful syntax and semantic errors with line/column carets (e.g., `line 2, col 1: unknown gate 'FOO'`).
- **General state-vector simulator**: Applies arbitrary single- and two-qubit gates via tensor reshaping (`numpy`), supporting any qubit count without hard-coded special cases.
- **Fixpoint peephole optimizer**: Cancels self-inverse gates and adjoint pairs across commuting operations, drops `ID` gates, and merges adjacent rotations.
- **Hardware-aware routing & decomposition**: Routes two-qubit gates onto a linear nearest-neighbor chain via `SWAP` insertion and decomposes all gates into `{RZ, X90, CNOT}`.
- **Decorated ASCII CLI**: Renders pre- and post-compilation circuit diagrams, stage-by-stage IR, state-vector amplitudes, measurement histograms, and an automated equivalence self-check.
- **Verified by 197 tests**: Analytical state-vector checks, semantics-preservation proofs across every compiler stage, and an optional cross-check against Qiskit.

---

## Architecture

BraKet separates every compilation and simulation phase into an isolated module with explicit data structures (`Token`, `Circuit`, `Gate`, `Measure`, `RoutingResult`, `StateVector`):

```mermaid
flowchart TD
    A["Source Text (.bkt)"] -->|"lexer.py<br/>tokenize & track line/col"| B["Token Stream"]
    B -->|"parser.py<br/>validate & build AST"| C["Circuit AST"]
    C -->|"optimizer.py<br/>peephole fixpoint pass"| D["Optimized Circuit"]
    D -->|"mapper.py<br/>linear nearest-neighbor SWAP routing"| E["Routed Circuit"]
    E -->|"decomposer.py<br/>lower to native ISA"| F["Native Circuit {RZ, X90, CNOT}"]
    F -->|"simulator.py<br/>2^n tensor state-vector evolution"| G["State Vector & Shot Histogram"]
    F -->|"render.py / cli.py"| H["ASCII Circuit Diagrams & Report"]
```

### Module Breakdown

| Module | Responsibility |
| :--- | :--- |
| [`braket/lexer.py`](braket/lexer.py) & [`tokens.py`](braket/tokens.py) | Lexical analysis with source-location tracking |
| [`braket/parser.py`](braket/parser.py) & [`ast_nodes.py`](braket/ast_nodes.py) | Recursive-descent parser building `Circuit`, `Gate`, and `Measure` nodes |
| [`braket/errors.py`](braket/errors.py) | Formatted compiler errors with source-line carets |
| [`braket/optimizer.py`](braket/optimizer.py) | Fixpoint peephole optimizer (cancellations, adjoints, rotation merging) |
| [`braket/mapper.py`](braket/mapper.py) | Linear nearest-neighbor qubit router with `SWAP` insertion |
| [`braket/decomposer.py`](braket/decomposer.py) | Gate decomposition into the native `{RZ, X90, CNOT}` basis |
| [`braket/gates.py`](braket/gates.py) | Unitary matrix definitions for all supported gates |
| [`braket/simulator.py`](braket/simulator.py) | Tensor-reshaping state-vector simulator and shot sampler |
| [`braket/render.py`](braket/render.py) & [`cli.py`](braket/cli.py) | ASCII circuit drawer, histogram plotter, and CLI entrypoint |

---

## Gate-Count Reduction Metrics

The optimization pass ([`braket/optimizer.py`](braket/optimizer.py)) runs to a fixpoint over the circuit IR while respecting measurement barriers (`MEASURE`) and commuting past gates on disjoint qubits:

- **Identity removal**: Drops `ID` gates immediately.
- **Self-inverse cancellation**: Cancels adjacent `H`, `X`, `Y`, `Z`, `CNOT`, `SWAP`, `CZ`, and `CY` pairs on the same qubits.
- **Adjoint-pair cancellation**: Cancels `S`/`SDG`, `T`/`TDG`, and `SX`/`SXDG` pairs.
- **Rotation merging**: Combines adjacent `RX(θ)`, `RY(θ)`, `RZ(θ)`, and `P(θ)` gates on the same qubit by summing angles, dropping the pair when the net angle is a multiple of $2\pi$.

Measured gate counts across representative circuits and the bundled examples:

| Benchmark Circuit | Unoptimized Gates | Optimized Gates | Gate Reduction | Native `{RZ, X90, CNOT}` Gates |
| :--- | :---: | :---: | :---: | :---: |
| Redundant `H`/`X`/`CNOT` + `RZ` merge | 8 | 1 | **-87.5%** | 1 |
| Inverse pairs (`S`/`SDG`, `T`/`TDG`, `RX`) + `ID` | 10 | 1 | **-90.0%** | 2 |
| [`examples/bell_state.bkt`](examples/bell_state.bkt) | 2 | 2 | 0.0% *(optimal)* | 4 |
| [`examples/ghz_state.bkt`](examples/ghz_state.bkt) | 3 | 3 | 0.0% *(optimal)* | 5 |
| [`examples/interference.bkt`](examples/interference.bkt) | 3 | 3 | 0.0% *(optimal)* | 7 |

<details>
<summary>Reproduce these metrics locally</summary>

```python
from braket.ast_nodes import Gate
from braket.decomposer import decompose
from braket.mapper import route
from braket.optimizer import optimize
from braket.parser import parse

src = """
qubits 2
H q0
H q0
X q1
RZ(0.5) q0
RZ(1.0) q0
CNOT q0 q1
CNOT q0 q1
X q1
MEASURE q0
MEASURE q1
"""

c = parse(src)
opt = optimize(c)
native = decompose(route(opt).circuit)
count = lambda circ: sum(1 for i in circ.instructions if isinstance(i, Gate))
print(f"before={count(c)}, optimized={count(opt)}, native={count(native)}")
```

</details>

---

## The Circuit Language (`.bkt`)

```text
# comments start with '#'
qubits 2          # declare the register size

H q0              # single-qubit gate
CNOT q0 q1        # two-qubit gate
RZ(1.5708) q0     # parametrized rotation, angle in radians
MEASURE q0        # mark a qubit to sample at the end
MEASURE q1
```

### Supported Gates

| Kind | Gates |
| :--- | :--- |
| Single-qubit, non-parametrized | `H` `X` `Y` `Z` `S` `SDG` `T` `TDG` `SX` `SXDG` `ID` |
| Single-qubit, parametrized (radians) | `RX(θ)` `RY(θ)` `RZ(θ)` `P(θ)` |
| Two-qubit | `CNOT` (alias `CX`) `CZ` `CY` `SWAP` |
| Measurement | `MEASURE qN` |

`SDG`/`TDG`/`SXDG` are the adjoints of `S`/`T`/`SX`; `P(θ)` is the phase gate $\text{diag}(1, e^{i\theta})$. Every gate lowers to `{RZ, X90, CNOT}`.

---

## Installation & Quickstart

Requires **Python 3.11+** and `numpy`.

```bash
git clone https://github.com/AstroNewz/BraKet-quantum-circuit-compiler-and-simulator.git
cd BraKet-quantum-circuit-compiler-and-simulator

pip install -e ".[dev]"          # installs BraKet + pytest
pip install -e ".[validation]"   # optional: installs Qiskit for cross-check tests
```

### Running Circuits

```bash
braket run examples/bell_state.bkt --shots 1000 --seed 42
# or without installing the console script:
python -m braket.cli run examples/bell_state.bkt --shots 1000 --seed 42
```

Useful CLI flags:
- `--shots N` — number of measurement samples to draw
- `--seed S` — deterministic RNG seed for reproducible histograms
- `--no-optimize` / `--no-map` / `--no-decompose` — toggle individual compiler passes to inspect their effect

<details>
<summary>Sample CLI output (<code>examples/bell_state.bkt</code>)</summary>

```text
+-[ Circuit diagram (as written) ]-+
| q0: -[H]--@--[M]-----            |
|           |                      |
| q1: -----(+)-----[M]-            |
+----------------------------------+

+-[ Native circuit  {RZ, X90, CNOT} ]-+
| RZ(1.5708) q0                       |
| X90 q0                              |
| RZ(1.5708) q0                       |
| CNOT q0 q1                          |
| MEASURE q0                          |
| MEASURE q1                          |
+-------------------------------------+

+-[ Compiled circuit diagram ]------+
| q0: -[RZ]-[X90]-[RZ]--@--[M]----- |
|                       |           |
| q1: -----------------(+)-----[M]- |
+-----------------------------------+

+-[ Sampled measurements (1000 shots; qubits q0, q1) ]-----+
| 00  ######################################## 503 (50.3%) |
| 11  ######################################## 497 (49.7%) |
+----------------------------------------------------------+

+-[ Pipeline self-check ]--------------------------+
| compiled circuit matches original statistics: OK |
+--------------------------------------------------+
```

</details>

---

## Testing with `pytest`

Install dev dependencies (`pip install -e ".[dev]"`) and run the test suite from the repository root:

```bash
# Run the full test suite (197 tests)
pytest

# Verbose output with per-test names
pytest -v

# Run tests for a specific compiler stage
pytest tests/test_optimizer.py
pytest tests/test_mapper.py
pytest tests/test_decomposer.py
pytest tests/test_simulator.py
```

### Optional Qiskit Cross-Check

[`tests/test_qiskit_crosscheck.py`](tests/test_qiskit_crosscheck.py) compares BraKet's state-vector probabilities (including after full optimization, routing, and `{RZ, X90, CNOT}` decomposition) against Qiskit's `Statevector`. It skips automatically when `qiskit` is not installed; to enable it:

```bash
pip install -e ".[validation]"
pytest tests/test_qiskit_crosscheck.py -v
```

---

## Project Status

| Milestone | Scope | Status |
| :---: | :--- | :---: |
| **M0** | Project scaffold, tooling, module layout | Done |
| **M1** | Lexer + parser with located error reporting | Done |
| **M2** | Tensor-reshaping state-vector simulator | Done |
| **M3** | Fixpoint peephole optimization pass | Done |
| **M4** | Linear nearest-neighbor qubit routing (`SWAP` insertion) | Done |
| **M5** | Native gate decomposition (`{RZ, X90, CNOT}`) | Done |
| **M6** | Optional Qiskit cross-check suite | Done |
| **M7** | Decorated ASCII CLI & example circuits | Done |

---

## License

Released under the [MIT License](LICENSE).
