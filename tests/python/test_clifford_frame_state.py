"""Evolution, projection, and branching of a single Clifford frame."""

import math
from itertools import product

import pytest
from qiskit.quantum_info import Pauli, Statevector
from utils_qiskit import qiskit_statevector, stim_to_qiskit_noiseless

import clifft
from clifft.experimental import CliffordFrameState


def test_sequential_fragments_and_branch_reset() -> None:
    state = CliffordFrameState(2, seed=10)
    assert state.apply(clifft.parse("")) == []
    assert state.apply(clifft.parse("H 0\nR_Z(0.125) 0")) == []
    state.apply(clifft.parse("CX 0 1"))
    branch = state.copy(seed=11)
    bits = branch.apply(clifft.parse("M 1 0\nR 1"))
    assert bits[0] == bits[1]
    assert branch.expectation_value("ZI") == 1
    assert branch.expectation_value("IZ") == (-1) ** bits[0]
    assert branch.active_width == 0
    assert branch.peak_active_width == state.active_width == 1
    assert state.expectation_value("-XX") == pytest.approx(-math.cos(math.pi / 8))
    assert state.expectation_value("+XY") == pytest.approx(math.sin(math.pi / 8))
    assert state.norm_squared == pytest.approx(1)


def test_small_pauli_expectation() -> None:
    # The two measurement probabilities agree to nine decimal places.
    state = CliffordFrameState(6)
    state.apply(clifft.parse("H 0 1 2 3 4 5\nR_Z(0.01) 0 1 2 3 4 5"))
    expected = math.sin(0.01 * math.pi) ** 6
    assert state.expectation_value("YYYYYY") == pytest.approx(expected, rel=1e-11, abs=0)


def test_mixed_rotations_and_cliffords_match_aer() -> None:
    text = "R_X(0.31) 0\nR_Y(-0.17) 1\nT 0\nCZ 0 1\nS_DAG 0\nT_DAG 1\nR_Y(0.23) 0"
    circuit = stim_to_qiskit_noiseless(text)
    circuit.swap(0, 1)
    reference = Statevector(qiskit_statevector(circuit))
    state = CliffordFrameState(2)
    state.apply(clifft.parse(text + "\nSWAP 0 1"))
    for pair in product("IXYZ", repeat=2):
        label = "-" + "".join(pair)
        expected = reference.expectation_value(Pauli(label)).real
        assert state.expectation_value(label) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("bit", [0, 1])
def test_replay_cliffords_across_words(bit: int) -> None:
    state = CliffordFrameState(65, max_active_width=0)
    state.apply(clifft.parse("H 0 64\nS_DAG 0\nCZ 0 64\nSWAP 0 64"))
    # Measuring qubit 0 leaves qubit 64 in the -Y or +Y eigenstate.
    branch = state.copy()
    readout = clifft.parse("M 0\nR 0\nS 64\nH 64\nM 64")
    assert branch.replay(readout, [bit, bit]) == [0.5, float(bit)]
    assert branch.apply(clifft.parse("M 0 64")) == [0, bit]
    assert state.expectation_value("Y" + "I" * 63 + "Z") == -1


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
@pytest.mark.parametrize("base", [0.25, 0.5])
@pytest.mark.parametrize(("offset", "snaps"), [(5e-13, True), (2e-12, False)])
def test_rotation_tolerance(axis: str, base: float, offset: float, snaps: bool) -> None:
    state = CliffordFrameState(1)
    if axis == "Z":
        state.apply(clifft.parse("H 0"))
    state.apply(clifft.parse(f"R_{axis}({base + offset}) 0"))
    angle = math.pi * (base if snaps else base + offset)
    observable = "X" if axis == "Z" else "Z"
    assert state.expectation_value(observable) == pytest.approx(math.cos(angle), abs=1e-14)
    assert state.active_width == int(base == 0.25 or not snaps)


def test_projections_and_rejected_record() -> None:
    state = CliffordFrameState(2, seed=0)
    state.apply(clifft.parse("H 1\nCX 1 0\nX 0"))
    measure = clifft.parse("M 1 0")
    with pytest.raises(ValueError):
        state.replay(measure, [1, 1])
    assert state.expectation_value("XX") == 1
    assert state.replay(measure, [1, 0]) == [0.5, 0.0]
    assert state.apply(measure) == [1, 0]


@pytest.mark.parametrize("bits", [[], [0], [1]])
def test_replay_rejects_hidden_random_reset(bits: list[int]) -> None:
    state = CliffordFrameState(2, seed=42)
    fragment = "H 0\nCX 0 1\nR 0"
    with pytest.raises(ValueError):
        state.replay(clifft.parse(fragment + ("\nM 1" if bits else "")), bits)
    assert state.expectation_value("IZ") == state.expectation_value("ZI") == 1
    draws = clifft.parse("REPEAT 32 {\nH 0\nM 0\n}")
    assert state.apply(draws) == CliffordFrameState(2, seed=42).apply(draws)


@pytest.mark.parametrize("bit", [0, 1])
def test_replay_explicit_measurement_before_reset(bit: int) -> None:
    state = CliffordFrameState(2, seed=42)
    circuit = clifft.parse("H 0\nCX 0 1\nM 0\nR 0\nM 1")
    assert state.replay(circuit, [bit, bit]) == [0.5, float(bit)]
    assert state.apply(clifft.parse("M 0 1")) == [0, bit]
    draws = clifft.parse("REPEAT 32 {\nH 0\nM 0\n}")
    assert state.apply(draws) == CliffordFrameState(2, seed=42).apply(draws)


def test_replay_active_reset_and_rare_outcome() -> None:
    state = CliffordFrameState(1, seed=7)
    state.apply(clifft.parse("H 0\nR_Z(0.000001) 0\nH 0"))
    with pytest.raises(ValueError):
        state.replay(clifft.parse("R 0"), [])
    p1 = state.replay(clifft.parse("M 0\nR 0"), [1])
    assert p1[0] == pytest.approx(math.sin(math.pi * 0.000001 / 2) ** 2, rel=1e-10, abs=0)
    assert state.expectation_value("Z") == 1


def test_replay_reset_with_numerical_dust() -> None:
    state = CliffordFrameState(1)
    # The zero branch has probability sin(pi * 1e-10 / 2)**2, below the dust threshold.
    state.apply(clifft.parse("H 0\nR_Z(1e-10) 0\nH 0\nX 0"))
    assert state.active_width == 1
    assert state.replay(clifft.parse("R 0"), []) == []
    assert state.active_width == 0
    assert state.expectation_value("Z") == 1


@pytest.mark.parametrize("bits", [[], [0, 1], [-1], [2]])
def test_replay_requires_one_bit_per_measurement(bits: list[int]) -> None:
    state = CliffordFrameState(1)
    with pytest.raises(ValueError):
        state.replay(clifft.parse("X 0\nM 0"), bits)
    assert state.expectation_value("Z") == 1


def test_copy_does_not_consume_live_randomness() -> None:
    draws = clifft.parse("REPEAT 64 {\nH 0\nM 0\n}")
    live = CliffordFrameState(1, seed=42)
    control = CliffordFrameState(1, seed=42)
    branch = live.copy(seed=13)
    branch_bits = branch.apply(draws)
    assert branch_bits == CliffordFrameState(1, seed=13).apply(draws)
    live.copy().apply(draws)
    assert live.apply(draws) == control.apply(draws) != branch_bits


@pytest.mark.parametrize(
    "suffix", ["CY 0 1", "T(0.1) 0", "M !0", "M(0.25) 0", "CX rec[-1] 1", "CZ 1 rec[-1]", "X 2"]
)
def test_reject_whole_fragment_before_applying_prefix(suffix: str) -> None:
    state = CliffordFrameState(2, seed=42)
    with pytest.raises(ValueError):
        state.apply(clifft.parse("X 0\nH 1\nM 1\n" + suffix))
    assert state.expectation_value("IZ") == state.expectation_value("ZI") == 1
    draws = clifft.parse("REPEAT 32 {\nH 0\nM 0\n}")
    assert state.apply(draws) == CliffordFrameState(2, seed=42).apply(draws)


@pytest.mark.parametrize("label", ["", "X", "-iXX", "XYZ", "XA", "--XX"])
def test_invalid_pauli(label: str) -> None:
    with pytest.raises(ValueError):
        CliffordFrameState(2).expectation_value(label)


@pytest.mark.parametrize("n", [18, 49, 63, 64, 65, 129])
def test_wide_frame_with_one_active_coordinate(n: int) -> None:
    state = CliffordFrameState(n, seed=1, max_active_width=1)
    last = n - 1
    state.apply(clifft.parse(f"H {last}\nR_Z(0.125) {last}\nCX {last} 0"))
    middle = "I" * (n - 2)
    assert state.active_width == state.peak_active_width == 1
    assert state.expectation_value(f"-Y{middle}X") == pytest.approx(-math.sin(math.pi / 8))
    assert state.expectation_value(f"-Y{middle}Y") == pytest.approx(math.cos(math.pi / 8))

    branch = state.copy(seed=2)
    a, b = branch.apply(clifft.parse(f"M {last} 0"))
    assert a == b
    assert branch.active_width == 0
    branch.apply(clifft.parse(f"X {last}"))
    assert branch.expectation_value(f"Z{middle}I") == (-1) ** (1 - a)
    assert branch.expectation_value(f"I{middle}Z") == (-1) ** b
    assert state.expectation_value(f"X{middle}X") == pytest.approx(math.cos(math.pi / 8))


def test_active_width_limit_on_branches_and_replay() -> None:
    state = CliffordFrameState(49, seed=1, max_active_width=1)
    state.apply(clifft.parse("H 48\nR_Z(0.25) 48"))
    grow = clifft.parse("H 0\nR_Z(0.25) 0")
    with pytest.raises(ValueError, match="max_active_width"):
        state.replay(grow, [])
    branch = state.copy(seed=2)
    with pytest.raises(ValueError, match="max_active_width"):
        branch.apply(grow)
    with pytest.raises(RuntimeError):
        branch.copy()
    state.apply(clifft.parse("M 48"))
    state.apply(grow)
    assert state.active_width == state.peak_active_width == 1


def test_zero_active_width_allows_clifford_operations() -> None:
    state = CliffordFrameState(49, max_active_width=0)
    state.apply(clifft.parse("H 48\nR_Z(0.5) 48"))
    assert state.peak_active_width == 0
    with pytest.raises(ValueError, match="max_active_width"):
        state.apply(clifft.parse("R_Z(0.125) 48"))


@pytest.mark.parametrize("n", [0, 65537])
def test_invalid_frame_size(n: int) -> None:
    with pytest.raises(ValueError):
        CliffordFrameState(n)
