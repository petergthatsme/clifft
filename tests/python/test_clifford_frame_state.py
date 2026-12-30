"""Evolution, projection, and branching of a single Clifford frame."""

import math

import pytest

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


def test_projections_and_rejected_record() -> None:
    state = CliffordFrameState(2, seed=0)
    state.apply(clifft.parse("H 1\nCX 1 0\nX 0"))
    measure = clifft.parse("M 1 0")
    with pytest.raises(ValueError):
        state._replay(measure, [1, 1])
    assert state.expectation_value("XX") == 1
    assert state._replay(measure, [1, 0]) == [0.5, 0.0]
    assert state.apply(measure) == [1, 0]


def test_copy_does_not_consume_live_randomness() -> None:
    draws = clifft.parse("REPEAT 64 {\nH 0\nM 0\n}")
    live = CliffordFrameState(1, seed=42)
    control = CliffordFrameState(1, seed=42)
    branch = live.copy(seed=13)
    branch_bits = branch.apply(draws)
    assert branch_bits == CliffordFrameState(1, seed=13).apply(draws)
    live.copy().apply(draws)
    assert live.apply(draws) == control.apply(draws) != branch_bits


@pytest.mark.parametrize("suffix", ["T 0", "M !0", "M(0.25) 0", "M 0\nCX rec[-1] 1", "X 2"])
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
