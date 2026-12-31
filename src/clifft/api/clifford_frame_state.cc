// Evolve a persistent Clifford frame by sampling or replaying parsed fragments.
#include "clifft/api/clifford_frame_state.h"

#include "clifft/circuit/gate_data.h"
#include "clifft/sampling/kernels.h"
#include "clifft/sampling/measurement_branch.h"
#include "clifft/sampling/pauli_preparation.h"
#include "clifft/util/config.h"
#include "clifft/util/numeric.h"

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>
#include <utility>

namespace clifft {

uint32_t CliffordFrameState::checked_size(uint32_t n) {
    if (n == 0 || n > kMaxTableauQubits)
        throw std::invalid_argument("expected 1 to " + std::to_string(kMaxTableauQubits) +
                                    " qubits");
    return n;
}

void CliffordFrameState::check_ready() const {
    if (quantum_.pending())
        throw std::runtime_error("incomplete activation; discard this state");
}

// Validate the entire fragment before mutation. Only rotation coefficients
// are static: each physical axis depends on all preceding outcomes.
std::vector<CliffordFrameState::Rotation> CliffordFrameState::prepare(
    const Circuit& circuit) const {
    check_ready();
    if (circuit.num_qubits > quantum_.frame.n)
        throw std::invalid_argument("circuit exceeds state width");
    std::vector<Rotation> rotations;
    size_t records = 0;
    for (const auto& node : circuit.nodes) {
        const auto gate = node.gate;
        switch (gate) {
            case Gate::M:
                ++records;
                [[fallthrough]];
            case Gate::H:
            case Gate::S:
            case Gate::S_DAG:
            case Gate::X:
            case Gate::Y:
            case Gate::Z:
            case Gate::CX:
            case Gate::CZ:
            case Gate::SWAP:
            case Gate::R:
                if (!node.args.empty())
                    throw std::invalid_argument("unexpected gate arguments");
                break;
            case Gate::T:
            case Gate::T_DAG:
            case Gate::R_X:
            case Gate::R_Y:
            case Gate::R_Z: {
                const bool fixed = gate == Gate::T || gate == Gate::T_DAG;
                if (node.args.size() != (fixed ? 0u : 1u))
                    throw std::invalid_argument(
                        std::string(gate_name(gate)) +
                        (fixed ? " takes no arguments" : " requires one angle in half-turns"));
                const double angle = fixed ? (gate == Gate::T ? 0.25 : -0.25)
                                           : canonicalize_rotation_angle(node.args[0]);
                rotations.push_back(
                    {sampling::prepare_promotion(angle), classify_clifford_rotation(angle)});
                break;
            }
            default:
                if (gate >= Gate::UNKNOWN)
                    throw std::invalid_argument("invalid gate ID");
                throw std::invalid_argument("CliffordFrameState does not support " +
                                            std::string(gate_name(gate)));
        }
        const bool pair = gate_arity(gate) == GateArity::PAIR;
        if (node.targets.size() != (pair ? 2u : 1u) || (pair && node.targets[0] == node.targets[1]))
            throw std::invalid_argument("invalid gate operands");
        for (auto target : node.targets) {
            if (target.is_rec() || target.is_inverted() || target.has_pauli() ||
                target.value() >= circuit.num_qubits)
                throw std::invalid_argument("expected a plain qubit within the circuit");
        }
    }
    if (records != circuit.num_measurements)
        throw std::invalid_argument("inconsistent measurement count");
    return rotations;
}

// Even an empty replay record must check resets for hidden random outcomes.
std::optional<CliffordFrameState::ReplayFailure> CliffordFrameState::execute(
    const Circuit& circuit, std::span<const Rotation> rotations, std::span<int> bits,
    std::optional<std::span<double>> probabilities) {
    size_t rotation = 0, record = 0;
    for (const auto& node : circuit.nodes) {
        const auto gate = node.gate;
        const auto q = node.targets[0].value();
        // Every non-Clifford unitary accepted by prepare is a single-qubit rotation.
        if (is_unitary(gate) && !is_clifford(gate)) {
            assert(rotation < rotations.size());
            const char basis = gate == Gate::R_X ? 'X' : gate == Gate::R_Y ? 'Y' : 'Z';
            quantum_.frame.axis(q, basis, axis_);
            quantum_.rotate(axis_.view(), rotations[rotation++]);
            if (quantum_.pending()) {
                const auto required = active_width() + 1;
                if (max_active_width_ && required > *max_active_width_)
                    throw std::invalid_argument(
                        "active width " + std::to_string(required) + " exceeds max_active_width " +
                        std::to_string(*max_active_width_) + " at circuit line " +
                        std::to_string(node.source_line));
                quantum_.state.ensure_capacity(required);
                quantum_.finish_activation();
            }
        } else if (gate == Gate::R || gate == Gate::M) {
            quantum_.frame.axis(q, 'Z', axis_);
            std::optional<bool> forced;
            if (probabilities) {
                const auto p = quantum_.populations(axis_.view());
                if (!is_finite_non_negative(p.zero) || !is_finite_non_negative(p.one) ||
                    !is_finite_robust(p.total()) || p.total() <= 0)
                    return ReplayFailure{ReplayFailure::InvalidPopulations, node.source_line,
                                         record};
                using Kind = sampling::MeasurementBranchKind;
                const auto kind = sampling::classify_measurement_branch(p).kind;
                if (gate == Gate::R) {
                    if (kind == Kind::Random)
                        return ReplayFailure{ReplayFailure::RandomReset, node.source_line, record};
                    forced = kind == Kind::DeterministicOne;
                } else {
                    forced = bits[record] != 0;
                    if (kind != Kind::Random && *forced != (kind == Kind::DeterministicOne))
                        return ReplayFailure{ReplayFailure::Unreachable, node.source_line, record};
                    (*probabilities)[record] = p.one / p.total();
                }
            }
            const bool outcome = quantum_.measure(axis_.view(), rng_, forced);
            if (gate == Gate::M)
                bits[record++] = outcome;
            else if (outcome)
                quantum_.frame.physical(Gate::X, q, 0, {});
        } else {
            // All Clifford gates accepted by prepare have direct frame actions.
            const auto b = node.targets.size() == 2 ? node.targets[1].value() : 0;
            quantum_.frame.physical(gate, q, b, {});
        }
    }
    assert(rotation == rotations.size());
    return std::nullopt;
}

CliffordFrameState::CliffordFrameState(uint32_t n, std::optional<uint64_t> seed,
                                       std::optional<uint32_t> max_active_width)
    : quantum_(checked_size(n)),
      axis_(n),
      observable_(n),
      max_active_width_(max_active_width),
      rng_(seed.value_or(0)) {
    if (!seed)
        rng_.seed_from_entropy();
}

double CliffordFrameState::norm_squared() const {
    check_ready();
    // Keep summation error small enough to distinguish it from norm drift.
    long double norm = 0;
    for (double x : quantum_.state.real())
        norm += x * x;
    for (double x : quantum_.state.imag())
        norm += x * x;
    return static_cast<double>(norm);
}

CliffordFrameState CliffordFrameState::copy(std::optional<uint64_t> seed) const {
    check_ready();
    CliffordFrameState result(quantum_.frame.n, seed, max_active_width_);
    auto& dest = result.quantum_;
    dest.frame.copy_tableau(quantum_.frame);
    dest.state.ensure_capacity(active_width());
    dest.state.set_active_width(active_width());
    std::ranges::copy(quantum_.state.real(), dest.state.real().begin());
    std::ranges::copy(quantum_.state.imag(), dest.state.imag().begin());
    dest.peak = quantum_.peak;
    return result;
}

std::vector<int> CliffordFrameState::apply(const Circuit& circuit) {
    const auto rotations = prepare(circuit);
    std::vector<int> bits(circuit.num_measurements);
    execute(circuit, rotations, bits);
    return bits;
}

std::vector<double> CliffordFrameState::replay(const Circuit& circuit, std::vector<int> bits) {
    const auto rotations = prepare(circuit);
    if (bits.size() != circuit.num_measurements ||
        std::ranges::any_of(bits, [](int b) { return b != 0 && b != 1; }))
        throw std::invalid_argument("expected one binary outcome per measurement");
    auto trial = copy(0);
    std::vector<double> probabilities(bits.size());
    if (auto failure = trial.execute(circuit, rotations, bits, probabilities)) {
        const auto line = " at circuit line " + std::to_string(failure->line);
        if (failure->kind == ReplayFailure::InvalidPopulations)
            throw std::runtime_error("invalid measurement populations" + line);
        if (failure->kind == ReplayFailure::RandomReset)
            throw std::invalid_argument("replay requires a deterministic reset" + line +
                                        "; measure the qubit explicitly before resetting it");
        throw std::invalid_argument("unreachable outcome " + std::to_string(bits[failure->record]) +
                                    " at bit " + std::to_string(failure->record) + line);
    }
    quantum_ = std::move(trial.quantum_);
    return probabilities;
}

double CliffordFrameState::expectation_value(std::string_view label) {
    check_ready();
    const auto n = quantum_.frame.n;
    const bool negative = label.starts_with('-');
    if (negative || label.starts_with('+'))
        label.remove_prefix(1);
    if (label.size() != n || label.find_first_not_of("IXYZ") != std::string_view::npos)
        throw std::invalid_argument("expected one I, X, Y or Z per qubit");
    for (uint32_t q = 0; q < n; ++q) {
        const char c = label[n - 1 - q];
        observable_.set_pauli(q, c == 'X' || c == 'Y', c == 'Z' || c == 'Y');
    }
    // map includes the intrinsic i of each Y factor.
    quantum_.frame.map(observable_.x(), observable_.z(), axis_);
    const auto axis = axis_.view();
    if (quantum_.dormant_x(axis))
        return 0.0;
    const auto active = quantum_.active(axis);
    const double value = sampling::expectation_value(
        quantum_.state, sampling::prepare_pauli_unchecked(active, active_width()));
    if (!is_finite_robust(value))
        throw std::runtime_error("invalid Pauli expectation value");
    return negative != axis.sign() ? -value : value;
}

}  // namespace clifft
