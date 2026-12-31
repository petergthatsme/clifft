#pragma once

#include "clifft/circuit/circuit.h"
#include "clifft/noncomp/online_state.h"
#include "clifft/tableau/pauli_string.h"
#include "clifft/util/xoshiro.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace clifft {

// One trajectory, suspended between parsed circuit fragments. The quantum
// state and the measurement stream have separate lifetimes when branching.
class CliffordFrameState {
  public:
    explicit CliffordFrameState(uint32_t n, std::optional<uint64_t> seed = std::nullopt,
                                std::optional<uint32_t> max_active_width = std::nullopt);

    // Return explicit measurement bits in execution order. If activation
    // exceeds the width limit, discard the partially evolved state.
    std::vector<int> apply(const Circuit& circuit);

    // Follow the supplied bits and return each conditional probability of one.
    // Resets must be deterministic. Failure leaves the original state intact.
    std::vector<double> replay(const Circuit& circuit, std::vector<int> bits);

    // Start an independent measurement stream from the same quantum state.
    [[nodiscard]] CliffordFrameState copy(std::optional<uint64_t> seed = std::nullopt) const;

    // Signed Pauli label with qubit zero on the right.
    [[nodiscard]] double expectation_value(std::string_view label);
    [[nodiscard]] uint32_t active_width() const { return quantum_.state.active_width(); }
    [[nodiscard]] uint32_t peak_active_width() const { return quantum_.peak; }
    [[nodiscard]] double norm_squared() const;

  private:
    using Gate = GateType;
    using Rotation = noncomp_detail::OnlineRotation;
    noncomp_detail::OnlineState quantum_;
    PauliString axis_;
    PauliString observable_;
    std::optional<uint32_t> max_active_width_;
    Xoshiro256PlusPlus rng_;

    struct ReplayFailure {
        enum Kind { InvalidPopulations, RandomReset, Unreachable } kind;
        uint32_t line;
        size_t record;
    };

    static uint32_t checked_size(uint32_t n);
    void check_ready() const;
    std::vector<Rotation> prepare(const Circuit& circuit) const;
    std::optional<ReplayFailure> execute(const Circuit& circuit,
                                         std::span<const Rotation> rotations, std::span<int> bits,
                                         std::optional<std::span<double>> probabilities = {});
};

}  // namespace clifft
