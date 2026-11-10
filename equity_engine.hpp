#ifndef EQUITY_ENGINE_HPP
#define EQUITY_ENGINE_HPP

#include "poker_types.hpp"
#include <array>
#include <map>
#include <string>
#include <vector>

namespace poker {

struct EquityResult {
    double win_prob = 0.0;
    double tie_prob = 0.0;
    double loss_prob = 0.0;
    double equity = 0.0; // E = P(W) + 0.5 * P(T)
    uint64_t total_evaluations = 0;
};

struct ComboGroupBreakdown {
    std::string rank_pair;       // e.g. "AA", "KK", "88", "K8", "A4", "64"
    std::string made_hand_desc;  // e.g. "One Pair (Overpair)", "Three of a Kind", "Straight"
    uint32_t winning_combos = 0; // Opponent combos in this group that beat Hero
    uint32_t tying_combos = 0;   // Opponent combos in this group that tie Hero
    uint32_t losing_combos = 0;  // Opponent combos in this group that lose to Hero
    double prior_weight_sum = 0.0;
};

struct BoardDominanceReport {
    uint32_t total_valid_opponent_combos = 0; // e.g. 990 on river
    uint32_t combos_beating_hero = 0;         // e.g. 122 for AK on K8532 rainbow
    uint32_t combos_tying_hero = 0;           // e.g. 6 for AK on K8532 rainbow
    uint32_t combos_losing_to_hero = 0;       // e.g. 862 for AK on K8532 rainbow
    double uniform_equity = 0.0;
    double weighted_equity = 0.0;
    uint32_t hero_score = 0;
    std::string hero_category_name;
    std::vector<ComboGroupBreakdown> beating_groups;
    std::vector<ComboGroupBreakdown> tying_groups;
};

class EquityEngine {
public:
    // Exact enumeration against a single specific opponent hand
    static EquityResult exact_heads_up(
        const std::array<Card, 2>& hero,
        const std::array<Card, 2>& villain,
        const std::vector<Card>& board
    );

    // Exact enumeration against a 1,326-combo probability distribution (range_weights)
    // On river/turn/flop, enumerates all valid opponent hands and remaining board cards.
    static EquityResult exact_vs_range(
        const std::array<Card, 2>& hero,
        const std::vector<Card>& board,
        const std::array<double, NUM_COMBOS>& range_weights
    );

    // Monte Carlo equity estimation against a 1,326-combo range distribution
    static EquityResult monte_carlo_vs_range(
        const std::array<Card, 2>& hero,
        const std::vector<Card>& board,
        const std::array<double, NUM_COMBOS>& range_weights,
        uint64_t num_trials = 50000,
        uint64_t seed = 42
    );

    // Exact combinatorial breakdown on a 5-card board (or current street) showing
    // every hand group that beats or ties Hero (verifies the 122/990 AK on K8532 analysis)
    static BoardDominanceReport analyze_river_dominance(
        const std::array<Card, 2>& hero,
        const std::vector<Card>& board,
        const std::array<double, NUM_COMBOS>& range_weights
    );
};

} // namespace poker

#endif // EQUITY_ENGINE_HPP