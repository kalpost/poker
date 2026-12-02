#ifndef DECISION_ENGINE_HPP
#define DECISION_ENGINE_HPP

#include "poker_types.hpp"
#include "equity_engine.hpp"
#include "bayesian_range.hpp"
#include <string>
#include <vector>
#include <map>

namespace poker {

enum class SPRZone : uint8_t {
    Low = 0,     // SPR <= 3.0 (Pot-committed / 3-bet & 4-bet pots)
    Medium = 1,  // 3.0 < SPR < 9.0 (Standard single-raised pots)
    High = 2     // SPR >= 9.0 (Deep-stack implied-odds pots)
};

inline std::string spr_zone_name(SPRZone z) {
    switch (z) {
        case SPRZone::Low:    return "Low SPR (<= 3: Pot-Committed)";
        case SPRZone::Medium: return "Medium SPR (3-9: Balanced)";
        case SPRZone::High:   return "High SPR (>= 9: Deep-Stack / Polarized)";
    }
    return "Unknown";
}

struct DecisionAnalysis {
    double pot_before_call = 0.0;     // Current pot including villain's bet (R_W)
    double call_cost = 0.0;           // Amount required for Hero to call (R_L)
    double sunk_investment = 0.0;     // Money Hero already committed earlier in the hand
    double proposed_raise_add = 0.0;  // Total amount Hero puts in if raising (capped at effective stack)
    double required_equity = 0.0;     // E_req = Call / (Pot + Call)

    // Stack-to-Pot Ratio (SPR) & Geometric Bet Sizing
    double effective_stack = 0.0;        // Min(hero_stack, villain_stack) remaining before Hero acts
    double spr = 0.0;                    // Effective Stack / Pot Before Call
    SPRZone spr_zone = SPRZone::Medium;  // Low, Medium, or High SPR regime
    double geometric_bet_fraction = 0.0; // Bet-to-pot fraction g to stack off evenly over n remaining streets
    double geometric_bet_size = 0.0;     // g * pot_before_call
    bool stack_committed = false;        // True if low SPR + equity exceeds commitment threshold

    EquityResult equity_vs_current_range;
    double equity_edge = 0.0;         // E_current - E_req

    double ev_fold = 0.0;             // Incremental EV of folding = 0.0
    double ev_call = 0.0;             // EV(Call) = P(W)*R_W + P(T)*((R_W - R_L)/2) - P(L)*R_L
    double ev_raise = 0.0;            // EV(Raise) incorporating Fold Equity & Continuing Range Equity
    double fold_equity = 0.0;         // P(Villain Folds to Hero's Raise)
    double equity_when_called = 0.0;  // Hero's equity against Villain's continuing range

    std::string recommended_action;   // "FOLD", "CALL", or "RAISE"
    std::string mathematical_rationale;
};

class DecisionEngine {
public:
    static double compute_spr(double effective_stack, double pot_size);
    static SPRZone classify_spr(double spr);
    static int streets_remaining(Street street);

    // Solves SPR = ((1 + 2g)^n - 1) / 2 for g = ((2*SPR + 1)^(1/n) - 1) / 2
    static double geometric_sizing_fraction(double spr, int num_streets);

    static DecisionAnalysis evaluate_spot(
        const std::array<Card, 2>& hero,
        const std::vector<Card>& board,
        Street street,
        const BayesianRangeEstimator& range_estimator,
        double pot_before_call,
        double call_cost,
        double proposed_raise_total = 0.0,
        double hero_sunk_investment = 0.0,
        double effective_stack = -1.0 // If < 0, defaults to 6.0 * pot_before_call
    );
};

// Stage 6 Extension: Counterfactual Regret Minimization (CFR) Solver
// Demonstrates Nash Equilibrium mixed-strategy approximation via regret matching
// on Kuhn Poker (the foundational imperfect-information poker game with exact analytic Nash equilibrium).
struct CFRNode {
    std::string info_set;
    std::array<double, 2> regret_sum = {0.0, 0.0};   // Actions: 0 = Pass (Check/Fold), 1 = Bet (Bet/Call)
    std::array<double, 2> strategy_sum = {0.0, 0.0};

    std::array<double, 2> get_strategy(double realization_weight);
    std::array<double, 2> get_average_strategy() const;
};

class KuhnCFRTrainer {
public:
    // Runs N iterations of Counterfactual Regret Minimization and returns average game value for Player 1
    double train(uint32_t iterations, uint64_t seed = 12345);

    const std::map<std::string, CFRNode>& nodes() const { return node_map_; }

private:
    std::map<std::string, CFRNode> node_map_;
    double cfr(const std::array<int, 3>& cards, const std::string& history, double p0, double p1);
};

} // namespace poker

#endif // DECISION_ENGINE_HPP