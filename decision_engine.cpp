#include "decision_engine.hpp"
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <random>
#include <cmath>

namespace poker {

double DecisionEngine::compute_spr(double effective_stack, double pot_size) {
    if (pot_size <= 0.0) return 0.0;
    return std::max(0.0, effective_stack) / pot_size;
}

SPRZone DecisionEngine::classify_spr(double spr) {
    if (spr <= 3.0) return SPRZone::Low;
    if (spr < 9.0) return SPRZone::Medium;
    return SPRZone::High;
}

int DecisionEngine::streets_remaining(Street street) {
    switch (street) {
        case Street::Preflop: return 4;
        case Street::Flop:    return 3;
        case Street::Turn:    return 2;
        case Street::River:   return 1;
    }
    return 1;
}

double DecisionEngine::geometric_sizing_fraction(double spr, int num_streets) {
    if (spr <= 0.0 || num_streets <= 0) return 0.0;
    return 0.5 * (std::pow(2.0 * spr + 1.0, 1.0 / static_cast<double>(num_streets)) - 1.0);
}

DecisionAnalysis DecisionEngine::evaluate_spot(
    const std::array<Card, 2>& hero,
    const std::vector<Card>& board,
    Street street,
    const BayesianRangeEstimator& range_estimator,
    double pot_before_call,
    double call_cost,
    double proposed_raise_total,
    double hero_sunk_investment,
    double effective_stack
) {
    DecisionAnalysis out;
    out.pot_before_call = pot_before_call;
    out.sunk_investment = hero_sunk_investment;

    // Resolve effective stack and cap call/raise amounts at the effective stack
    out.effective_stack = (effective_stack >= 0.0) ? effective_stack : (6.0 * pot_before_call);
    out.call_cost = std::min(call_cost, out.effective_stack);
    out.proposed_raise_add = (proposed_raise_total > 0.0)
        ? std::min(proposed_raise_total, out.effective_stack)
        : 0.0;

    // Compute SPR & Geometric Bet Sizing
    out.spr = compute_spr(out.effective_stack, pot_before_call);
    out.spr_zone = classify_spr(out.spr);
    int n_streets = streets_remaining(street);
    out.geometric_bet_fraction = geometric_sizing_fraction(out.spr, n_streets);
    out.geometric_bet_size = out.geometric_bet_fraction * pot_before_call;

    double final_pot_if_call = pot_before_call + out.call_cost;
    out.required_equity = (final_pot_if_call > 0.0) ? (out.call_cost / final_pot_if_call) : 0.0;

    // 1. Compute Hero's exact equity against Villain's current posterior range
    out.equity_vs_current_range = EquityEngine::exact_vs_range(
        hero, board, range_estimator.weights()
    );
    out.equity_edge = out.equity_vs_current_range.equity - out.required_equity;
    out.stack_committed = (out.spr <= 2.5 && out.equity_vs_current_range.equity >= 0.40);

    // 2. Compute EV(Fold) and EV(Call)
    // EV(Call) = P(W)*R_W + P(T)*((R_W - R_L)/2) - P(L)*R_L
    //          == E * (P_pot + C) - C
    double r_win = pot_before_call;
    double r_loss = out.call_cost;
    double r_tie = 0.5 * (pot_before_call - out.call_cost);

    out.ev_fold = 0.0;
    out.ev_call = out.equity_vs_current_range.win_prob * r_win
                + out.equity_vs_current_range.tie_prob * r_tie
                - out.equity_vs_current_range.loss_prob * r_loss;

    // 3. Compute EV(Raise) if a raise size above call_cost is feasible within effective_stack
    if (out.proposed_raise_add > out.call_cost) {
        double villain_call_extra = out.proposed_raise_add - out.call_cost;
        double raise_to_pot_ratio = villain_call_extra / (pot_before_call + out.proposed_raise_add);

        // Remaining SPR after Hero puts in the raise
        double post_raise_spr = compute_spr(
            std::max(0.0, out.effective_stack - out.proposed_raise_add),
            pot_before_call + out.proposed_raise_add
        );

        // Estimate Villain's fold probability and continuing range when facing Hero's raise
        BayesianRangeEstimator continuing_estimator = range_estimator;
        CardMask h_mask = mask_of(hero[0]) | mask_of(hero[1]);
        continuing_estimator.apply_blockers(h_mask);

        const auto& weights = continuing_estimator.weights();
        const auto& table = ComboTable::all();
        double p_fold_total = 0.0;
        std::array<double, NUM_COMBOS> continue_weights{};

        for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
            if (weights[i] <= 0.0) continue;
            double pf = continuing_estimator.action_likelihood(
                table[i], ActionType::Fold, street, board, raise_to_pot_ratio * 1.5, post_raise_spr
            );
            p_fold_total += weights[i] * pf;
            continue_weights[i] = weights[i] * (1.0 - pf);
        }

        out.fold_equity = std::clamp(p_fold_total, 0.0, 0.99);
        EquityResult eq_called = EquityEngine::exact_vs_range(hero, board, continue_weights);
        out.equity_when_called = eq_called.equity;

        double total_pot_if_raise_called = pot_before_call + out.proposed_raise_add + villain_call_extra;
        double ev_when_called = out.equity_when_called * total_pot_if_raise_called - out.proposed_raise_add;

        out.ev_raise = out.fold_equity * pot_before_call + (1.0 - out.fold_equity) * ev_when_called;
    } else {
        out.ev_raise = -1e9;
    }

    // 4. Select EV-maximizing decision
    if (out.ev_raise > out.ev_call && out.ev_raise > out.ev_fold && out.proposed_raise_add > out.call_cost) {
        out.recommended_action = "RAISE";
    } else if (out.ev_call >= out.ev_fold) {
        out.recommended_action = "CALL";
    } else {
        out.recommended_action = "FOLD";
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "SPR = " << out.spr << " (" << spr_zone_name(out.spr_zone)
        << ", GeoBet = " << (out.geometric_bet_fraction * 100.0) << "% pot / $" << out.geometric_bet_size << "). "
        << "Equity = " << (out.equity_vs_current_range.equity * 100.0) << "% vs Required Pot-Odds Equity = "
        << (out.required_equity * 100.0) << "% (Edge: " << (out.equity_edge >= 0 ? "+" : "")
        << (out.equity_edge * 100.0) << "%). "
        << "EV(Call) = $" << out.ev_call << ", EV(Fold) = $0.00";
    if (out.proposed_raise_add > out.call_cost) {
        oss << ", EV(Raise to $" << out.proposed_raise_add << ") = $" << out.ev_raise
            << " [FoldEq=" << (out.fold_equity * 100.0) << "%, EqWhenCalled="
            << (out.equity_when_called * 100.0) << "%]";
    }
    oss << " -> Optimal Action: " << out.recommended_action;
    out.mathematical_rationale = oss.str();

    return out;
}

// ============================================================================
// Counterfactual Regret Minimization (CFR) Implementation
// ============================================================================

std::array<double, 2> CFRNode::get_strategy(double realization_weight) {
    double normalizing_sum = 0.0;
    std::array<double, 2> strategy = {0.0, 0.0};
    for (int a = 0; a < 2; ++a) {
        strategy[a] = (regret_sum[a] > 0.0) ? regret_sum[a] : 0.0;
        normalizing_sum += strategy[a];
    }
    for (int a = 0; a < 2; ++a) {
        if (normalizing_sum > 0.0) {
            strategy[a] /= normalizing_sum;
        } else {
            strategy[a] = 0.5;
        }
        strategy_sum[a] += realization_weight * strategy[a];
    }
    return strategy;
}

std::array<double, 2> CFRNode::get_average_strategy() const {
    std::array<double, 2> avg = {0.5, 0.5};
    double normalizing_sum = strategy_sum[0] + strategy_sum[1];
    if (normalizing_sum > 0.0) {
        avg[0] = strategy_sum[0] / normalizing_sum;
        avg[1] = strategy_sum[1] / normalizing_sum;
    }
    return avg;
}

double KuhnCFRTrainer::train(uint32_t iterations, uint64_t seed) {
    std::array<int, 3> cards = {0, 1, 2}; // 0 = Jack, 1 = Queen, 2 = King
    std::mt19937_64 rng(seed);
    double util = 0.0;
    for (uint32_t i = 0; i < iterations; ++i) {
        std::shuffle(cards.begin(), cards.end(), rng);
        util += cfr(cards, "", 1.0, 1.0);
    }
    return util / static_cast<double>(iterations);
}

double KuhnCFRTrainer::cfr(const std::array<int, 3>& cards, const std::string& history, double p0, double p1) {
    int plays = static_cast<int>(history.size());
    int player = plays % 2;
    int opponent = 1 - player;

    if (plays > 1) {
        bool terminal_pass = (history[plays - 1] == 'p');
        bool double_bet = (history.substr(plays - 2, 2) == "bb");
        bool is_player_card_higher = (cards[player] > cards[opponent]);

        if (terminal_pass) {
            if (history == "pp") {
                return is_player_card_higher ? 1.0 : -1.0;
            } else {
                return 1.0;
            }
        } else if (double_bet) {
            return is_player_card_higher ? 2.0 : -2.0;
        }
    }

    const char* card_names = "JQK";
    std::string info_set = std::string(1, card_names[cards[player]]) + (history.empty() ? " " : (" " + history));

    CFRNode& node = node_map_[info_set];
    node.info_set = info_set;

    std::array<double, 2> strategy = node.get_strategy(player == 0 ? p0 : p1);
    std::array<double, 2> util = {0.0, 0.0};
    double node_util = 0.0;

    for (int a = 0; a < 2; ++a) {
        std::string next_history = history + (a == 0 ? "p" : "b");
        util[a] = (player == 0)
            ? -cfr(cards, next_history, p0 * strategy[a], p1)
            : -cfr(cards, next_history, p0, p1 * strategy[a]);
        node_util += strategy[a] * util[a];
    }

    for (int a = 0; a < 2; ++a) {
        double regret = util[a] - node_util;
        node.regret_sum[a] += (player == 0 ? p1 : p0) * regret;
    }

    return node_util;
}

} // namespace poker