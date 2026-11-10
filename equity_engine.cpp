#include "equity_engine.hpp"
#include <random>
#include <numeric>
#include <stdexcept>
#include <algorithm>

namespace poker {

namespace {

// Recursively enumerate remaining board cards to reach 5 board cards
void enumerate_boards_heads_up(
    CardMask hero_mask,
    CardMask villain_mask,
    CardMask board_mask,
    int cards_needed,
    int start_card,
    uint64_t& wins,
    uint64_t& ties,
    uint64_t& losses
) {
    if (cards_needed == 0) {
        uint32_t h_score = HandEvaluator::evaluate_mask(hero_mask | board_mask);
        uint32_t v_score = HandEvaluator::evaluate_mask(villain_mask | board_mask);
        if (h_score > v_score) {
            ++wins;
        } else if (h_score < v_score) {
            ++losses;
        } else {
            ++ties;
        }
        return;
    }

    CardMask dead = hero_mask | villain_mask | board_mask;
    for (int c = start_card; c <= 52 - cards_needed; ++c) {
        CardMask cm = mask_of(static_cast<Card>(c));
        if (dead & cm) continue;
        enumerate_boards_heads_up(
            hero_mask, villain_mask, board_mask | cm,
            cards_needed - 1, c + 1, wins, ties, losses
        );
    }
}

void enumerate_boards_for_all_villains(
    CardMask hero_mask,
    CardMask board_mask,
    int cards_needed,
    int start_card,
    const std::vector<uint16_t>& active_combos,
    const std::array<double, NUM_COMBOS>& range_weights,
    double& weighted_wins,
    double& weighted_ties,
    double& weighted_losses,
    uint64_t& eval_count
) {
    if (cards_needed == 0) {
        uint32_t h_score = HandEvaluator::evaluate_mask(hero_mask | board_mask);
        const auto& table = ComboTable::all();
        for (uint16_t cid : active_combos) {
            const HoleCombo& hc = table[cid];
            if (hc.mask & board_mask) continue;
            double w = range_weights[cid];
            uint32_t v_score = HandEvaluator::evaluate_mask(hc.mask | board_mask);
            if (h_score > v_score) {
                weighted_wins += w;
            } else if (h_score < v_score) {
                weighted_losses += w;
            } else {
                weighted_ties += w;
            }
            ++eval_count;
        }
        return;
    }

    CardMask dead = hero_mask | board_mask;
    for (int c = start_card; c <= 52 - cards_needed; ++c) {
        CardMask cm = mask_of(static_cast<Card>(c));
        if (dead & cm) continue;
        enumerate_boards_for_all_villains(
            hero_mask, board_mask | cm, cards_needed - 1, c + 1,
            active_combos, range_weights,
            weighted_wins, weighted_ties, weighted_losses, eval_count
        );
    }
}

} // anonymous namespace

EquityResult EquityEngine::exact_heads_up(
    const std::array<Card, 2>& hero,
    const std::array<Card, 2>& villain,
    const std::vector<Card>& board
) {
    if (board.size() > 5) {
        throw std::invalid_argument("Board cannot have more than 5 cards.");
    }
    CardMask h_mask = mask_of(hero[0]) | mask_of(hero[1]);
    CardMask v_mask = mask_of(villain[0]) | mask_of(villain[1]);
    CardMask b_mask = 0;
    for (Card c : board) b_mask |= mask_of(c);

    if ((h_mask & v_mask) || (h_mask & b_mask) || (v_mask & b_mask)) {
        throw std::invalid_argument("Overlapping cards in exact_heads_up.");
    }

    uint64_t wins = 0, ties = 0, losses = 0;
    int needed = 5 - static_cast<int>(board.size());
    enumerate_boards_heads_up(h_mask, v_mask, b_mask, needed, 0, wins, ties, losses);

    uint64_t total = wins + ties + losses;
    EquityResult res;
    res.total_evaluations = total;
    if (total > 0) {
        res.win_prob = static_cast<double>(wins) / static_cast<double>(total);
        res.tie_prob = static_cast<double>(ties) / static_cast<double>(total);
        res.loss_prob = static_cast<double>(losses) / static_cast<double>(total);
        res.equity = res.win_prob + 0.5 * res.tie_prob;
    }
    return res;
}

EquityResult EquityEngine::exact_vs_range(
    const std::array<Card, 2>& hero,
    const std::vector<Card>& board,
    const std::array<double, NUM_COMBOS>& range_weights
) {
    if (board.size() > 5) {
        throw std::invalid_argument("Board cannot exceed 5 cards.");
    }
    CardMask h_mask = mask_of(hero[0]) | mask_of(hero[1]);
    CardMask b_mask = 0;
    for (Card c : board) b_mask |= mask_of(c);
    CardMask dead_initial = h_mask | b_mask;

    const auto& table = ComboTable::all();
    std::vector<uint16_t> active_combos;
    active_combos.reserve(NUM_COMBOS);
    for (uint16_t cid = 0; cid < NUM_COMBOS; ++cid) {
        if ((table[cid].mask & dead_initial) == 0 && range_weights[cid] > 0.0) {
            active_combos.push_back(cid);
        }
    }

    double w_wins = 0.0, w_ties = 0.0, w_losses = 0.0;
    uint64_t eval_count = 0;
    int needed = 5 - static_cast<int>(board.size());

    enumerate_boards_for_all_villains(
        h_mask, b_mask, needed, 0, active_combos, range_weights,
        w_wins, w_ties, w_losses, eval_count
    );

    double total_w = w_wins + w_ties + w_losses;
    EquityResult res;
    res.total_evaluations = eval_count;
    if (total_w > 0.0) {
        res.win_prob = w_wins / total_w;
        res.tie_prob = w_ties / total_w;
        res.loss_prob = w_losses / total_w;
        res.equity = res.win_prob + 0.5 * res.tie_prob;
    }
    return res;
}

EquityResult EquityEngine::monte_carlo_vs_range(
    const std::array<Card, 2>& hero,
    const std::vector<Card>& board,
    const std::array<double, NUM_COMBOS>& range_weights,
    uint64_t num_trials,
    uint64_t seed
) {
    CardMask h_mask = mask_of(hero[0]) | mask_of(hero[1]);
    CardMask b_mask = 0;
    for (Card c : board) b_mask |= mask_of(c);
    CardMask dead_initial = h_mask | b_mask;

    const auto& table = ComboTable::all();
    std::vector<uint16_t> valid_combos;
    std::vector<double> weights;
    for (uint16_t cid = 0; cid < NUM_COMBOS; ++cid) {
        if ((table[cid].mask & dead_initial) == 0 && range_weights[cid] > 0.0) {
            valid_combos.push_back(cid);
            weights.push_back(range_weights[cid]);
        }
    }

    EquityResult res;
    if (valid_combos.empty() || num_trials == 0) {
        return res;
    }

    std::mt19937_64 rng(seed);
    std::discrete_distribution<size_t> combo_dist(weights.begin(), weights.end());

    int needed = 5 - static_cast<int>(board.size());
    uint64_t wins = 0, ties = 0, losses = 0;

    // Pre-build list of remaining deck cards not in hero or initial board
    std::vector<Card> deck_pool;
    deck_pool.reserve(52);
    for (Card c = 0; c < 52; ++c) {
        if ((dead_initial & mask_of(c)) == 0) {
            deck_pool.push_back(c);
        }
    }

    for (uint64_t t = 0; t < num_trials; ++t) {
        uint16_t cid = valid_combos[combo_dist(rng)];
        const HoleCombo& v_combo = table[cid];
        CardMask runout_mask = b_mask;

        if (needed > 0) {
            // Sample 'needed' distinct cards from deck_pool excluding v_combo
            int drawn = 0;
            int pool_size = static_cast<int>(deck_pool.size());
            while (drawn < needed) {
                std::uniform_int_distribution<int> card_dist(0, pool_size - 1);
                Card candidate = deck_pool[card_dist(rng)];
                CardMask cm = mask_of(candidate);
                if ((cm & v_combo.mask) == 0 && (cm & runout_mask) == 0) {
                    runout_mask |= cm;
                    ++drawn;
                }
            }
        }

        uint32_t h_score = HandEvaluator::evaluate_mask(h_mask | runout_mask);
        uint32_t v_score = HandEvaluator::evaluate_mask(v_combo.mask | runout_mask);
        if (h_score > v_score) {
            ++wins;
        } else if (h_score < v_score) {
            ++losses;
        } else {
            ++ties;
        }
    }

    res.total_evaluations = num_trials;
    res.win_prob = static_cast<double>(wins) / static_cast<double>(num_trials);
    res.tie_prob = static_cast<double>(ties) / static_cast<double>(num_trials);
    res.loss_prob = static_cast<double>(losses) / static_cast<double>(num_trials);
    res.equity = res.win_prob + 0.5 * res.tie_prob;
    return res;
}

BoardDominanceReport EquityEngine::analyze_river_dominance(
    const std::array<Card, 2>& hero,
    const std::vector<Card>& board,
    const std::array<double, NUM_COMBOS>& range_weights
) {
    if (board.size() != 5) {
        throw std::invalid_argument("analyze_river_dominance requires a 5-card board.");
    }
    CardMask h_mask = mask_of(hero[0]) | mask_of(hero[1]);
    CardMask b_mask = 0;
    for (Card c : board) b_mask |= mask_of(c);
    CardMask dead = h_mask | b_mask;

    BoardDominanceReport report;
    report.hero_score = HandEvaluator::evaluate_mask(h_mask | b_mask);
    report.hero_category_name = category_name(
        HandEvaluator::category_of(report.hero_score), report.hero_score
    );

    const auto& table = ComboTable::all();
    std::map<std::string, ComboGroupBreakdown> group_map;

    double w_win = 0.0, w_tie = 0.0, w_loss = 0.0;

    for (uint16_t cid = 0; cid < NUM_COMBOS; ++cid) {
        const HoleCombo& hc = table[cid];
        if (hc.mask & dead) continue;

        report.total_valid_opponent_combos++;
        uint32_t v_score = HandEvaluator::evaluate_mask(hc.mask | b_mask);
        std::string rpair = hc.rank_pair_name();
        double w = range_weights[cid];

        auto& grp = group_map[rpair];
        if (grp.rank_pair.empty()) {
            grp.rank_pair = rpair;
            grp.made_hand_desc = category_name(HandEvaluator::category_of(v_score), v_score);
        }
        grp.prior_weight_sum += w;

        if (v_score > report.hero_score) {
            report.combos_beating_hero++;
            grp.winning_combos++;
            grp.made_hand_desc = category_name(HandEvaluator::category_of(v_score), v_score);
            w_loss += w;
        } else if (v_score == report.hero_score) {
            report.combos_tying_hero++;
            grp.tying_combos++;
            w_tie += w;
        } else {
            report.combos_losing_to_hero++;
            grp.losing_combos++;
            w_win += w;
        }
    }

    if (report.total_valid_opponent_combos > 0) {
        report.uniform_equity =
            (static_cast<double>(report.combos_losing_to_hero) +
             0.5 * static_cast<double>(report.combos_tying_hero)) /
            static_cast<double>(report.total_valid_opponent_combos);
    }
    double total_w = w_win + w_tie + w_loss;
    if (total_w > 0.0) {
        report.weighted_equity = (w_win + 0.5 * w_tie) / total_w;
    }

    for (const auto& kv : group_map) {
        if (kv.second.winning_combos > 0) {
            report.beating_groups.push_back(kv.second);
        }
        if (kv.second.tying_combos > 0) {
            report.tying_groups.push_back(kv.second);
        }
    }

    // Sort beating groups by combo count descending, then alphabetically
    std::sort(report.beating_groups.begin(), report.beating_groups.end(),
        [](const ComboGroupBreakdown& a, const ComboGroupBreakdown& b) {
            if (a.winning_combos != b.winning_combos) {
                return a.winning_combos > b.winning_combos;
            }
            return a.rank_pair < b.rank_pair;
        });

    return report;
}

} // namespace poker