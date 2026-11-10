#include "bayesian_range.hpp"
#include <cmath>
#include <numeric>
#include <algorithm>

namespace poker {

namespace {

struct PostflopHandFeatures {
    HandCategory category = HandCategory::HighCard;
    bool is_overpair = false;
    bool is_top_pair = false;
    bool is_top_kicker = false;
    bool uses_hole_card_in_pair = false;
    bool has_flush_draw = false;       // 4 cards to a flush on flop/turn
    bool has_oesd_or_double_gutter = false; // 8-out straight draw on flop/turn
    bool has_gutshot = false;          // 4-out straight draw on flop/turn
};

PostflopHandFeatures analyze_postflop_features(
    const HoleCombo& combo,
    const std::vector<Card>& board
) {
    PostflopHandFeatures feat;
    CardMask b_mask = 0;
    uint8_t top_board_rank = 0;
    std::array<uint8_t, 13> board_rank_cnt = {0};
    std::array<uint8_t, 4> suit_cnt = {0};
    uint16_t all_ranks_mask = 0;

    for (Card c : board) {
        b_mask |= mask_of(c);
        uint8_t r = rank_of(c);
        uint8_t s = suit_of(c);
        if (r > top_board_rank) top_board_rank = r;
        board_rank_cnt[r]++;
        suit_cnt[s]++;
        all_ranks_mask |= (1U << r);
    }

    uint8_t r1 = rank_of(combo.c1);
    uint8_t r2 = rank_of(combo.c2);
    uint8_t s1 = suit_of(combo.c1);
    uint8_t s2 = suit_of(combo.c2);

    suit_cnt[s1]++;
    suit_cnt[s2]++;
    all_ranks_mask |= (1U << r1) | (1U << r2);

    uint32_t score = HandEvaluator::evaluate_mask(combo.mask | b_mask);
    feat.category = HandEvaluator::category_of(score);

    // Check pair relationships
    if (r1 == r2 && r1 > top_board_rank) {
        feat.is_overpair = true;
        feat.uses_hole_card_in_pair = true;
    }
    if (r1 == top_board_rank || r2 == top_board_rank) {
        feat.is_top_pair = true;
        feat.uses_hole_card_in_pair = true;
        uint8_t kicker = (r1 == top_board_rank) ? r2 : r1;
        if (kicker >= 10) { // Q, K, A kicker
            feat.is_top_kicker = true;
        }
    } else if (board_rank_cnt[r1] > 0 || board_rank_cnt[r2] > 0 || r1 == r2) {
        feat.uses_hole_card_in_pair = true;
    }

    // Check draws if before the river
    if (board.size() < 5) {
        for (int s = 0; s < 4; ++s) {
            if (suit_cnt[s] == 4 && (s1 == s || s2 == s)) {
                feat.has_flush_draw = true;
            }
        }
        // Count how many distinct ranks complete a 5-card straight using at least one hole card
        if (feat.category < HandCategory::Straight) {
            int straight_outs_ranks = 0;
            for (uint8_t test_r = 0; test_r < 13; ++test_r) {
                if ((all_ranks_mask >> test_r) & 1U) continue;
                uint16_t mask_with_out = all_ranks_mask | (1U << test_r);
                // Check if mask_with_out has a 5-card straight
                bool makes_st = false;
                for (int hi = 12; hi >= 4; --hi) {
                    uint16_t win = 0x1FU << (hi - 4);
                    if ((mask_with_out & win) == win) {
                        makes_st = true;
                        break;
                    }
                }
                if ((mask_with_out & 0x100FU) == 0x100FU) makes_st = true;
                if (makes_st) ++straight_outs_ranks;
            }
            if (straight_outs_ranks >= 2) {
                feat.has_oesd_or_double_gutter = true;
            } else if (straight_outs_ranks == 1) {
                feat.has_gutshot = true;
            }
        }
    }

    return feat;
}

} // anonymous namespace

BayesianRangeEstimator::BayesianRangeEstimator(const OpponentProfile& profile)
    : profile_(profile) {
    reset_uniform(0);
}

void BayesianRangeEstimator::reset_uniform(CardMask dead_cards) {
    dead_mask_ = dead_cards;
    const auto& table = ComboTable::all();
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        weights_[i] = ((table[i].mask & dead_mask_) == 0) ? 1.0 : 0.0;
    }
    normalize();
}

double BayesianRangeEstimator::preflop_hand_strength(const HoleCombo& combo) {
    uint8_t r1 = rank_of(combo.c1);
    uint8_t r2 = rank_of(combo.c2);
    uint8_t hi = std::max(r1, r2);
    uint8_t lo = std::min(r1, r2);
    bool suited = (suit_of(combo.c1) == suit_of(combo.c2));

    double score = 0.0;
    if (hi == lo) {
        // Pocket pair: 22 -> 0.52, AA -> 1.00
        score = 0.52 + 0.48 * (static_cast<double>(hi) / 12.0);
    } else {
        score = (0.65 * static_cast<double>(hi) + 0.35 * static_cast<double>(lo)) / 12.0 * 0.72;
        if (suited) score += 0.10;
        uint8_t gap = hi - lo;
        if (gap == 1) score += 0.08;      // Connectors (e.g. 76, 64, JT)
        else if (gap == 2) score += 0.05; // One-gappers (e.g. 64, 86)
        else if (gap == 3) score += 0.02;
        if (hi == 12 && lo <= 3 && suited) score += 0.06; // Suited wheel Aces (A2s-A5s)
    }
    return std::clamp(score, 0.02, 1.0);
}

void BayesianRangeEstimator::initialize_preflop_prior(CardMask dead_cards) {
    dead_mask_ = dead_cards;
    const auto& table = ComboTable::all();
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        if (table[i].mask & dead_mask_) {
            weights_[i] = 0.0;
            continue;
        }
        if (profile_.vpip_tightness <= 0.01) {
            weights_[i] = 1.0;
        } else {
            double s = preflop_hand_strength(table[i]);
            // Smooth logistic-like weighting controlled by vpip_tightness
            double exponent = 4.0 * profile_.vpip_tightness;
            weights_[i] = std::pow(s, exponent);
        }
    }
    normalize();
}

void BayesianRangeEstimator::apply_blockers(CardMask dead_cards) {
    dead_mask_ |= dead_cards;
    const auto& table = ComboTable::all();
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        if (table[i].mask & dead_mask_) {
            weights_[i] = 0.0;
        }
    }
    normalize();
}

double BayesianRangeEstimator::action_likelihood(
    const HoleCombo& combo,
    ActionType action,
    Street street,
    const std::vector<Card>& board,
    double bet_to_pot_ratio
) const {
    // Compute probabilities of [Fold, Check/Call, Bet/Raise] that sum to 1.0
    double p_fold = 0.0;
    double p_call = 0.0;
    double p_raise = 0.0;

    if (street == Street::Preflop || board.empty()) {
        double s = preflop_hand_strength(combo);
        uint8_t r1 = rank_of(combo.c1);
        uint8_t r2 = rank_of(combo.c2);
        bool is_pair = (r1 == r2);
        bool is_suited_connector = (suit_of(combo.c1) == suit_of(combo.c2)) &&
                                   (std::abs(static_cast<int>(r1) - static_cast<int>(r2)) <= 2) &&
                                   ( std::min(r1, r2) >= 2 ); // 43s+

        if (s >= 0.72 || (is_pair && r1 >= 5)) {
            // Premium pairs (77-AA) & strong broadways (AK, AQ, AJ, KQs)
            p_raise = 0.70 + 0.25 * profile_.pfr_aggression;
            p_call = 1.0 - p_raise - 0.01;
            p_fold = 0.01;
        } else if (s >= 0.50 || is_pair || is_suited_connector) {
            // Playable pairs (22-66), suited connectors (76s, 65s, 87s), mid broadways (KQ, KJ, AT)
            p_raise = 0.25 + 0.35 * profile_.pfr_aggression;
            p_call = 0.55 - 0.20 * profile_.vpip_tightness;
            p_fold = std::max(0.05, 1.0 - p_raise - p_call);
        } else {
            // Weak offsuit holdings (e.g. 83o, 52o, K2o, 74o)
            p_raise = 0.02 * (1.0 - profile_.vpip_tightness) + 0.03 * profile_.postflop_bluff_freq;
            p_call = 0.12 * (1.0 - profile_.vpip_tightness);
            p_fold = std::max(0.05, 1.0 - p_raise - p_call);
        }
    } else {
        PostflopHandFeatures feat = analyze_postflop_features(combo, board);
        double sizing_factor = std::clamp(bet_to_pot_ratio / 0.75, 0.5, 1.6);

        if (feat.category >= HandCategory::TwoPair) {
            // Monster made hand: Two Pair, Set/Trips, Straight, Flush, Full House, Quads
            if (street == Street::Flop) {
                // On flop, monsters often slowplay (call) to trap or raise for value
                p_raise = 1.0 - profile_.slowplay_trap_freq - 0.25;
                p_call = profile_.slowplay_trap_freq + 0.24;
                p_fold = 0.01;
            } else {
                // On turn/river, monsters raise heavily for value
                p_raise = 0.78 + 0.12 * profile_.pfr_aggression;
                p_call = 0.21 - 0.12 * profile_.pfr_aggression;
                p_fold = 0.01;
            }
        } else if (feat.is_overpair || (feat.is_top_pair && feat.is_top_kicker)) {
            // Overpair or Top Pair Top Kicker (e.g. AK/AQ on A-high board)
            if (street == Street::Flop) {
                p_call = 0.68;
                p_raise = 0.28;
                p_fold = 0.04;
            } else {
                // On turn/river, 1-pair hands mostly call rather than bloat the pot with a raise
                p_call = 0.74;
                p_raise = 0.16;
                p_fold = 0.10;
            }
        } else if (feat.has_flush_draw && (feat.has_oesd_or_double_gutter || feat.has_gutshot || feat.uses_hole_card_in_pair)) {
            // Combo draw (monster draw: flush draw + straight draw or pair+flush draw)
            p_raise = std::clamp(profile_.semi_bluff_freq + 0.20, 0.20, 0.85);
            p_call = 0.96 - p_raise;
            p_fold = 0.04;
        } else if (feat.has_flush_draw || feat.has_oesd_or_double_gutter) {
            // Strong 8-to-9 out draw (e.g. KsQs flush draw or 76 open-ended straight draw)
            p_raise = profile_.semi_bluff_freq * 0.65;
            p_call = std::clamp(0.85 - p_raise, 0.15, 0.80);
            p_fold = std::max(0.05, 1.0 - p_raise - p_call);
        } else if (feat.uses_hole_card_in_pair || feat.has_gutshot) {
            // Weak/medium pair or gutshot
            p_raise = profile_.postflop_bluff_freq * 0.45;
            p_call = std::clamp(0.55 / sizing_factor, 0.15, 0.70);
            p_fold = std::max(0.10, 1.0 - p_raise - p_call);
        } else {
            // Pure air / unimproved high card without strong draw
            p_raise = profile_.postflop_bluff_freq * 0.60;
            p_call = std::clamp(0.12 / sizing_factor, 0.03, 0.25);
            p_fold = std::max(0.15, 1.0 - p_raise - p_call);
        }
    }

    double sum = p_fold + p_call + p_raise;
    p_fold /= sum;
    p_call /= sum;
    p_raise /= sum;

    switch (action) {
        case ActionType::Fold:       return p_fold;
        case ActionType::Check:
        case ActionType::Call:       return p_call;
        case ActionType::BetOrRaise: return p_raise;
    }
    return 0.33;
}

double BayesianRangeEstimator::update_on_action(
    ActionType action,
    Street street,
    const std::vector<Card>& board,
    double bet_to_pot_ratio
) {
    CardMask b_mask = 0;
    for (Card c : board) b_mask |= mask_of(c);
    apply_blockers(b_mask);

    const auto& table = ComboTable::all();
    double marginal_p_action = 0.0;

    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        if (weights_[i] <= 0.0) continue;
        double likelihood = action_likelihood(table[i], action, street, board, bet_to_pot_ratio);
        weights_[i] *= likelihood;
        marginal_p_action += weights_[i];
    }

    normalize();
    return marginal_p_action;
}

void BayesianRangeEstimator::normalize() {
    double total = std::accumulate(weights_.begin(), weights_.end(), 0.0);
    if (total > 0.0) {
        for (double& w : weights_) {
            w /= total;
        }
    }
}

double BayesianRangeEstimator::probability_of_rank_pair(const std::string& rank_pair) const {
    const auto& table = ComboTable::all();
    double sum = 0.0;
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        if (weights_[i] > 0.0 && table[i].rank_pair_name() == rank_pair) {
            sum += weights_[i];
        }
    }
    return sum;
}

double BayesianRangeEstimator::probability_of_canonical(const std::string& canonical) const {
    const auto& table = ComboTable::all();
    double sum = 0.0;
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        if (weights_[i] > 0.0 && table[i].canonical_name() == canonical) {
            sum += weights_[i];
        }
    }
    return sum;
}

std::vector<HandGroupProbability> BayesianRangeEstimator::top_rank_pairs(size_t k) const {
    const auto& table = ComboTable::all();
    std::map<std::string, HandGroupProbability> groups;
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        if (weights_[i] <= 0.0) continue;
        std::string rp = table[i].rank_pair_name();
        auto& g = groups[rp];
        g.group_name = rp;
        g.probability += weights_[i];
        g.active_combos++;
    }

    std::vector<HandGroupProbability> vec;
    vec.reserve(groups.size());
    for (const auto& kv : groups) {
        vec.push_back(kv.second);
    }
    std::sort(vec.begin(), vec.end(),
        [](const HandGroupProbability& a, const HandGroupProbability& b) {
            return a.probability > b.probability;
        });
    if (vec.size() > k) {
        vec.resize(k);
    }
    return vec;
}

} // namespace poker