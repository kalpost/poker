#include "bayesian_range.hpp"
#include <cmath>
#include <numeric>
#include <algorithm>

namespace poker {

namespace {

struct PostflopHandFeatures {
    HandCategory category = HandCategory::HighCard;
    bool is_genuine_two_pair_plus = false; // True only if real 2-pair+ (not 1 pair on a paired board)
    bool is_overpair = false;
    bool is_top_pair = false;
    bool is_top_kicker = false;
    bool uses_hole_card_in_pair = false;
    bool has_flush_draw = false;
    bool has_oesd_or_double_gutter = false;
    bool has_gutshot = false;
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
    std::array<uint8_t, 4> board_suit_cnt = {0};
    uint16_t all_ranks_mask = 0;

    bool board_is_paired = false;
    for (Card c : board) {
        b_mask |= mask_of(c);
        uint8_t r = rank_of(c);
        uint8_t s = suit_of(c);
        if (r > top_board_rank) top_board_rank = r;
        board_rank_cnt[r]++;
        if (board_rank_cnt[r] >= 2) board_is_paired = true;
        suit_cnt[s]++;
        board_suit_cnt[s]++;
        all_ranks_mask |= (1U << r);
    }

    uint8_t max_board_suit = *std::max_element(board_suit_cnt.begin(), board_suit_cnt.end());

    uint8_t r1 = rank_of(combo.c1);
    uint8_t r2 = rank_of(combo.c2);
    uint8_t s1 = suit_of(combo.c1);
    uint8_t s2 = suit_of(combo.c2);

    suit_cnt[s1]++;
    suit_cnt[s2]++;
    all_ranks_mask |= (1U << r1) | (1U << r2);

    uint32_t score = HandEvaluator::evaluate_mask(combo.mask | b_mask);
    feat.category = HandEvaluator::category_of(score);

    // Distinguish genuine Two Pair+ from "fake two pair" (1 pair on an already-paired board)
    if (feat.category >= HandCategory::ThreeOfAKind) {
        feat.is_genuine_two_pair_plus = true;
    } else if (feat.category == HandCategory::TwoPair) {
        if (!board_is_paired) {
            feat.is_genuine_two_pair_plus = true;
        } else {
            // On a paired board, only true two-pair+ if both hole cards pair unpaired board cards
            bool both_hit = (r1 != r2 && board_rank_cnt[r1] == 1 && board_rank_cnt[r2] == 1);
            feat.is_genuine_two_pair_plus = both_hit;
        }
    }

    // On a 4-flush board, non-flush/non-boat hands are not nutted monsters
    if (max_board_suit >= 4 && feat.category < HandCategory::Flush) {
        feat.is_genuine_two_pair_plus = false;
    }

    if (r1 == r2 && r1 > top_board_rank) {
        feat.is_overpair = true;
        feat.uses_hole_card_in_pair = true;
    }
    if (r1 == top_board_rank || r2 == top_board_rank) {
        feat.is_top_pair = true;
        feat.uses_hole_card_in_pair = true;
        uint8_t kicker = (r1 == top_board_rank) ? r2 : r1;
        if (kicker >= 10) {
            feat.is_top_kicker = true;
        }
    } else if (board_rank_cnt[r1] > 0 || board_rank_cnt[r2] > 0 || r1 == r2) {
        feat.uses_hole_card_in_pair = true;
    }

    if (board.size() < 5) {
        for (int s = 0; s < 4; ++s) {
            if (suit_cnt[s] == 4 && (s1 == s || s2 == s)) {
                feat.has_flush_draw = true;
            }
        }
        if (feat.category < HandCategory::Straight) {
            int straight_outs_ranks = 0;
            for (uint8_t test_r = 0; test_r < 13; ++test_r) {
                if ((all_ranks_mask >> test_r) & 1U) continue;
                uint16_t mask_with_out = all_ranks_mask | (1U << test_r);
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
        score = 0.52 + 0.48 * (static_cast<double>(hi) / 12.0);
    } else {
        score = (0.65 * static_cast<double>(hi) + 0.35 * static_cast<double>(lo)) / 12.0 * 0.72;
        if (suited) score += 0.10;
        uint8_t gap = hi - lo;
        if (gap == 1) score += 0.08;
        else if (gap == 2) score += 0.05;
        else if (gap == 3) score += 0.02;
        if (hi == 12 && lo <= 3 && suited) score += 0.06;
    }
    return std::clamp(score, 0.02, 1.0);
}

void BayesianRangeEstimator::initialize_preflop_prior(CardMask dead_cards) {
    dead_mask_ = dead_cards;
    const auto& table = ComboTable::all();
    double exponent = 2.6 * std::max(0.0, profile_.vpip_tightness - 0.10);
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        if (table[i].mask & dead_mask_) {
            weights_[i] = 0.0;
            continue;
        }
        if (exponent <= 0.05) {
            weights_[i] = 1.0;
        } else {
            double s = preflop_hand_strength(table[i]);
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
    double bet_to_pot_ratio,
    double spr
) const {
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
                                   (std::min(r1, r2) >= 2);

        double looseness = 1.0 - profile_.vpip_tightness;
        // A big preflop 3-bet / 4-bet (bet_to_pot_ratio > 1.2) is much stronger than a min-open!
        bool is_big_preflop_raise = (bet_to_pot_ratio >= 1.20);

        if (s >= 0.72 || (is_pair && r1 >= 5)) {
            p_raise = 0.72 + 0.23 * profile_.pfr_aggression;
            p_call = std::max(0.04, 0.99 - p_raise);
            p_fold = 0.01;
        } else if (s >= 0.48 || is_pair || is_suited_connector) {
            double damp = is_big_preflop_raise ? 0.55 : 1.0;
            p_raise = std::clamp((0.25 + 0.45 * profile_.pfr_aggression * looseness + 0.15 * profile_.pfr_aggression) * damp, 0.08, 0.85);
            p_call = std::clamp(0.50 * looseness + 0.12, 0.08, 0.65);
            p_fold = std::max(0.04, 1.0 - p_raise - p_call);
        } else {
            double damp = is_big_preflop_raise ? 0.25 : 1.0;
            p_raise = std::clamp((0.55 * looseness * profile_.pfr_aggression + 0.10 * profile_.postflop_bluff_freq) * damp, 0.02, 0.65);
            p_call = std::clamp(0.35 * looseness, 0.04, 0.40);
            p_fold = std::max(0.10, 1.0 - p_raise - p_call);
        }
    } else {
        PostflopHandFeatures feat = analyze_postflop_features(combo, board);
        double sizing_factor = std::clamp(bet_to_pot_ratio / 0.75, 0.45, 2.5);

        double clamped_spr = std::max(0.5, spr);
        double low_spr_factor = std::clamp((4.0 - clamped_spr) / 2.5, 0.0, 1.0);
        double high_spr_factor = std::clamp((clamped_spr - 6.0) / 6.0, 0.0, 1.0);

        double small_bet_bluff_boost = (bet_to_pot_ratio <= 0.60 && street != Street::River) ? 0.18 : 0.0;
        // On the River, large bets / jams (> 1.0x pot) are heavily polarized to genuine monsters vs selective bluffs!
        bool is_big_river_bet = (street == Street::River && bet_to_pot_ratio >= 0.95);
        double river_bluff_damping = (street == Street::River)
            ? std::clamp(0.45 / std::max(0.5, bet_to_pot_ratio), 0.12, 0.55)
            : 1.0;

        if (feat.is_genuine_two_pair_plus) {
            if (street == Street::Flop) {
                p_raise = std::clamp(1.0 - profile_.slowplay_trap_freq - 0.25 + 0.10 * high_spr_factor, 0.20, 0.88);
                p_call = std::max(0.10, 0.99 - p_raise);
                p_fold = 0.01;
            } else {
                // On turn/river, genuine monsters (2-pair+, sets, straights, flushes, boats) drive big bets & jams
                p_raise = std::clamp(0.80 + 0.12 * profile_.pfr_aggression + (is_big_river_bet ? 0.05 : 0.0), 0.65, 0.96);
                p_call = std::max(0.03, 0.99 - p_raise);
                p_fold = 0.01;
            }
        } else if (feat.is_overpair || (feat.is_top_pair && feat.is_top_kicker)) {
            if (street == Street::Flop) {
                p_raise = std::clamp(0.32 + 0.30 * low_spr_factor - 0.10 * high_spr_factor, 0.12, 0.72);
                p_fold = std::clamp(0.04 - 0.02 * low_spr_factor + 0.05 * high_spr_factor * sizing_factor, 0.01, 0.22);
                p_call = std::max(0.10, 1.0 - p_raise - p_fold);
            } else if (is_big_river_bet) {
                // One-pair hands rarely overbet-jam the river
                p_raise = 0.06;
                p_call = 0.64;
                p_fold = 0.30;
            } else {
                p_raise = std::clamp(0.18 + 0.30 * low_spr_factor - 0.10 * high_spr_factor, 0.04, 0.60);
                p_fold = std::clamp(0.10 - 0.07 * low_spr_factor + 0.14 * high_spr_factor * sizing_factor, 0.02, 0.42);
                p_call = std::max(0.10, 1.0 - p_raise - p_fold);
            }
        } else if (feat.has_flush_draw && (feat.has_oesd_or_double_gutter || feat.has_gutshot || feat.uses_hole_card_in_pair)) {
            p_raise = std::clamp(profile_.semi_bluff_freq + 0.20 + 0.10 * low_spr_factor, 0.20, 0.88);
            p_fold = std::clamp(0.04 - 0.02 * low_spr_factor, 0.01, 0.10);
            p_call = std::max(0.05, 1.0 - p_raise - p_fold);
        } else if (feat.has_flush_draw || feat.has_oesd_or_double_gutter) {
            p_raise = std::clamp(profile_.semi_bluff_freq * (0.65 + 0.15 * high_spr_factor) + small_bet_bluff_boost * 0.5, 0.10, 0.75);
            double implied_odds_boost = 0.12 * high_spr_factor - 0.15 * low_spr_factor;
            p_call = std::clamp(0.85 - p_raise + implied_odds_boost, 0.15, 0.85);
            p_fold = std::max(0.05, 1.0 - p_raise - p_call);
        } else if (feat.uses_hole_card_in_pair || feat.has_gutshot) {
            p_raise = is_big_river_bet ? 0.03 : std::clamp(profile_.postflop_bluff_freq * 0.55 + small_bet_bluff_boost, 0.03, 0.45);
            p_call = std::clamp((0.55 / sizing_factor) + 0.08 * low_spr_factor - 0.08 * high_spr_factor, 0.10, 0.75);
            p_fold = std::max(0.12, 1.0 - p_raise - p_call);
        } else {
            // Pure air: c-bets frequently on flop/turn, but polarized/damped on huge river jams
            p_raise = std::clamp((profile_.postflop_bluff_freq * (0.80 + 0.15 * high_spr_factor - 0.20 * low_spr_factor) + small_bet_bluff_boost) * river_bluff_damping, 0.02, 0.62);
            p_call = std::clamp(0.12 / sizing_factor, 0.02, 0.25);
            p_fold = std::max(0.18, 1.0 - p_raise - p_call);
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
    double bet_to_pot_ratio,
    double spr
) {
    CardMask b_mask = 0;
    for (Card c : board) b_mask |= mask_of(c);
    apply_blockers(b_mask);

    const auto& table = ComboTable::all();
    double marginal_p_action = 0.0;

    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        if (weights_[i] <= 0.0) continue;
        double likelihood = action_likelihood(table[i], action, street, board, bet_to_pot_ratio, spr);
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