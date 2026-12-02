#include "arena.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <thread>

namespace poker {

namespace {

struct BoardTexture {
    bool is_paired = false;
    bool has_trips = false;
    int max_suit_count = 0;     // 3 = flush possible, 4+ = 4-flush board
    bool four_straight = false; // 4 cards on board within a 5-rank window
    uint8_t top_board_rank = 0;
    uint8_t board_pair_rank = 0;
    std::array<uint8_t, 13> rank_cnt{};
};

BoardTexture analyze_board_texture(const std::vector<Card>& board) {
    BoardTexture tex;
    std::array<int, 4> suit_cnt = {0, 0, 0, 0};
    uint16_t rmask = 0;

    for (Card c : board) {
        uint8_t r = rank_of(c);
        uint8_t s = suit_of(c);
        tex.top_board_rank = std::max(tex.top_board_rank, r);
        tex.rank_cnt[r]++;
        if (tex.rank_cnt[r] >= 2) {
            tex.is_paired = true;
            tex.board_pair_rank = std::max(tex.board_pair_rank, r);
        }
        if (tex.rank_cnt[r] >= 3) tex.has_trips = true;
        suit_cnt[s]++;
        rmask |= (1U << r);
    }
    tex.max_suit_count = *std::max_element(suit_cnt.begin(), suit_cnt.end());

    // Check if any 5-rank straight window contains >= 4 board ranks
    if (board.size() >= 4) {
        for (int hi = 12; hi >= 4; --hi) {
            uint16_t win = 0x1FU << (hi - 4);
            if (__builtin_popcount(rmask & win) >= 4) {
                tex.four_straight = true;
                break;
            }
        }
        if (__builtin_popcount(rmask & 0x100FU) >= 4) {
            tex.four_straight = true;
        }
    }
    return tex;
}

double compute_hand_postflop_strength(const std::array<Card, 2>& hole, const std::vector<Card>& board) {
    if (board.empty()) {
        HoleCombo hc = ComboTable::all()[ComboTable::combo_index(hole[0], hole[1])];
        return BayesianRangeEstimator::preflop_hand_strength(hc);
    }

    BoardTexture tex = analyze_board_texture(board);
    CardMask mask = mask_of(hole[0]) | mask_of(hole[1]);
    std::array<uint8_t, 4> suit_cnt = {0};
    for (Card c : board) {
        mask |= mask_of(c);
        suit_cnt[suit_of(c)]++;
    }
    suit_cnt[suit_of(hole[0])]++;
    suit_cnt[suit_of(hole[1])]++;

    uint32_t score = HandEvaluator::evaluate_mask(mask);
    HandCategory cat = HandEvaluator::category_of(score);
    uint8_t r1 = rank_of(hole[0]);
    uint8_t r2 = rank_of(hole[1]);

    double s = 0.15;
    switch (cat) {
        case HandCategory::StraightFlush: s = 1.00; break;
        case HandCategory::FourOfAKind:   s = 0.99; break;
        case HandCategory::FullHouse:     s = 0.96; break;
        case HandCategory::Flush:         s = (tex.max_suit_count >= 4) ? 0.84 : 0.93; break;
        case HandCategory::Straight:      s = (tex.four_straight) ? 0.78 : 0.90; break;
        case HandCategory::ThreeOfAKind: {
            // Board trips with weak kicker is much weaker than a concealed pocket set
            bool board_makes_trips = tex.has_trips;
            bool pocket_set = (r1 == r2 && tex.rank_cnt[r1] == 1);
            if (pocket_set) s = 0.88;
            else if (board_makes_trips) s = 0.50;
            else s = 0.80; // Trips using 1 hole card + board pair
            break;
        }
        case HandCategory::TwoPair: {
            if (!tex.is_paired) {
                // Genuine two pair using both hole cards on an unpaired board
                s = 0.78;
            } else {
                // PAIRED BOARD FIX: Do NOT mistake 1 weak pair on a paired board for a monster!
                bool both_hole_pair_unpaired = (r1 != r2 && tex.rank_cnt[r1] == 1 && tex.rank_cnt[r2] == 1);
                if (both_hole_pair_unpaired) {
                    s = 0.74;
                } else if (r1 == r2 && r1 > tex.top_board_rank) {
                    s = 0.68; // Overpair on paired board
                } else if ((r1 == tex.top_board_rank && tex.rank_cnt[r1] == 1) ||
                           (r2 == tex.top_board_rank && tex.rank_cnt[r2] == 1)) {
                    uint8_t kicker = (r1 == tex.top_board_rank) ? r2 : r1;
                    s = (kicker >= 10) ? 0.62 : 0.54; // Top pair on paired board
                } else {
                    // Middle/bottom pair on a paired board (e.g. K6o on A62A3, K4o on Q5485, 88 on 553AT)
                    s = 0.44;
                }
            }
            break;
        }
        case HandCategory::OnePair: {
            if (tex.is_paired) {
                // Only playing the board pair (high-card kicker)
                s = (std::max(r1, r2) == 12) ? 0.34 : 0.24;
            } else if (r1 == r2 && r1 > tex.top_board_rank) {
                s = 0.72; // Overpair
            } else if (r1 == tex.top_board_rank || r2 == tex.top_board_rank) {
                uint8_t kicker = (r1 == tex.top_board_rank) ? r2 : r1;
                s = (kicker >= 10) ? 0.66 : 0.56; // Top pair
            } else {
                s = 0.44; // Middle/bottom pair
            }
            break;
        }
        case HandCategory::HighCard: {
            s = 0.18;
            if (board.size() < 5) {
                for (int st = 0; st < 4; ++st) {
                    if (suit_cnt[st] == 4 && (suit_of(hole[0]) == st || suit_of(hole[1]) == st)) {
                        s = std::max(s, 0.54);
                    }
                }
            }
            break;
        }
    }

    // BOARD DANGER DISCOUNT:
    // On a 4-flush board (e.g. Qd Jd 4d 5d As), any non-flush/non-boat hand is severely capped!
    if (tex.max_suit_count >= 4 && cat < HandCategory::Flush) {
        s = std::min(s, 0.36);
    } else if (tex.four_straight && cat < HandCategory::Straight) {
        s = std::min(s, 0.45);
    } else if (tex.max_suit_count == 3 && cat <= HandCategory::OnePair) {
        s = std::min(s, 0.58);
    }

    return s;
}

} // anonymous namespace

// ============================================================================
// BayesianEVBot Implementation (v3: Paired-Board Fix, River Jam Discipline, Tighter 3-Bet Def)
// ============================================================================

BayesianEVBot::BayesianEVBot(std::string bot_name, uint64_t mc_trials)
    : name_(std::move(bot_name)), mc_trials_(mc_trials) {}

void BayesianEVBot::on_hand_start(int my_seat, const TableContext& ctx) {
    my_seat_ = my_seat;
    CardMask hero_mask = mask_of(ctx.seats[my_seat].hole[0]) | mask_of(ctx.seats[my_seat].hole[1]);
    vpip_recorded_.fill(false);

    bool is_hu = (ctx.active_players <= 2);

    for (int s = 0; s < NUM_SEATS; ++s) {
        if (s == my_seat) continue;
        OpponentProfile prof = trackers_[s].to_profile(ctx.seats[s].name + "_Learned");
        if (is_hu) {
            prof.vpip_tightness = std::min(prof.vpip_tightness, 0.30);
            prof.postflop_bluff_freq = std::max(prof.postflop_bluff_freq, 0.30);
            prof.semi_bluff_freq = std::max(prof.semi_bluff_freq, 0.55);
        }
        estimators_[s].set_profile(prof);
        estimators_[s].initialize_preflop_prior(hero_mask);
    }
}

void BayesianEVBot::on_opponent_action(
    int actor_seat,
    ActionType action,
    Street street,
    const std::vector<Card>& board,
    double bet_to_pot_ratio,
    double spr
) {
    if (actor_seat == my_seat_) return;

    if (street == Street::Preflop && !vpip_recorded_[actor_seat]) {
        if (action == ActionType::Fold) {
            trackers_[actor_seat].record_preflop_participation(false, false);
            vpip_recorded_[actor_seat] = true;
        } else if (action == ActionType::Call) {
            trackers_[actor_seat].record_preflop_participation(true, false);
            vpip_recorded_[actor_seat] = true;
        } else if (action == ActionType::BetOrRaise) {
            trackers_[actor_seat].record_preflop_participation(true, true);
            vpip_recorded_[actor_seat] = true;
        }
    }

    if (action != ActionType::Fold) {
        estimators_[actor_seat].update_on_action(action, street, board, bet_to_pot_ratio, spr);
    }
}

void BayesianEVBot::on_showdown_reveal(
    int actor_seat,
    const std::array<Card, 2>& hole,
    const std::vector<Card>& board,
    bool was_aggressive
) {
    if (actor_seat == my_seat_ || !was_aggressive || board.size() < 3) return;
    double str = compute_hand_postflop_strength(hole, board);
    bool was_bluff = (str < 0.45);
    trackers_[actor_seat].record_showdown_aggressive_action(was_bluff);
}

PlayerDecision BayesianEVBot::decide(int my_seat, const TableContext& ctx, std::mt19937_64& rng) {
    const SeatState& me = ctx.seats[my_seat];
    double to_call = std::min(me.stack, std::max(0.0, ctx.current_bet - me.street_bet));

    double max_villain_stack = 0.0;
    int primary_villain = -1;
    int villains_in = 0;
    int committed_villains = 0;
    double highest_v_bet = -1.0;

    for (int s = 0; s < NUM_SEATS; ++s) {
        if (s == my_seat || ctx.seats[s].folded) continue;
        villains_in++;
        if (ctx.street != Street::Preflop || ctx.seats[s].street_bet >= ctx.big_blind) {
            committed_villains++;
        }
        max_villain_stack = std::max(max_villain_stack, ctx.seats[s].stack);
        if (ctx.seats[s].street_bet > highest_v_bet || primary_villain == -1) {
            highest_v_bet = ctx.seats[s].street_bet;
            primary_villain = s;
        }
    }

    int pv_idx = (primary_villain >= 0) ? primary_villain : ((my_seat + 1) % NUM_SEATS);
    double eff_stack = std::min(me.stack, std::max(to_call, max_villain_stack));
    double spr = DecisionEngine::compute_spr(eff_stack, std::max(ctx.big_blind, ctx.pot));
    int n_streets = DecisionEngine::streets_remaining(ctx.street);
    double geo_frac = DecisionEngine::geometric_sizing_fraction(spr, n_streets);

    BayesianRangeEstimator& primary_est = estimators_[pv_idx];
    CardMask dead = mask_of(me.hole[0]) | mask_of(me.hole[1]);
    for (Card b : ctx.board) dead |= mask_of(b);
    primary_est.apply_blockers(dead);

    EquityResult eq;
    if (ctx.street == Street::River && ctx.board.size() == 5) {
        eq = EquityEngine::exact_vs_range(me.hole, ctx.board, primary_est.weights());
    } else {
        eq = EquityEngine::monte_carlo_vs_range(me.hole, ctx.board, primary_est.weights(), mc_trials_, rng());
    }

    int effective_opponents = (ctx.street == Street::Preflop)
        ? std::max(1, committed_villains)
        : std::max(1, villains_in);
    double adj_equity = (effective_opponents > 1)
        ? std::pow(std::clamp(eq.equity, 0.01, 0.99), 1.0 + 0.40 * (effective_opponents - 1))
        : eq.equity;

    double req_eq = (to_call > 0.0) ? (to_call / (ctx.pot + to_call)) : 0.0;
    double ev_call = adj_equity * (ctx.pot + to_call) - to_call;

    HoleCombo my_combo = ComboTable::all()[ComboTable::combo_index(me.hole[0], me.hole[1])];
    double preflop_str = BayesianRangeEstimator::preflop_hand_strength(my_combo);
    double made_str = compute_hand_postflop_strength(me.hole, ctx.board);

    bool is_hu = (villains_in == 1);
    bool in_position = (my_seat == ctx.button_seat);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    PlayerDecision decision;
    std::ostringstream log;
    log << std::fixed << std::setprecision(1);

    auto top_opp = primary_est.top_rank_pairs(3);
    std::string top_range_str;
    for (size_t i = 0; i < top_opp.size(); ++i) {
        if (i > 0) top_range_str += ", ";
        top_range_str += top_opp[i].group_name;
    }

    // ========================================================================
    // PREFLOP STRATEGY (Raise-or-Fold + Tighter 3-Bet / 4-Bet Defense)
    // ========================================================================
    if (ctx.street == Street::Preflop) {
        double min_raise_total = ctx.current_bet + std::max(ctx.min_raise, ctx.big_blind);
        double max_total = me.street_bet + me.stack;
        bool can_raise = (max_total >= min_raise_total && me.stack > to_call + 1e-6 && max_villain_stack > 1e-6);

        if (ctx.current_bet <= ctx.big_blind + 1e-6) {
            double open_thresh = is_hu ? 0.40 : (in_position ? 0.50 : 0.55);
            double iso_size = std::min(max_total, (is_hu ? 2.5 : 3.0) * ctx.big_blind + ctx.big_blind * std::max(0, committed_villains - 1));

            if (to_call <= 1e-6) {
                if (can_raise && (preflop_str >= 0.64 || (is_hu && preflop_str >= 0.58))) {
                    decision.kind = PlayerActionKind::Raise;
                    decision.amount = std::max(min_raise_total, iso_size);
                } else {
                    decision.kind = PlayerActionKind::Check;
                    decision.amount = 0.0;
                }
            } else {
                if (can_raise && preflop_str >= open_thresh) {
                    decision.kind = PlayerActionKind::Raise;
                    decision.amount = std::max(min_raise_total, iso_size);
                } else if (!is_hu && preflop_str >= 0.48 && req_eq <= 0.18 && ev_call > 0.0) {
                    decision.kind = PlayerActionKind::Call;
                    decision.amount = to_call;
                } else {
                    decision.kind = PlayerActionKind::Fold;
                    decision.amount = 0.0;
                }
            }

            log << "[BayesBot v3 PF | Str=" << (preflop_str * 100.0) << "%, Eq=" << (adj_equity * 100.0)
                << "%, Req=" << (req_eq * 100.0) << "%, TopOpp={" << top_range_str << "}]";
            decision.thought_log = log.str();
            return decision;
        } else {
            // Facing a preflop raise: distinguish 2-bet (<=3.5 BB), 3-bet (3.5..12 BB), and 4-bet+ (>12 BB)
            double three_bet_total = std::min(max_total, std::max(min_raise_total, std::round(ctx.current_bet * 3.0)));
            double raise_bb = ctx.current_bet / ctx.big_blind;

            bool is_facing_2bet = (raise_bb <= 3.5);
            bool is_facing_3bet = (raise_bb > 3.5 && raise_bb <= 12.0);

            bool value_reraise = is_facing_2bet
                ? (preflop_str >= (is_hu ? 0.70 : 0.74))
                : (is_facing_3bet ? (preflop_str >= 0.85) : (preflop_str >= 0.92));
            bool bluff_3bet = is_hu && is_facing_2bet && (preflop_str >= 0.46 && preflop_str <= 0.54) && (u01(rng) < 0.16);

            if (can_raise && (value_reraise || bluff_3bet)) {
                decision.kind = PlayerActionKind::Raise;
                decision.amount = three_bet_total;
            } else {
                // Tighten 3-bet and 4-bet calling floors (eliminates calling 3-bets with K4o / A3o!)
                double call_floor = 0.48;
                if (is_hu) {
                    if (is_facing_2bet) call_floor = 0.34;
                    else if (is_facing_3bet) call_floor = 0.56;
                    else call_floor = 0.76;
                } else {
                    if (is_facing_3bet) call_floor = 0.64;
                    else if (!is_facing_2bet) call_floor = 0.80;
                }

                double defend_margin = (is_hu && is_facing_2bet) ? 0.03 : 0.0;
                if (adj_equity + defend_margin >= req_eq && preflop_str >= call_floor) {
                    decision.kind = PlayerActionKind::Call;
                    decision.amount = to_call;
                } else {
                    decision.kind = PlayerActionKind::Fold;
                    decision.amount = 0.0;
                }
            }

            log << "[BayesBot v3 PF | RaiseBB=" << raise_bb << ", Str=" << (preflop_str * 100.0)
                << "%, Eq=" << (adj_equity * 100.0) << "% vs Req=" << (req_eq * 100.0)
                << "%, TopOpp={" << top_range_str << "}]";
            decision.thought_log = log.str();
            return decision;
        }
    }

    // ========================================================================
    // POSTFLOP STRATEGY (Board-Danger & River-Jam Polarized Discipline)
    // ========================================================================

    double base_bet_frac = 0.50;
    if (ctx.street == Street::Flop) {
        base_bet_frac = (spr <= 3.0) ? std::min(geo_frac, 0.65) : 0.45;
    } else if (ctx.street == Street::Turn) {
        base_bet_frac = (spr <= 4.0) ? std::min(geo_frac, 0.80) : 0.62;
    } else { // River
        base_bet_frac = (made_str >= 0.80) ? std::min(geo_frac, 0.85) : 0.55;
    }

    double opp_bluff_est = trackers_[pv_idx].estimated_bluff_rate();

    if (to_call <= 1e-6) {
        double bet_size = std::max(ctx.big_blind, std::round(ctx.pot * base_bet_frac));
        bet_size = std::min(me.stack, bet_size);

        // On the River, require genuine top-pair+ (made_str >= 0.62) to value-bet (no thin value bets on 4-flush boards!)
        double value_made_floor = (ctx.street == Street::River) ? 0.62 : 0.56;
        double value_eq_floor = (effective_opponents > 1) ? 0.56 : 0.58;
        bool should_value_bet = (adj_equity >= value_eq_floor && made_str >= value_made_floor && bet_size >= ctx.big_blind);

        bool has_draw_equity = (ctx.street != Street::River && adj_equity >= 0.24 && adj_equity <= 0.42);
        double bluff_prob = in_position ? (has_draw_equity ? 0.32 : 0.14) : (has_draw_equity ? 0.16 : 0.05);
        bool should_bluff = (villains_in == 1 && !should_value_bet && (adj_equity < 0.36) && u01(rng) < bluff_prob && bet_size >= ctx.big_blind);

        if (should_value_bet || should_bluff) {
            decision.kind = PlayerActionKind::Bet;
            decision.amount = me.street_bet + bet_size;
            log << "[BayesBot v3 | Eq=" << (adj_equity * 100.0) << "%, Made=" << (made_str * 100.0)
                << "%, SPR=" << spr << ", Size=" << (base_bet_frac * 100.0) << "% pot, TopOpp={"
                << top_range_str << "} -> " << (should_value_bet ? "VALUE BET" : "BLUFF/SEMI-BLUFF") << "]";
        } else {
            decision.kind = PlayerActionKind::Check;
            decision.amount = 0.0;
            log << "[BayesBot v3 | Eq=" << (adj_equity * 100.0) << "%, Made=" << (made_str * 100.0)
                << "%, SPR=" << spr << ", TopOpp={" << top_range_str << "} -> CHECK]";
        }
    } else {
        double pot_before_bet = std::max(ctx.big_blind, ctx.pot - to_call);
        double bet_to_pot = to_call / pot_before_bet;
        double call_bb = to_call / ctx.big_blind;
        bool facing_raise_this_street = (me.street_bet > 1e-6);

        double min_raise_total = ctx.current_bet + std::max(ctx.min_raise, ctx.big_blind);
        double desired_raise_total = std::max(min_raise_total, ctx.current_bet + std::round(ctx.pot * std::min(base_bet_frac, 0.72)));
        double max_possible_total = me.street_bet + me.stack;
        double raise_total = std::min(max_possible_total, desired_raise_total);
        double raise_add = raise_total - me.street_bet;
        bool can_raise = (raise_total >= min_raise_total && me.stack > to_call + 1e-6 && max_villain_stack > 1e-6);

        double ev_raise = -1e9;
        double fold_eq = 0.0;
        if (can_raise) {
            double raise_ratio = (raise_add - to_call) / std::max(1.0, ctx.pot + raise_add);
            double post_spr = DecisionEngine::compute_spr(std::max(0.0, eff_stack - raise_add), ctx.pot + raise_add);
            fold_eq = std::clamp(0.20 + 0.22 * raise_ratio - 0.10 * (post_spr < 2.5 ? 1.0 : 0.0), 0.05, 0.48);
            if (effective_opponents > 1) fold_eq *= 0.60;
            double eq_called = std::max(0.05, adj_equity - 0.08);
            double final_pot = ctx.pot + raise_add + (raise_add - to_call);
            ev_raise = fold_eq * ctx.pot + (1.0 - fold_eq) * (eq_called * final_pot - raise_add);
        }

        // Strict value-raise gate: never re-raise the river/turn with weak 1-pair or fake paired-board 2-pair!
        bool strong_value_raise = can_raise && (ev_raise > ev_call) && (ev_raise > 0.0) &&
            ((spr <= 3.0 && adj_equity >= 0.66 && made_str >= 0.68) ||
             (spr > 3.0  && adj_equity >= 0.74 && made_str >= 0.78));

        bool draw_semi_bluff_raise = can_raise && is_hu && (ctx.street != Street::River) &&
            !facing_raise_this_street && (made_str >= 0.50 && made_str < 0.58) && (adj_equity >= 0.36) && (u01(rng) < 0.18);

        // MDF Bluff-Catching Bonus:
        // ONLY applies to small/medium non-raise bets (never to river raises or big overbets/jams!)
        double mdf = pot_before_bet / std::max(1.0, ctx.pot);
        double bluff_catch_bonus = 0.0;
        bool is_big_river_pressure = (ctx.street == Street::River) &&
            (facing_raise_this_street || bet_to_pot >= 0.90 || call_bb >= 30.0);
        bool is_big_turn_jam = (ctx.street == Street::Turn) &&
            (facing_raise_this_street && call_bb >= 35.0);

        if (!is_big_river_pressure && !is_big_turn_jam && made_str >= 0.44 && bet_to_pot <= 0.75) {
            bluff_catch_bonus = std::clamp(0.16 * opp_bluff_est * mdf, 0.0, 0.08);
        }

        // Polarized River Raise / Giant Jam Defense Gate:
        // Facing a river raise or massive river/turn jam, require genuine strong hand strength
        // (prevents calling 17,000-chip river jams with A3o, Q4o on 4-flush, or K6o on A62A3!)
        double required_call_edge = 0.0;
        double min_made_to_call_jam = 0.0;
        if (is_big_river_pressure) {
            required_call_edge = facing_raise_this_street ? 0.10 : 0.05;
            min_made_to_call_jam = facing_raise_this_street ? 0.72 : 0.56;
        } else if (is_big_turn_jam) {
            required_call_edge = 0.08;
            min_made_to_call_jam = 0.66;
        }

        double effective_eq = adj_equity + bluff_catch_bonus;
        double adjusted_ev_call = (effective_eq - required_call_edge) * (ctx.pot + to_call) - to_call;

        if (strong_value_raise || draw_semi_bluff_raise) {
            decision.kind = PlayerActionKind::Raise;
            decision.amount = raise_total;
        } else if (adjusted_ev_call >= 0.0 && made_str >= min_made_to_call_jam) {
            decision.kind = PlayerActionKind::Call;
            decision.amount = to_call;
        } else {
            decision.kind = PlayerActionKind::Fold;
            decision.amount = 0.0;
        }

        log << "[BayesBot v3 | Eq=" << (adj_equity * 100.0) << "% (+" << (bluff_catch_bonus * 100.0)
            << "% MDF) vs Req=" << ((req_eq + required_call_edge) * 100.0) << "%, Made=" << (made_str * 100.0)
            << "%, SPR=" << spr << ", EV(Call)=$" << adjusted_ev_call;
        if (can_raise) {
            log << ", EV(Raise)=$" << ev_raise;
        }
        log << ", TopOpp={" << top_range_str << "}]";
    }

    decision.thought_log = log.str();
    return decision;
}

// ============================================================================
// ScriptedArchetypeBot Implementation
// ============================================================================

ScriptedArchetypeBot::ScriptedArchetypeBot(ArchetypeConfig cfg) : cfg_(std::move(cfg)) {}

ArchetypeConfig ScriptedArchetypeBot::nit() {
    return {"Nit_Rocky", "Nit (Ultra-Tight)", 0.68, 0.80, 0.55, 0.03, 0.20};
}

ArchetypeConfig ScriptedArchetypeBot::tag() {
    return {"TAG_Viper", "TAG (Tight-Aggro)", 0.56, 0.70, 0.65, 0.14, 0.45};
}

ArchetypeConfig ScriptedArchetypeBot::lag_maniac() {
    return {"LAG_Blaze", "LAG (Loose-Aggro)", 0.36, 0.54, 0.78, 0.34, 0.55};
}

ArchetypeConfig ScriptedArchetypeBot::calling_station() {
    return {"Station_Sam", "Calling Station", 0.30, 0.84, 0.22, 0.04, 0.85};
}

PlayerDecision ScriptedArchetypeBot::decide(int my_seat, const TableContext& ctx, std::mt19937_64& rng) {
    const SeatState& me = ctx.seats[my_seat];
    double to_call = std::min(me.stack, std::max(0.0, ctx.current_bet - me.street_bet));
    double strength = compute_hand_postflop_strength(me.hole, ctx.board);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double roll = u01(rng);

    PlayerDecision dec;
    double min_raise_total = ctx.current_bet + std::max(ctx.min_raise, ctx.big_blind);
    double max_total = me.street_bet + me.stack;
    bool can_raise = (max_total >= min_raise_total && me.stack > to_call + 1e-6);

    if (ctx.street == Street::Preflop) {
        if (to_call <= 1e-6) {
            if (strength >= cfg_.preflop_raise_threshold && can_raise) {
                dec.kind = PlayerActionKind::Raise;
                dec.amount = std::min(max_total, ctx.current_bet + 3.0 * ctx.big_blind);
            } else {
                dec.kind = PlayerActionKind::Check;
            }
        } else {
            double pressure = to_call / std::max(ctx.big_blind, ctx.pot);
            if (strength >= cfg_.preflop_raise_threshold && can_raise && roll < cfg_.postflop_aggression + 0.20) {
                dec.kind = PlayerActionKind::Raise;
                dec.amount = std::min(max_total, std::max(min_raise_total, ctx.current_bet * 2.5));
            } else if (strength >= cfg_.preflop_play_threshold - 0.12 * cfg_.call_looseness + 0.12 * pressure) {
                dec.kind = PlayerActionKind::Call;
                dec.amount = to_call;
            } else if (roll < cfg_.bluff_frequency * 0.4 && can_raise) {
                dec.kind = PlayerActionKind::Raise;
                dec.amount = std::min(max_total, std::max(min_raise_total, ctx.current_bet * 2.5));
            } else {
                dec.kind = PlayerActionKind::Fold;
            }
        }
        return dec;
    }

    if (to_call <= 1e-6) {
        double bet_amt = std::min(me.stack, std::max(ctx.big_blind, std::round(ctx.pot * 0.65)));
        if (strength >= 0.62 && roll < cfg_.postflop_aggression && bet_amt >= ctx.big_blind) {
            dec.kind = PlayerActionKind::Bet;
            dec.amount = me.street_bet + bet_amt;
        } else if (strength < 0.35 && roll < cfg_.bluff_frequency && bet_amt >= ctx.big_blind) {
            dec.kind = PlayerActionKind::Bet;
            dec.amount = me.street_bet + bet_amt;
        } else {
            dec.kind = PlayerActionKind::Check;
        }
    } else {
        double pot_odds = to_call / (ctx.pot + to_call);
        if (strength >= 0.78 && can_raise && roll < cfg_.postflop_aggression) {
            dec.kind = PlayerActionKind::Raise;
            dec.amount = std::min(max_total, std::max(min_raise_total, ctx.current_bet + std::round(ctx.pot * 0.75)));
        } else if (strength < 0.32 && can_raise && roll < cfg_.bluff_frequency * 0.5) {
            dec.kind = PlayerActionKind::Raise;
            dec.amount = std::min(max_total, std::max(min_raise_total, ctx.current_bet + std::round(ctx.pot * 0.75)));
        } else if (strength >= pot_odds + 0.25 * (1.0 - cfg_.call_looseness)) {
            dec.kind = PlayerActionKind::Call;
            dec.amount = to_call;
        } else {
            dec.kind = PlayerActionKind::Fold;
        }
    }

    return dec;
}

// ============================================================================
// FivePlayerArena Implementation
// ============================================================================

FivePlayerArena::FivePlayerArena(std::array<std::unique_ptr<PokerAgent>, NUM_SEATS> agents, ArenaConfig cfg)
    : agents_(std::move(agents)), cfg_(cfg), rng_(cfg.seed) {}

void FivePlayerArena::maybe_sleep() const {
    if (cfg_.watch_mode && cfg_.action_delay_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.action_delay_ms));
    }
}

std::string FivePlayerArena::position_label(int seat, int button) {
    int offset = (seat - button + NUM_SEATS) % NUM_SEATS;
    switch (offset) {
        case 0: return "BTN";
        case 1: return "SB ";
        case 2: return "BB ";
        case 3: return "UTG";
        case 4: return "CO ";
    }
    return "   ";
}

std::string FivePlayerArena::format_board(const std::vector<Card>& board) {
    std::string s = "[";
    for (size_t i = 0; i < board.size(); ++i) {
        if (i > 0) s += " ";
        s += card_to_string(board[i]);
    }
    s += "]";
    return s;
}

std::array<SeatStats, NUM_SEATS> FivePlayerArena::run_match(uint64_t num_hands) {
    std::array<SeatStats, NUM_SEATS> stats{};
    for (int s = 0; s < NUM_SEATS; ++s) {
        stats[s].name = agents_[s]->name();
        stats[s].archetype = agents_[s]->archetype();
    }

    for (uint64_t h = 1; h <= num_hands; ++h) {
        int button = static_cast<int>((h - 1) % NUM_SEATS);
        play_single_hand(h, button, stats);
    }
    return stats;
}

void FivePlayerArena::play_single_hand(uint64_t hand_num, int button_seat, std::array<SeatStats, NUM_SEATS>& stats) {
    std::array<Card, 52> deck;
    std::iota(deck.begin(), deck.end(), 0);
    std::shuffle(deck.begin(), deck.end(), rng_);

    TableContext ctx;
    ctx.street = Street::Preflop;
    ctx.big_blind = cfg_.big_blind;
    ctx.button_seat = button_seat;
    ctx.active_players = NUM_SEATS;

    int deck_idx = 0;
    for (int s = 0; s < NUM_SEATS; ++s) {
        ctx.seats[s].seat_id = s;
        ctx.seats[s].name = agents_[s]->name();
        ctx.seats[s].archetype = agents_[s]->archetype();
        ctx.seats[s].stack = cfg_.starting_stack;
        ctx.seats[s].street_bet = 0.0;
        ctx.seats[s].total_hand_bet = 0.0;
        ctx.seats[s].folded = false;
        ctx.seats[s].all_in = false;
        ctx.seats[s].hole = {deck[deck_idx], deck[deck_idx + 1]};
        deck_idx += 2;
        stats[s].hands_played++;
    }

    int sb_seat = (button_seat + 1) % NUM_SEATS;
    int bb_seat = (button_seat + 2) % NUM_SEATS;

    double sb_post = std::min(ctx.seats[sb_seat].stack, cfg_.small_blind);
    ctx.seats[sb_seat].stack -= sb_post;
    ctx.seats[sb_seat].street_bet = sb_post;
    ctx.seats[sb_seat].total_hand_bet = sb_post;

    double bb_post = std::min(ctx.seats[bb_seat].stack, cfg_.big_blind);
    ctx.seats[bb_seat].stack -= bb_post;
    ctx.seats[bb_seat].street_bet = bb_post;
    ctx.seats[bb_seat].total_hand_bet = bb_post;

    ctx.pot = sb_post + bb_post;
    ctx.current_bet = bb_post;
    ctx.min_raise = cfg_.big_blind;

    for (int s = 0; s < NUM_SEATS; ++s) {
        agents_[s]->on_hand_start(s, ctx);
    }

    if (cfg_.watch_mode) {
        std::cout << "\n================================================================================\n"
                  << "  HAND #" << hand_num << "  |  Blinds: $" << std::fixed << std::setprecision(0)
                  << cfg_.small_blind << "/$" << cfg_.big_blind
                  << "  |  Stacks: $" << cfg_.starting_stack << " (100 BB)\n"
                  << "================================================================================\n";
        for (int s = 0; s < NUM_SEATS; ++s) {
            std::string cards_str = (cfg_.reveal_all_hole_cards || s == 0)
                ? (card_to_string(ctx.seats[s].hole[0]) + " " + card_to_string(ctx.seats[s].hole[1]))
                : "?? ??";
            std::cout << "  Seat " << s << " [" << position_label(s, button_seat) << "] "
                      << std::left << std::setw(15) << ctx.seats[s].name
                      << "(" << std::setw(17) << ctx.seats[s].archetype << ")  Hole: ["
                      << cards_str << "]\n";
        }
        std::cout << "\n  --- PREFLOP (Pot: $" << std::setprecision(0) << ctx.pot << ") ---\n";
        maybe_sleep();
    }

    std::array<bool, NUM_SEATS> vpip_flags{};
    std::array<bool, NUM_SEATS> pfr_flags{};
    std::array<bool, NUM_SEATS> agg_postflop_flags{};

    run_betting_round(ctx, (button_seat + 3) % NUM_SEATS, vpip_flags, pfr_flags, agg_postflop_flags);

    for (int s = 0; s < NUM_SEATS; ++s) {
        if (vpip_flags[s]) stats[s].vpip_hands++;
        if (pfr_flags[s]) stats[s].pfr_hands++;
    }

    const std::array<std::pair<Street, int>, 3> postflop_streets = {{
        {Street::Flop, 3},
        {Street::Turn, 1},
        {Street::River, 1}
    }};

    for (const auto& [st, deal_count] : postflop_streets) {
        if (ctx.active_players <= 1) break;

        ctx.street = st;
        for (int i = 0; i < deal_count; ++i) {
            ctx.board.push_back(deck[deck_idx++]);
        }
        for (int s = 0; s < NUM_SEATS; ++s) ctx.seats[s].street_bet = 0.0;
        ctx.current_bet = 0.0;
        ctx.min_raise = cfg_.big_blind;

        if (cfg_.watch_mode) {
            std::string st_name = (st == Street::Flop) ? "FLOP" : (st == Street::Turn ? "TURN" : "RIVER");
            std::cout << "\n  --- " << st_name << " " << format_board(ctx.board)
                      << "  (Pot: $" << std::fixed << std::setprecision(0) << ctx.pot << ") ---\n";
            maybe_sleep();
        }

        int can_act_count = 0;
        for (int s = 0; s < NUM_SEATS; ++s) {
            if (!ctx.seats[s].folded && !ctx.seats[s].all_in) can_act_count++;
        }
        if (can_act_count >= 2) {
            run_betting_round(ctx, (button_seat + 1) % NUM_SEATS, vpip_flags, pfr_flags, agg_postflop_flags);
        }
    }

    settle_showdown_with_side_pots(ctx, stats, agg_postflop_flags);
}

void FivePlayerArena::run_betting_round(
    TableContext& ctx,
    int first_to_act,
    std::array<bool, NUM_SEATS>& vpip_flags,
    std::array<bool, NUM_SEATS>& pfr_flags,
    std::array<bool, NUM_SEATS>& agg_postflop_flags
) {
    std::array<bool, NUM_SEATS> has_acted{};
    int raises_this_street = 0;
    const int max_raises_per_street = 4;
    int seat = first_to_act;

    while (ctx.active_players > 1) {
        bool anyone_needs_action = false;
        for (int s = 0; s < NUM_SEATS; ++s) {
            if (!ctx.seats[s].folded && !ctx.seats[s].all_in) {
                if (!has_acted[s] || ctx.seats[s].street_bet + 1e-6 < ctx.current_bet) {
                    anyone_needs_action = true;
                    break;
                }
            }
        }
        if (!anyone_needs_action) break;

        SeatState& p = ctx.seats[seat];
        if (!p.folded && !p.all_in && (!has_acted[seat] || p.street_bet + 1e-6 < ctx.current_bet)) {
            ctx.acting_seat = seat;
            double to_call = std::min(p.stack, std::max(0.0, ctx.current_bet - p.street_bet));
            double pot_before = ctx.pot;
            double spr = DecisionEngine::compute_spr(p.stack, std::max(cfg_.big_blind, pot_before));

            PlayerDecision dec = agents_[seat]->decide(seat, ctx, rng_);

            if ((dec.kind == PlayerActionKind::Raise || dec.kind == PlayerActionKind::Bet) && raises_this_street >= max_raises_per_street) {
                dec.kind = (to_call > 0.0) ? PlayerActionKind::Call : PlayerActionKind::Check;
                dec.amount = to_call;
            }

            ActionType observed_action = ActionType::Check;
            double bet_ratio = 0.67;
            std::string action_str;

            if (dec.kind == PlayerActionKind::Fold && to_call > 1e-6) {
                p.folded = true;
                ctx.active_players--;
                observed_action = ActionType::Fold;
                action_str = "FOLDS";
            } else if (dec.kind == PlayerActionKind::Check || (dec.kind == PlayerActionKind::Fold && to_call <= 1e-6)) {
                observed_action = ActionType::Check;
                action_str = "CHECKS";
            } else if (dec.kind == PlayerActionKind::Call) {
                double put_in = std::min(p.stack, to_call);
                p.stack -= put_in;
                p.street_bet += put_in;
                p.total_hand_bet += put_in;
                ctx.pot += put_in;
                if (p.stack <= 1e-6) p.all_in = true;
                if (ctx.street == Street::Preflop) vpip_flags[seat] = true;
                observed_action = ActionType::Call;
                bet_ratio = put_in / std::max(cfg_.big_blind, pot_before);
                action_str = "CALLS $" + std::to_string(static_cast<int>(std::round(put_in))) + (p.all_in ? " (ALL-IN)" : "");
            } else {
                double target = std::max(dec.amount, ctx.current_bet + ctx.min_raise);
                double put_in = std::min(p.stack, std::max(0.0, target - p.street_bet));
                double new_street_bet = p.street_bet + put_in;
                double raise_diff = new_street_bet - ctx.current_bet;
                if (raise_diff > ctx.min_raise) ctx.min_raise = raise_diff;
                if (new_street_bet > ctx.current_bet) {
                    ctx.current_bet = new_street_bet;
                    raises_this_street++;
                }
                p.stack -= put_in;
                p.street_bet = new_street_bet;
                p.total_hand_bet += put_in;
                ctx.pot += put_in;
                if (p.stack <= 1e-6) p.all_in = true;

                if (ctx.street == Street::Preflop) {
                    vpip_flags[seat] = true;
                    pfr_flags[seat] = true;
                } else {
                    agg_postflop_flags[seat] = true;
                }
                observed_action = ActionType::BetOrRaise;
                bet_ratio = put_in / std::max(cfg_.big_blind, pot_before);
                action_str = std::string(dec.kind == PlayerActionKind::Bet ? "BETS $" : "RAISES to $")
                           + std::to_string(static_cast<int>(std::round(new_street_bet)))
                           + (p.all_in ? " (ALL-IN)" : "");
            }

            has_acted[seat] = true;

            if (cfg_.watch_mode) {
                std::cout << "    [" << position_label(seat, ctx.button_seat) << "] "
                          << std::left << std::setw(14) << p.name
                          << std::setw(22) << action_str
                          << " (Pot: $" << std::fixed << std::setprecision(0) << ctx.pot
                          << ", Stack: $" << p.stack << ")\n";
                if (!dec.thought_log.empty()) {
                    std::cout << "          " << dec.thought_log << "\n";
                }
                maybe_sleep();
            }

            for (int obs = 0; obs < NUM_SEATS; ++obs) {
                agents_[obs]->on_opponent_action(seat, observed_action, ctx.street, ctx.board, bet_ratio, spr);
            }
        }
        seat = (seat + 1) % NUM_SEATS;
    }
}

void FivePlayerArena::settle_showdown_with_side_pots(
    TableContext& ctx,
    std::array<SeatStats, NUM_SEATS>& stats,
    const std::array<bool, NUM_SEATS>& agg_postflop_flags
) {
    std::array<double, NUM_SEATS> payouts{};

    if (ctx.active_players == 1) {
        int winner = -1;
        for (int s = 0; s < NUM_SEATS; ++s) {
            if (!ctx.seats[s].folded) {
                winner = s;
                break;
            }
        }
        assert(winner != -1);
        payouts[winner] = ctx.pot;
        if (cfg_.watch_mode) {
            std::cout << "\n  >>> RESULT: " << ctx.seats[winner].name
                      << " wins $" << std::fixed << std::setprecision(0) << ctx.pot
                      << " uncontested (everyone folded).\n";
        }
    } else {
        std::array<uint32_t, NUM_SEATS> scores{};
        for (int s = 0; s < NUM_SEATS; ++s) {
            if (!ctx.seats[s].folded) {
                stats[s].showdowns_reached++;
                CardMask mask = mask_of(ctx.seats[s].hole[0]) | mask_of(ctx.seats[s].hole[1]);
                for (Card b : ctx.board) mask |= mask_of(b);
                scores[s] = HandEvaluator::evaluate_mask(mask);

                for (int obs = 0; obs < NUM_SEATS; ++obs) {
                    agents_[obs]->on_showdown_reveal(s, ctx.seats[s].hole, ctx.board, agg_postflop_flags[s]);
                }
            }
        }

        std::vector<double> levels;
        for (int s = 0; s < NUM_SEATS; ++s) {
            if (ctx.seats[s].total_hand_bet > 1e-6) {
                levels.push_back(ctx.seats[s].total_hand_bet);
            }
        }
        std::sort(levels.begin(), levels.end());
        levels.erase(std::unique(levels.begin(), levels.end(),
            [](double a, double b) { return std::abs(a - b) < 1e-6; }), levels.end());

        double prev_level = 0.0;
        for (double lvl : levels) {
            double slice_pot = 0.0;
            std::vector<int> eligible;
            for (int s = 0; s < NUM_SEATS; ++s) {
                double contrib = std::max(0.0, std::min(ctx.seats[s].total_hand_bet, lvl) - prev_level);
                slice_pot += contrib;
                if (!ctx.seats[s].folded && ctx.seats[s].total_hand_bet + 1e-6 >= lvl) {
                    eligible.push_back(s);
                }
            }
            prev_level = lvl;
            if (slice_pot <= 1e-6 || eligible.empty()) continue;

            uint32_t best_score = 0;
            for (int s : eligible) best_score = std::max(best_score, scores[s]);

            std::vector<int> winners;
            for (int s : eligible) {
                if (scores[s] == best_score) winners.push_back(s);
            }
            double share = slice_pot / static_cast<double>(winners.size());
            for (int w : winners) {
                payouts[w] += share;
            }
        }

        if (cfg_.watch_mode) {
            std::cout << "\n  >>> SHOWDOWN " << format_board(ctx.board) << ":\n";
            for (int s = 0; s < NUM_SEATS; ++s) {
                if (!ctx.seats[s].folded) {
                    std::string cat = category_name(HandEvaluator::category_of(scores[s]), scores[s]);
                    std::cout << "    * " << std::left << std::setw(14) << ctx.seats[s].name
                              << "[" << card_to_string(ctx.seats[s].hole[0]) << " "
                              << card_to_string(ctx.seats[s].hole[1]) << "] -> "
                              << std::setw(18) << cat;
                    if (payouts[s] > 0.0) {
                        std::cout << "  WINS $" << std::fixed << std::setprecision(2) << payouts[s];
                    }
                    std::cout << "\n";
                }
            }
        }

        for (int s = 0; s < NUM_SEATS; ++s) {
            if (!ctx.seats[s].folded && payouts[s] > 0.0) {
                stats[s].showdowns_won++;
            }
        }
    }

    double total_paid = std::accumulate(payouts.begin(), payouts.end(), 0.0);
    assert(std::abs(total_paid - ctx.pot) < 1e-5);

    for (int s = 0; s < NUM_SEATS; ++s) {
        double net = payouts[s] - ctx.seats[s].total_hand_bet;
        stats[s].total_profit += net;
        stats[s].sum_sq_profit += net * net;
    }
}

void FivePlayerArena::print_scoreboard(const std::array<SeatStats, NUM_SEATS>& stats, double big_blind) {
    std::cout << "\n====================================================================================================\n"
              << "  5-PLAYER ARENA FINAL SCOREBOARD (Blinds: $" << std::fixed << std::setprecision(0)
              << (big_blind / 2.0) << "/$" << big_blind << ", Hands: " << stats[0].hands_played << ")\n"
              << "====================================================================================================\n";
    std::cout << "  " << std::left << std::setw(14) << "Player"
              << std::setw(19) << "Archetype"
              << std::right << std::setw(11) << "Net ($)"
              << std::setw(12) << "BB/100"
              << std::setw(14) << "95% CI (BB)"
              << std::setw(10) << "VPIP%"
              << std::setw(10) << "PFR%"
              << std::setw(10) << "W$SD%\n"
              << "  --------------------------------------------------------------------------------------------------\n";

    double zero_sum_check = 0.0;
    for (const auto& st : stats) {
        zero_sum_check += st.total_profit;
        double n = static_cast<double>(std::max<uint64_t>(1, st.hands_played));
        double mean_dollars = st.total_profit / n;
        double var_dollars = std::max(0.0, (st.sum_sq_profit / n) - mean_dollars * mean_dollars);
        double se_bb100 = (std::sqrt(var_dollars) / std::sqrt(n)) / big_blind * 100.0;
        double ci95_bb100 = 1.96 * se_bb100;
        double bb100 = (st.total_profit / big_blind) / (n / 100.0);
        double vpip = 100.0 * static_cast<double>(st.vpip_hands) / n;
        double pfr = 100.0 * static_cast<double>(st.pfr_hands) / n;
        double wsd = (st.showdowns_reached > 0)
            ? (100.0 * static_cast<double>(st.showdowns_won) / static_cast<double>(st.showdowns_reached))
            : 0.0;

        std::cout << "  " << std::left << std::setw(14) << st.name
                  << std::setw(19) << st.archetype
                  << std::right << std::fixed << std::setprecision(1)
                  << std::setw(11) << st.total_profit
                  << std::setw(12) << bb100
                  << "  +/-" << std::setw(7) << ci95_bb100
                  << std::setw(10) << vpip
                  << std::setw(10) << pfr
                  << std::setw(10) << wsd << "\n";
    }
    std::cout << "  --------------------------------------------------------------------------------------------------\n"
              << "  Zero-Sum Table Conservation Check (Sum of Net Profit): $" << std::setprecision(2) << zero_sum_check << "\n";
}

} // namespace poker