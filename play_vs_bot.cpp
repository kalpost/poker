#include "poker_types.hpp"
#include "equity_engine.hpp"
#include "bayesian_range.hpp"
#include "decision_engine.hpp"
#include "arena.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace poker;

namespace {

std::string format_cards(const std::vector<Card>& cards) {
    if (cards.empty()) return "[]";
    std::string s = "[";
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i > 0) s += " ";
        s += card_to_string(cards[i]);
    }
    s += "]";
    return s;
}

std::string format_hole(const std::array<Card, 2>& h) {
    return "[" + card_to_string(h[0]) + " " + card_to_string(h[1]) + "]";
}

// Create a strict information-hidden copy of TableContext for the bot:
// zeroes out the human's hole cards so the bot physically cannot peek.
TableContext sanitize_for_bot(const TableContext& full_ctx, int human_seat) {
    TableContext clean = full_ctx;
    clean.seats[human_seat].hole = {0, 0};
    return clean;
}

PlayerDecision prompt_human_action(
    const TableContext& ctx,
    int human_seat,
    bool& user_quit
) {
    const SeatState& me = ctx.seats[human_seat];
    double to_call = std::min(me.stack, std::max(0.0, ctx.current_bet - me.street_bet));
    double min_raise_total = ctx.current_bet + std::max(ctx.min_raise, ctx.big_blind);
    double max_total = me.street_bet + me.stack;
    bool can_raise = (me.stack > to_call + 1e-6);

    while (true) {
        std::cout << "\n  Your turn (" << format_hole(me.hole)
                  << " | Stack: $" << std::fixed << std::setprecision(0) << me.stack
                  << " | Pot: $" << ctx.pot << ")\n";
        if (to_call <= 1e-6) {
            std::cout << "  Actions: [k] Check  |  [b <amt>] Bet (min $" << ctx.big_blind
                      << ", max $" << me.stack << ")  |  [a] All-In  |  [q] Quit\n  > ";
        } else {
            std::cout << "  To call: $" << to_call << "  |  Actions: [f] Fold  |  [c] Call $" << to_call;
            if (can_raise) {
                std::cout << "  |  [r <total>] Raise to (min $" << std::min(max_total, min_raise_total)
                          << ", max $" << max_total << ")  |  [a] All-In";
            }
            std::cout << "  |  [q] Quit\n  > ";
        }

        std::string line;
        if (!std::getline(std::cin, line)) {
            user_quit = true;
            return {PlayerActionKind::Fold, 0.0, ""};
        }

        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd.empty()) continue;

        char ch = static_cast<char>(std::tolower(static_cast<unsigned char>(cmd[0])));
        if (ch == 'q') {
            user_quit = true;
            return {PlayerActionKind::Fold, 0.0, ""};
        }

        if (to_call <= 1e-6) {
            if (ch == 'k' || ch == 'c') {
                return {PlayerActionKind::Check, 0.0, ""};
            }
            if (ch == 'a') {
                return {PlayerActionKind::Bet, max_total, ""};
            }
            if (ch == 'b' || ch == 'r') {
                double amt = 0.0;
                if (!(iss >> amt)) {
                    std::cout << "  Please enter a bet amount, e.g. 'b 25'.\n";
                    continue;
                }
                if (amt < ctx.big_blind && amt < me.stack - 1e-6) {
                    std::cout << "  Minimum bet is $" << ctx.big_blind << " (or all-in $" << me.stack << ").\n";
                    continue;
                }
                amt = std::min(amt, me.stack);
                return {PlayerActionKind::Bet, me.street_bet + amt, ""};
            }
        } else {
            if (ch == 'f') {
                return {PlayerActionKind::Fold, 0.0, ""};
            }
            if (ch == 'c') {
                return {PlayerActionKind::Call, to_call, ""};
            }
            if (ch == 'a' && can_raise) {
                return {PlayerActionKind::Raise, max_total, ""};
            }
            if ((ch == 'r' || ch == 'b') && can_raise) {
                double total = 0.0;
                if (!(iss >> total)) {
                    std::cout << "  Please enter a raise-to total, e.g. 'r " << std::min(max_total, min_raise_total) << "'.\n";
                    continue;
                }
                double eff_min = std::min(max_total, min_raise_total);
                if (total < eff_min - 1e-6) {
                    std::cout << "  Minimum raise-to is $" << eff_min << ".\n";
                    continue;
                }
                total = std::min(total, max_total);
                return {PlayerActionKind::Raise, total, ""};
            }
        }
        std::cout << "  Invalid input. Try again.\n";
    }
}

} // anonymous namespace

int main(int argc, char* argv[]) {
    double starting_stack = 1000.0;
    double sb = 5.0;
    double bb = 10.0;
    bool show_posthand_math = false;
    uint64_t seed = std::random_device{}();

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--stack" && i + 1 < argc) starting_stack = std::stod(argv[++i]);
        else if (arg == "--sb" && i + 1 < argc) sb = std::stod(argv[++i]);
        else if (arg == "--bb" && i + 1 < argc) bb = std::stod(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (arg == "--posthand-math") show_posthand_math = true;
    }

    const int HUMAN = 0;
    const int BOT = 1;

    std::mt19937_64 rng(seed);
    BayesianEVBot bot("Hero_BayesBot", /*mc_trials=*/1500);

    double stacks[2] = {starting_stack, starting_stack};
    const double total_chips_in_play = stacks[HUMAN] + stacks[BOT];

    std::cout << "================================================================================\n"
              << "  HEADS-UP NO-LIMIT TEXAS HOLD'EM: YOU vs. Hero_BayesBot\n"
              << "  Starting Stacks: $" << std::fixed << std::setprecision(0) << starting_stack
              << " each (NO REFILLS)  |  Blinds: $" << sb << "/$" << bb << "\n"
              << "  Strict Hidden Info: Bot cards hidden until showdown; your cards hidden from bot.\n"
              << "================================================================================\n";

    uint64_t hand_num = 0;
    bool user_quit = false;

    while (!user_quit && stacks[HUMAN] > 1e-6 && stacks[BOT] > 1e-6) {
        hand_num++;
        int btn = (hand_num % 2 == 1) ? HUMAN : BOT; // In Heads-Up, Button = Small Blind
        int bb_seat = 1 - btn;

        // Shuffle 52-card deck
        std::array<Card, 52> deck;
        std::iota(deck.begin(), deck.end(), 0);
        std::shuffle(deck.begin(), deck.end(), rng);

        TableContext ctx;
        ctx.street = Street::Preflop;
        ctx.big_blind = bb;
        ctx.button_seat = btn;
        ctx.active_players = 2;

        // Populate seats 0 (Human) and 1 (Bot); seats 2..4 inactive/folded
        for (int s = 0; s < NUM_SEATS; ++s) {
            ctx.seats[s].seat_id = s;
            ctx.seats[s].folded = (s >= 2);
            ctx.seats[s].all_in = false;
            ctx.seats[s].stack = (s < 2) ? stacks[s] : 0.0;
            ctx.seats[s].street_bet = 0.0;
            ctx.seats[s].total_hand_bet = 0.0;
        }
        ctx.seats[HUMAN].name = "You";
        ctx.seats[HUMAN].archetype = "Human";
        ctx.seats[HUMAN].hole = {deck[0], deck[1]};

        ctx.seats[BOT].name = bot.name();
        ctx.seats[BOT].archetype = bot.archetype();
        ctx.seats[BOT].hole = {deck[2], deck[3]};
        int deck_idx = 4;

        // Post Heads-Up blinds (BTN posts SB, other posts BB)
        double sb_post = std::min(ctx.seats[btn].stack, sb);
        ctx.seats[btn].stack -= sb_post;
        ctx.seats[btn].street_bet = sb_post;
        ctx.seats[btn].total_hand_bet = sb_post;
        if (ctx.seats[btn].stack <= 1e-6) ctx.seats[btn].all_in = true;

        double bb_post = std::min(ctx.seats[bb_seat].stack, bb);
        ctx.seats[bb_seat].stack -= bb_post;
        ctx.seats[bb_seat].street_bet = bb_post;
        ctx.seats[bb_seat].total_hand_bet = bb_post;
        if (ctx.seats[bb_seat].stack <= 1e-6) ctx.seats[bb_seat].all_in = true;

        ctx.pot = sb_post + bb_post;
        ctx.current_bet = std::max(sb_post, bb_post);
        ctx.min_raise = bb;

        // Notify bot with sanitized context (human hole cards zeroed)
        bot.on_hand_start(BOT, sanitize_for_bot(ctx, HUMAN));

        std::cout << "\n================================================================================\n"
                  << "  HAND #" << hand_num
                  << "  |  You: $" << std::fixed << std::setprecision(0) << stacks[HUMAN]
                  << (btn == HUMAN ? " [BTN/SB]" : " [BB]")
                  << "  |  " << bot.name() << ": $" << stacks[BOT]
                  << (btn == BOT ? " [BTN/SB]" : " [BB]") << "\n"
                  << "================================================================================\n"
                  << "  Your Hole Cards: " << format_hole(ctx.seats[HUMAN].hole)
                  << "    |    " << bot.name() << ": [?? ??]\n"
                  << "\n  --- PREFLOP (Pot: $" << ctx.pot << ") ---\n";

        std::vector<std::string> bot_thoughts_this_hand;
        bool human_agg_postflop = false;

        auto run_hu_street = [&](int first_to_act) {
            std::array<bool, 2> acted = {false, false};
            int raises = 0;
            int actor = first_to_act;

            while (!user_quit && ctx.active_players > 1) {
                bool done = true;
                for (int s = 0; s < 2; ++s) {
                    if (!ctx.seats[s].folded && !ctx.seats[s].all_in) {
                        if (!acted[s] || ctx.seats[s].street_bet + 1e-6 < ctx.current_bet) {
                            done = false;
                            break;
                        }
                    }
                }
                if (done) break;

                SeatState& p = ctx.seats[actor];
                if (!p.folded && !p.all_in && (!acted[actor] || p.street_bet + 1e-6 < ctx.current_bet)) {
                    ctx.acting_seat = actor;
                    double to_call = std::min(p.stack, std::max(0.0, ctx.current_bet - p.street_bet));
                    double pot_before = ctx.pot;
                    double eff_stack = std::min(ctx.seats[HUMAN].stack, ctx.seats[BOT].stack);
                    double spr = DecisionEngine::compute_spr(eff_stack, std::max(bb, pot_before));

                    PlayerDecision dec;
                    if (actor == HUMAN) {
                        dec = prompt_human_action(ctx, HUMAN, user_quit);
                        if (user_quit) return;
                    } else {
                        dec = bot.decide(BOT, sanitize_for_bot(ctx, HUMAN), rng);
                        if (!dec.thought_log.empty()) {
                            bot_thoughts_this_hand.push_back(dec.thought_log);
                        }
                        // Prevent infinite re-raise loops
                        if ((dec.kind == PlayerActionKind::Raise || dec.kind == PlayerActionKind::Bet) && raises >= 4) {
                            dec.kind = (to_call > 0.0) ? PlayerActionKind::Call : PlayerActionKind::Check;
                            dec.amount = to_call;
                        }
                    }

                    ActionType obs_action = ActionType::Check;
                    double bet_ratio = 0.67;

                    if (dec.kind == PlayerActionKind::Fold && to_call > 1e-6) {
                        p.folded = true;
                        ctx.active_players--;
                        obs_action = ActionType::Fold;
                        std::cout << "    " << p.name << " FOLDS.\n";
                    } else if (dec.kind == PlayerActionKind::Check || (dec.kind == PlayerActionKind::Fold && to_call <= 1e-6)) {
                        obs_action = ActionType::Check;
                        std::cout << "    " << p.name << " CHECKS.\n";
                    } else if (dec.kind == PlayerActionKind::Call) {
                        double put_in = std::min(p.stack, to_call);
                        p.stack -= put_in;
                        p.street_bet += put_in;
                        p.total_hand_bet += put_in;
                        ctx.pot += put_in;
                        if (p.stack <= 1e-6) p.all_in = true;
                        obs_action = ActionType::Call;
                        bet_ratio = put_in / std::max(bb, pot_before);
                        std::cout << "    " << p.name << " CALLS $" << put_in
                                  << (p.all_in ? " (ALL-IN)" : "") << "  (Pot: $" << ctx.pot << ")\n";
                    } else {
                        double target = std::max(dec.amount, ctx.current_bet + ctx.min_raise);
                        double put_in = std::min(p.stack, std::max(0.0, target - p.street_bet));
                        double new_street_bet = p.street_bet + put_in;
                        double raise_diff = new_street_bet - ctx.current_bet;
                        if (raise_diff > ctx.min_raise) ctx.min_raise = raise_diff;
                        if (new_street_bet > ctx.current_bet) {
                            ctx.current_bet = new_street_bet;
                            raises++;
                        }
                        p.stack -= put_in;
                        p.street_bet = new_street_bet;
                        p.total_hand_bet += put_in;
                        ctx.pot += put_in;
                        if (p.stack <= 1e-6) p.all_in = true;
                        if (actor == HUMAN && ctx.street != Street::Preflop) human_agg_postflop = true;
                        obs_action = ActionType::BetOrRaise;
                        bet_ratio = put_in / std::max(bb, pot_before);
                        std::cout << "    " << p.name
                                  << (dec.kind == PlayerActionKind::Bet ? " BETS $" : " RAISES to $")
                                  << new_street_bet << (p.all_in ? " (ALL-IN)" : "")
                                  << "  (Pot: $" << ctx.pot << ")\n";
                    }

                    acted[actor] = true;
                    if (actor == HUMAN) {
                        bot.on_opponent_action(HUMAN, obs_action, ctx.street, ctx.board, bet_ratio, spr);
                    }
                }
                actor = 1 - actor;
            }

            // Refund any uncalled excess chips if one player went all-in for less
            double diff = ctx.seats[HUMAN].total_hand_bet - ctx.seats[BOT].total_hand_bet;
            if (ctx.active_players == 2 && std::abs(diff) > 1e-6) {
                if (diff > 0.0) {
                    ctx.seats[HUMAN].total_hand_bet -= diff;
                    ctx.seats[HUMAN].stack += diff;
                    ctx.pot -= diff;
                } else {
                    double excess = -diff;
                    ctx.seats[BOT].total_hand_bet -= excess;
                    ctx.seats[BOT].stack += excess;
                    ctx.pot -= excess;
                }
            }
        };

        // Preflop: Heads-Up BTN (SB) acts first!
        run_hu_street(btn);
        if (user_quit) break;

        // Postflop: Heads-Up BB acts first!
        const std::array<std::pair<Street, int>, 3> postflop = {{
            {Street::Flop, 3},
            {Street::Turn, 1},
            {Street::River, 1}
        }};

        for (const auto& [st, cnt] : postflop) {
            if (ctx.active_players <= 1 || user_quit) break;
            ctx.street = st;
            for (int i = 0; i < cnt; ++i) ctx.board.push_back(deck[deck_idx++]);
            ctx.seats[HUMAN].street_bet = 0.0;
            ctx.seats[BOT].street_bet = 0.0;
            ctx.current_bet = 0.0;
            ctx.min_raise = bb;

            std::string st_name = (st == Street::Flop) ? "FLOP" : (st == Street::Turn ? "TURN" : "RIVER");
            std::cout << "\n  --- " << st_name << " " << format_cards(ctx.board)
                      << "  (Pot: $" << ctx.pot << ") ---\n";

            if (!ctx.seats[HUMAN].all_in && !ctx.seats[BOT].all_in) {
                run_hu_street(bb_seat);
            }
        }
        if (user_quit) break;

        // Settlement
        if (ctx.active_players == 1) {
            int winner = ctx.seats[HUMAN].folded ? BOT : HUMAN;
            ctx.seats[winner].stack += ctx.pot;
            std::cout << "\n  >>> RESULT: " << ctx.seats[winner].name
                      << " wins $" << ctx.pot << " uncontested!\n";
        } else {
            CardMask b_mask = 0;
            for (Card c : ctx.board) b_mask |= mask_of(c);
            uint32_t h_score = HandEvaluator::evaluate_mask(mask_of(ctx.seats[HUMAN].hole[0]) | mask_of(ctx.seats[HUMAN].hole[1]) | b_mask);
            uint32_t b_score = HandEvaluator::evaluate_mask(mask_of(ctx.seats[BOT].hole[0]) | mask_of(ctx.seats[BOT].hole[1]) | b_mask);

            std::string h_cat = category_name(HandEvaluator::category_of(h_score), h_score);
            std::string b_cat = category_name(HandEvaluator::category_of(b_score), b_score);

            std::cout << "\n  >>> SHOWDOWN " << format_cards(ctx.board) << ":\n"
                      << "    * You           " << format_hole(ctx.seats[HUMAN].hole) << " -> " << h_cat << "\n"
                      << "    * " << std::left << std::setw(14) << bot.name()
                      << format_hole(ctx.seats[BOT].hole) << " -> " << b_cat << "\n";

            if (h_score > b_score) {
                ctx.seats[HUMAN].stack += ctx.pot;
                std::cout << "  >>> YOU WIN $" << ctx.pot << "!\n";
            } else if (b_score > h_score) {
                ctx.seats[BOT].stack += ctx.pot;
                std::cout << "  >>> " << bot.name() << " WINS $" << ctx.pot << "!\n";
            } else {
                double half = ctx.pot / 2.0;
                ctx.seats[HUMAN].stack += half;
                ctx.seats[BOT].stack += half;
                std::cout << "  >>> SPLIT POT! Each player receives $" << half << ".\n";
            }

            // Let bot learn from revealed showdown hand
            bot.on_showdown_reveal(HUMAN, ctx.seats[HUMAN].hole, ctx.board, human_agg_postflop);
        }

        // Persist stacks (no refills!) and assert chip conservation
        stacks[HUMAN] = ctx.seats[HUMAN].stack;
        stacks[BOT] = ctx.seats[BOT].stack;
        assert(std::abs((stacks[HUMAN] + stacks[BOT]) - total_chips_in_play) < 1e-5);

        if (show_posthand_math && !bot_thoughts_this_hand.empty()) {
            std::cout << "\n  [Post-Hand Bot Math Log (hidden during play)]:\n";
            for (const auto& t : bot_thoughts_this_hand) {
                std::cout << "    " << t << "\n";
            }
        }
    }

    std::cout << "\n================================================================================\n"
              << "  MATCH OVER AFTER " << hand_num << " HANDS\n"
              << "  Final Stacks -> You: $" << std::fixed << std::setprecision(0) << stacks[HUMAN]
              << "  |  " << bot.name() << ": $" << stacks[BOT] << "\n";
    if (stacks[BOT] <= 1e-6) {
        std::cout << "  YOU BUSTED THE BOT! Nice play.\n";
    } else if (stacks[HUMAN] <= 1e-6) {
        std::cout << "  Hero_BayesBot stacked you! Time to study its lines.\n";
    }
    const auto& tr = bot.trackers()[HUMAN];
    std::cout << "  Bot's Learned Profile of You -> Est. VPIP: " << std::setprecision(1)
              << (tr.estimated_vpip() * 100.0) << "% | Est. Aggression: "
              << (tr.estimated_aggression() * 100.0) << "% | Est. Bluff Rate: "
              << (tr.estimated_bluff_rate() * 100.0) << "%\n"
              << "================================================================================\n";

    return 0;
}