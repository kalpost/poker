#include "poker_types.hpp"
#include "equity_engine.hpp"
#include "bayesian_range.hpp"
#include "decision_engine.hpp"
#include "arena.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace poker;

namespace {

constexpr int SLUMBOT_SB = 50;
constexpr int SLUMBOT_BB = 100;
constexpr int SLUMBOT_STACK = 20000; // 200 BB

struct ParsedSlumbotState {
    int street = 0;                 // 0=Preflop, 1=Flop, 2=Turn, 3=River
    int next_pos = 1;               // 0=BB, 1=BTN/SB, -1=terminal
    int street_last_bet_to = SLUMBOT_BB;
    int total_last_bet_to = SLUMBOT_BB;
    int last_bet_size = SLUMBOT_BB - SLUMBOT_SB;
    int last_bettor = 0;            // 0=BB posted big blind initially
    int committed[2] = {SLUMBOT_BB, SLUMBOT_SB};
    int street_bet[2] = {SLUMBOT_BB, SLUMBOT_SB};
    bool ok = true;
    std::string error;

    struct Event {
        int actor_pos;
        ActionType action;
        Street street;
        double bet_to_pot_ratio;
        double spr;
    };
    std::vector<Event> events;
};

ParsedSlumbotState parse_slumbot_action(const std::string& action) {
    ParsedSlumbotState st;
    bool check_or_call_ends_street = false;
    size_t i = 0;
    const size_t sz = action.size();

    while (i < sz) {
        if (st.street >= 4) {
            st.ok = false;
            st.error = "Exceeded 4 streets";
            return st;
        }
        char c = action[i++];
        if (c == '/') {
            continue;
        }

        int actor = st.next_pos;
        double pot_before = static_cast<double>(st.committed[0] + st.committed[1]);
        double eff_stack = static_cast<double>(SLUMBOT_STACK - std::max(st.committed[0], st.committed[1]));
        double spr = DecisionEngine::compute_spr(eff_stack, std::max<double>(SLUMBOT_BB, pot_before));

        if (c == 'k') {
            st.events.push_back({actor, ActionType::Check, static_cast<Street>(st.street), 0.0, spr});
            if (check_or_call_ends_street) {
                if (st.street < 3 && i < sz && action[i] == '/') ++i;
                if (st.street == 3) {
                    st.next_pos = -1;
                } else {
                    st.street++;
                    st.next_pos = 0; // BB acts first postflop
                    st.street_last_bet_to = 0;
                    st.street_bet[0] = 0;
                    st.street_bet[1] = 0;
                    st.last_bet_size = 0;
                    st.last_bettor = -1;
                    check_or_call_ends_street = false;
                }
            } else {
                st.next_pos = (st.next_pos + 1) % 2;
                check_or_call_ends_street = true;
            }
        } else if (c == 'c') {
            int put_in = std::max(0, st.street_last_bet_to - st.street_bet[actor]);
            st.street_bet[actor] += put_in;
            st.committed[actor] += put_in;
            double ratio = static_cast<double>(put_in) / std::max<double>(SLUMBOT_BB, pot_before);
            st.events.push_back({actor, ActionType::Call, static_cast<Street>(st.street), ratio, spr});

            if (st.total_last_bet_to >= SLUMBOT_STACK) {
                st.street = 3;
                st.next_pos = -1;
                st.last_bet_size = 0;
                return st;
            }

            if (check_or_call_ends_street) {
                if (st.street < 3 && i < sz && action[i] == '/') ++i;
                if (st.street == 3) {
                    st.next_pos = -1;
                } else {
                    st.street++;
                    st.next_pos = 0;
                    st.street_last_bet_to = 0;
                    st.street_bet[0] = 0;
                    st.street_bet[1] = 0;
                    st.last_bet_size = 0;
                    st.last_bettor = -1;
                    check_or_call_ends_street = false;
                }
            } else {
                // Preflop SB limp: BB still gets option to check or raise
                st.next_pos = (st.next_pos + 1) % 2;
                check_or_call_ends_street = true;
                st.last_bet_size = 0;
                st.last_bettor = -1;
            }
        } else if (c == 'f') {
            st.events.push_back({actor, ActionType::Fold, static_cast<Street>(st.street), 0.0, spr});
            st.next_pos = -1;
            return st;
        } else if (c == 'b') {
            size_t j = i;
            while (i < sz && action[i] >= '0' && action[i] <= '9') ++i;
            if (i == j) {
                st.ok = false;
                st.error = "Missing bet amount";
                return st;
            }
            int new_street_bet_to = std::stoi(action.substr(j, i - j));
            int new_bet_size = new_street_bet_to - st.street_last_bet_to;
            int put_in = std::max(0, new_street_bet_to - st.street_bet[actor]);

            st.street_bet[actor] = new_street_bet_to;
            st.committed[actor] += put_in;
            st.last_bet_size = new_bet_size;
            st.street_last_bet_to = new_street_bet_to;
            st.total_last_bet_to = st.committed[actor];
            st.last_bettor = actor;
            st.next_pos = (st.next_pos + 1) % 2;
            check_or_call_ends_street = true;

            double ratio = static_cast<double>(put_in) / std::max<double>(SLUMBOT_BB, pot_before);
            st.events.push_back({actor, ActionType::BetOrRaise, static_cast<Street>(st.street), ratio, spr});
        } else {
            st.ok = false;
            st.error = std::string("Unexpected char: ") + c;
            return st;
        }
    }
    return st;
}

} // anonymous namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    // Seat 0 = Slumbot (opponent), Seat 1 = Hero_BayesBot (us)
    constexpr int VILLAIN_SEAT = 0;
    constexpr int HERO_SEAT = 1;

    BayesianEVBot bot("Hero_BayesBot", /*mc_trials=*/1000);
    std::mt19937_64 rng(std::random_device{}());

    size_t processed_events = 0;
    std::string line;

    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;

        if (cmd == "QUIT") {
            break;
        } else if (cmd == "NEW_HAND") {
            int client_pos = 0;
            std::string c1_str, c2_str;
            iss >> client_pos >> c1_str >> c2_str;

            TableContext init_ctx;
            init_ctx.street = Street::Preflop;
            init_ctx.big_blind = SLUMBOT_BB;
            init_ctx.pot = SLUMBOT_SB + SLUMBOT_BB;
            init_ctx.active_players = 2;
            for (int s = 0; s < NUM_SEATS; ++s) {
                init_ctx.seats[s].seat_id = s;
                init_ctx.seats[s].folded = (s >= 2);
                init_ctx.seats[s].stack = (s < 2) ? SLUMBOT_STACK : 0.0;
            }
            init_ctx.seats[VILLAIN_SEAT].name = "Slumbot";
            init_ctx.seats[HERO_SEAT].name = "Hero_BayesBot";
            init_ctx.seats[HERO_SEAT].hole = {parse_card(c1_str), parse_card(c2_str)};

            bot.on_hand_start(HERO_SEAT, init_ctx);
            processed_events = 0;
            std::cout << "OK\n" << std::flush;
        } else if (cmd == "DECIDE") {
            int client_pos = 0;
            std::string c1_str, c2_str, board_str, action_str;
            iss >> client_pos >> c1_str >> c2_str >> board_str >> action_str;
            if (board_str == "-") board_str.clear();
            if (action_str == "-") action_str.clear();

            std::vector<Card> board = board_str.empty() ? std::vector<Card>{} : parse_cards(board_str);
            ParsedSlumbotState ps = parse_slumbot_action(action_str);
            if (!ps.ok) {
                std::cout << "k | [ParseError: " << ps.error << "]\n" << std::flush;
                continue;
            }

            // Replay any new Slumbot actions into BayesianRangeEstimator
            while (processed_events < ps.events.size()) {
                const auto& ev = ps.events[processed_events++];
                if (ev.actor_pos != client_pos) {
                    // Use board prefix appropriate for that street
                    size_t b_len = 0;
                    if (ev.street == Street::Flop) b_len = std::min<size_t>(3, board.size());
                    else if (ev.street == Street::Turn) b_len = std::min<size_t>(4, board.size());
                    else if (ev.street == Street::River) b_len = std::min<size_t>(5, board.size());
                    std::vector<Card> sub_board(board.begin(), board.begin() + b_len);
                    bot.on_opponent_action(VILLAIN_SEAT, ev.action, ev.street, sub_board, ev.bet_to_pot_ratio, ev.spr);
                }
            }

            int villain_pos = 1 - client_pos;
            TableContext ctx;
            ctx.street = static_cast<Street>(ps.street);
            ctx.board = board;
            ctx.big_blind = SLUMBOT_BB;
            ctx.pot = static_cast<double>(ps.committed[0] + ps.committed[1]);
            ctx.current_bet = static_cast<double>(ps.street_last_bet_to);
            ctx.min_raise = static_cast<double>(std::max(SLUMBOT_BB, ps.last_bet_size));
            ctx.active_players = 2;
            ctx.acting_seat = HERO_SEAT;
            ctx.button_seat = (client_pos == 1) ? HERO_SEAT : VILLAIN_SEAT;

            for (int s = 0; s < NUM_SEATS; ++s) {
                ctx.seats[s].seat_id = s;
                ctx.seats[s].folded = (s >= 2);
                ctx.seats[s].all_in = false;
                ctx.seats[s].stack = 0.0;
            }

            ctx.seats[VILLAIN_SEAT].name = "Slumbot";
            ctx.seats[VILLAIN_SEAT].stack = static_cast<double>(SLUMBOT_STACK - ps.committed[villain_pos]);
            ctx.seats[VILLAIN_SEAT].street_bet = static_cast<double>(ps.street_bet[villain_pos]);
            ctx.seats[VILLAIN_SEAT].total_hand_bet = static_cast<double>(ps.committed[villain_pos]);

            ctx.seats[HERO_SEAT].name = "Hero_BayesBot";
            ctx.seats[HERO_SEAT].hole = {parse_card(c1_str), parse_card(c2_str)};
            ctx.seats[HERO_SEAT].stack = static_cast<double>(SLUMBOT_STACK - ps.committed[client_pos]);
            ctx.seats[HERO_SEAT].street_bet = static_cast<double>(ps.street_bet[client_pos]);
            ctx.seats[HERO_SEAT].total_hand_bet = static_cast<double>(ps.committed[client_pos]);

            PlayerDecision dec = bot.decide(HERO_SEAT, ctx, rng);

            // Convert decision into exact legal Slumbot incremental action string
            int to_call = std::max(0, ps.street_last_bet_to - ps.street_bet[client_pos]);
            int prev_streets_committed = ps.committed[client_pos] - ps.street_bet[client_pos];
            int max_street_bet_to = SLUMBOT_STACK - prev_streets_committed;
            int min_bet_increment = std::max(SLUMBOT_BB, ps.last_bet_size);
            int min_street_bet_to = std::min(max_street_bet_to, ps.street_last_bet_to + min_bet_increment);

            std::string incr;
            if (to_call == 0) {
                if ((dec.kind == PlayerActionKind::Bet || dec.kind == PlayerActionKind::Raise) &&
                    max_street_bet_to > ps.street_last_bet_to) {
                    int bet_to = static_cast<int>(std::round(dec.amount));
                    bet_to = std::clamp(bet_to, min_street_bet_to, max_street_bet_to);
                    incr = "b" + std::to_string(bet_to);
                } else {
                    incr = "k";
                }
            } else {
                if (dec.kind == PlayerActionKind::Fold) {
                    incr = "f";
                } else if (dec.kind == PlayerActionKind::Raise && max_street_bet_to > ps.street_last_bet_to) {
                    int bet_to = static_cast<int>(std::round(dec.amount));
                    bet_to = std::clamp(bet_to, min_street_bet_to, max_street_bet_to);
                    incr = "b" + std::to_string(bet_to);
                } else {
                    incr = "c";
                }
            }

            std::cout << incr << " | " << dec.thought_log << "\n" << std::flush;
        } else if (cmd == "SHOWDOWN") {
            std::string v1, v2, board_str;
            int was_agg = 0;
            iss >> v1 >> v2 >> board_str >> was_agg;
            if (board_str != "-" && board_str.size() >= 6) {
                std::array<Card, 2> v_hole = {parse_card(v1), parse_card(v2)};
                bot.on_showdown_reveal(VILLAIN_SEAT, v_hole, parse_cards(board_str), was_agg != 0);
            }
            std::cout << "OK\n" << std::flush;
        } else if (cmd == "STATS") {
            const auto& tr = bot.trackers()[VILLAIN_SEAT];
            std::cout << std::fixed << std::setprecision(1)
                      << "VPIP=" << (tr.estimated_vpip() * 100.0)
                      << "% AGG=" << (tr.estimated_aggression() * 100.0)
                      << "% BLUFF=" << (tr.estimated_bluff_rate() * 100.0) << "%\n" << std::flush;
        }
    }

    return 0;
}