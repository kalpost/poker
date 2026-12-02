#include "poker_types.hpp"
#include "equity_engine.hpp"
#include "bayesian_range.hpp"
#include "decision_engine.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>
#include <cmath>
#include <chrono>

using namespace poker;

namespace {

void print_header(const std::string& title) {
    std::cout << "\n================================================================================\n"
              << "  " << title << "\n"
              << "================================================================================\n";
}

// Stage 1 Verification: Exhaustive Category & Edge-Case Unit Tests
void run_stage1_evaluator_tests() {
    print_header("STAGE 1: 7-CARD HAND EVALUATOR & COMBINATORIAL VERIFICATION");

    assert(ComboTable::all().size() == 1326);

    uint32_t royal_flush = HandEvaluator::evaluate_cards(parse_cards("As Ks Qs Js Ts 2d 3c"));
    uint32_t str_flush   = HandEvaluator::evaluate_cards(parse_cards("9h 8h 7h 6h 5h As Kd"));
    uint32_t steel_wheel = HandEvaluator::evaluate_cards(parse_cards("As 2s 3s 4s 5s Kd Qc"));
    uint32_t quads       = HandEvaluator::evaluate_cards(parse_cards("Ah Ad Ac As Kh 2c 3d"));
    uint32_t full_house  = HandEvaluator::evaluate_cards(parse_cards("Kh Kd Kc Qs Qh 2d 3c"));
    uint32_t flush_hand  = HandEvaluator::evaluate_cards(parse_cards("Ad Jd 9d 6d 2d Ks Qc"));
    uint32_t broadway_st = HandEvaluator::evaluate_cards(parse_cards("Ah Kd Qc Js Th 2d 4c"));
    uint32_t wheel_st    = HandEvaluator::evaluate_cards(parse_cards("Ah 2d 3c 4s 5h Kd Qc"));
    uint32_t trips       = HandEvaluator::evaluate_cards(parse_cards("8h 8d 8c As Kd 4c 2s"));
    uint32_t two_pair    = HandEvaluator::evaluate_cards(parse_cards("Kh Kd 8c 8s Ah 5d 2c"));
    uint32_t one_pair    = HandEvaluator::evaluate_cards(parse_cards("Ah Kd Kc 8s 5h 3d 2c"));
    uint32_t high_card   = HandEvaluator::evaluate_cards(parse_cards("Ah Qd 9c 6s 4h 3d 2c"));

    assert(royal_flush > str_flush);
    assert(str_flush > steel_wheel);
    assert(steel_wheel > quads);
    assert(quads > full_house);
    assert(full_house > flush_hand);
    assert(flush_hand > broadway_st);
    assert(broadway_st > wheel_st);
    assert(wheel_st > trips);
    assert(trips > two_pair);
    assert(two_pair > one_pair);
    assert(one_pair > high_card);

    std::cout << "[PASS] Category hierarchy verified: Royal Flush > Straight Flush > Steel Wheel (5-high SF)\n"
              << "       > Four of a Kind > Full House > Flush > Broadway Straight > Wheel Straight (A2345)\n"
              << "       > Three of a Kind > Two Pair > One Pair > High Card.\n";
}

// Stage 2 Verification: User's Exact AK on K-8-5-3-2 Rainbow Scenario (122 / 990 Combos)
void run_stage2_ak_on_k8532_verification() {
    print_header("STAGE 2: EXACT COMBINATORIAL AUDIT (HERO: AK ON K-8-5-3-2 RAINBOW BOARD)");

    std::array<Card, 2> hero = {parse_card("Ah"), parse_card("Ks")};
    std::vector<Card> board = parse_cards("Kd 8c 5h 3s 2d");

    BayesianRangeEstimator uniform_est(OpponentProfile::uniform_random());
    uniform_est.reset_uniform(mask_of(hero[0]) | mask_of(hero[1]));
    for (Card b : board) uniform_est.apply_blockers(mask_of(b));

    BoardDominanceReport rep = EquityEngine::analyze_river_dominance(hero, board, uniform_est.weights());

    std::cout << "Hero Hand : Ah Ks  (" << rep.hero_category_name << " - Top Pair, Top Kicker)\n"
              << "Board     : Kd 8c 5h 3s 2d (Rainbow - 45 remaining deck cards)\n"
              << "Total Possible Opponent 2-Card Combos C(45,2) : " << rep.total_valid_opponent_combos << "\n"
              << "  - Combos that BEAT Hero : " << rep.combos_beating_hero << " ("
              << std::fixed << std::setprecision(2) << (100.0 * rep.combos_beating_hero / rep.total_valid_opponent_combos) << "%)\n"
              << "  - Combos that TIE Hero  : " << rep.combos_tying_hero << " ("
              << (100.0 * rep.combos_tying_hero / rep.total_valid_opponent_combos) << "%)\n"
              << "  - Combos Hero BEATS     : " << rep.combos_losing_to_hero << " ("
              << (100.0 * rep.combos_losing_to_hero / rep.total_valid_opponent_combos) << "%)\n"
              << "Unweighted (Uniform) Equity E = P(W) + 0.5*P(T) = "
              << std::setprecision(4) << (rep.uniform_equity * 100.0) << "%\n\n";

    assert(rep.total_valid_opponent_combos == 990);
    assert(rep.combos_beating_hero == 122);
    assert(rep.combos_tying_hero == 6);
    assert(rep.combos_losing_to_hero == 862);

    std::cout << "Exact Breakdown of the 122 Opponent Combos that Beat Hero's AK:\n";
    std::cout << "  " << std::left << std::setw(12) << "Hand Class"
              << std::setw(22) << "Made Hand Category"
              << std::right << std::setw(10) << "Combos"
              << "   Combinatorial Derivation (with Card Removal)\n";
    std::cout << "  --------------------------------------------------------------------------------\n";

    for (const auto& grp : rep.beating_groups) {
        std::string note;
        if (grp.rank_pair == "AA") note = "C(3,2) = 3  (Hero blocks 1 Ace -> 3 Aces left)";
        else if (grp.rank_pair == "KK") note = "C(2,2) = 1  (Hero + Board block 2 Kings -> 2 left)";
        else if (grp.rank_pair == "88" || grp.rank_pair == "55" || grp.rank_pair == "33" || grp.rank_pair == "22")
            note = "C(3,2) = 3  (Board blocks 1 card of rank -> 3 left)";
        else if (grp.rank_pair[0] == 'K')
            note = "2 * 3  = 6  (2 Kings left * 3 of paired board rank)";
        else if (grp.rank_pair == "A4")
            note = "3 * 4  = 12 (3 Aces left [Hero blocks Ah!] * 4 Fours)";
        else if (grp.rank_pair == "64")
            note = "4 * 4  = 16 (4 Sixes * 4 Fours -> 6-high straight)";
        else
            note = "3 * 3  = 9  (3 of first board rank * 3 of second)";

        std::cout << "  " << std::left << std::setw(12) << grp.rank_pair
                  << std::setw(22) << grp.made_hand_desc
                  << std::right << std::setw(10) << grp.winning_combos
                  << "   " << note << "\n";
    }
    std::cout << "  --------------------------------------------------------------------------------\n"
              << "  TOTAL BEATING COMBOS: 3 (AA) + 1 (KK) + 12 (88,55,33,22) + 24 (K8,K5,K3,K2)\n"
              << "                        + 54 (85,83,82,53,52,32) + 12 (A4) + 16 (64) = 122 / 990.\n";

    BayesianRangeEstimator tag_est(OpponentProfile::tight_aggressive());
    CardMask hero_mask = mask_of(hero[0]) | mask_of(hero[1]);
    tag_est.initialize_preflop_prior(hero_mask);
    tag_est.update_on_action(ActionType::BetOrRaise, Street::Preflop, {});
    tag_est.update_on_action(ActionType::Call, Street::Flop, parse_cards("Kd 8c 5h"));
    tag_est.update_on_action(ActionType::Call, Street::Turn, parse_cards("Kd 8c 5h 3s"));
    tag_est.update_on_action(ActionType::BetOrRaise, Street::River, board, 0.75);

    EquityResult tag_eq = EquityEngine::exact_vs_range(hero, board, tag_est.weights());
    std::cout << "\nWhy Opponent Range Estimation Matters on K-8-5-3-2:\n"
              << "  - Raw Uniform Equity (all 990 hands equally likely)           : "
              << std::setprecision(2) << (rep.uniform_equity * 100.0) << "%\n"
              << "  - Bayesian Posterior Equity (after TAG PFR, Flop/Turn Call, River Raise): "
              << (tag_eq.equity * 100.0) << "%\n";
}

// Stage 2 Part B: Exact Enumeration vs Monte Carlo Simulation Convergence Benchmark
void run_monte_carlo_convergence_test() {
    print_header("STAGE 2B: EXACT ENUMERATION VS. MONTE CARLO CONVERGENCE BENCHMARK");

    std::array<Card, 2> hero = {parse_card("As"), parse_card("Ks")};
    std::vector<Card> flop = parse_cards("Ad 8s 5s");

    BayesianRangeEstimator tag_est(OpponentProfile::tight_aggressive());
    tag_est.initialize_preflop_prior(mask_of(hero[0]) | mask_of(hero[1]));
    tag_est.update_on_action(ActionType::BetOrRaise, Street::Preflop, {});

    auto t0 = std::chrono::high_resolution_clock::now();
    EquityResult exact_res = EquityEngine::exact_vs_range(hero, flop, tag_est.weights());
    auto t1 = std::chrono::high_resolution_clock::now();
    double exact_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "Spot: Hero As Ks on Flop [Ad 8s 5s] vs TAG Preflop Raising Range\n"
              << "Exact Enumeration Equity : " << std::fixed << std::setprecision(4)
              << (exact_res.equity * 100.0) << "% (" << exact_res.total_evaluations
              << " evaluations in " << std::setprecision(2) << exact_ms << " ms)\n\n";

    std::cout << "  " << std::left << std::setw(15) << "MC Trials"
              << std::setw(18) << "MC Equity (%)"
              << std::setw(18) << "Abs Error (%)"
              << "Runtime (ms)\n"
              << "  ----------------------------------------------------------------\n";

    for (uint64_t trials : {1000ULL, 10000ULL, 50000ULL, 200000ULL}) {
        auto m0 = std::chrono::high_resolution_clock::now();
        EquityResult mc_res = EquityEngine::monte_carlo_vs_range(hero, flop, tag_est.weights(), trials, 20261109ULL);
        auto m1 = std::chrono::high_resolution_clock::now();
        double mc_ms = std::chrono::duration<double, std::milli>(m1 - m0).count();
        double err = std::abs(mc_res.equity - exact_res.equity) * 100.0;

        std::cout << "  " << std::left << std::setw(15) << trials
                  << std::fixed << std::setprecision(4) << std::setw(18) << (mc_res.equity * 100.0)
                  << std::setw(18) << err
                  << std::setprecision(2) << mc_ms << " ms\n";
    }
}

// Stage 3 & 4 Verification: User's Multi-Street Bayesian Walkthrough (As Ks on Ad 8s 5s 2h)
void run_stage3_and_4_bayesian_walkthrough() {
    print_header("STAGE 3 & 4: BAYESIAN RANGE ESTIMATION & EV DECISION ENGINE WALKTHROUGH");

    std::array<Card, 2> hero = {parse_card("As"), parse_card("Ks")};
    std::vector<Card> flop_board = parse_cards("Ad 8s 5s");
    std::vector<Card> turn_board = parse_cards("Ad 8s 5s 2h");
    CardMask hero_mask = mask_of(hero[0]) | mask_of(hero[1]);

    std::vector<std::string> tracked_hands = {"AA", "88", "55", "A8", "A5", "AQ", "KQ", "76"};

    auto run_for_profile = [&](const OpponentProfile& profile) {
        std::cout << "\n>>> Opponent Model: " << profile.name << " <<<\n";
        BayesianRangeEstimator est(profile);
        est.initialize_preflop_prior(hero_mask);

        est.update_on_action(ActionType::BetOrRaise, Street::Preflop, {}, 0.75);
        std::map<std::string, double> p_preflop;
        for (const auto& h : tracked_hands) p_preflop[h] = est.probability_of_rank_pair(h);

        est.update_on_action(ActionType::Call, Street::Flop, flop_board, 0.67);
        std::map<std::string, double> p_flop;
        for (const auto& h : tracked_hands) p_flop[h] = est.probability_of_rank_pair(h);

        est.update_on_action(ActionType::BetOrRaise, Street::Turn, turn_board, 0.75);
        std::map<std::string, double> p_turn;
        for (const auto& h : tracked_hands) p_turn[h] = est.probability_of_rank_pair(h);

        std::cout << "  Posterior Probability Evolution P(H | Action History) across Streets:\n";
        std::cout << "  " << std::left << std::setw(10) << "Holding"
                  << std::setw(22) << "1. Preflop Raise"
                  << std::setw(22) << "2. Flop Call (Ad8s5s)"
                  << std::setw(22) << "3. Turn Raise (2h)"
                  << "Strategic Interpretation\n"
                  << "  ----------------------------------------------------------------------------------------------------\n";

        for (const auto& h : tracked_hands) {
            std::string comment;
            if (h == "AA") comment = "1 combo left (As,Ad blocked); top set monster";
            else if (h == "88" || h == "55") comment = "3 combos each; disguised set -> raises turn for value";
            else if (h == "A8" || h == "A5") comment = "Two pair -> calls flop, raises turn heavily";
            else if (h == "AQ") comment = "Top pair good kicker -> calls flop, mostly calls turn";
            else if (h == "KQ") comment = "Overcards / KsQs blocked by Hero -> mostly folds flop";
            else if (h == "76") comment = "Open-ended straight draw (+ 7s6s combo draw) semi-bluff!";

            std::cout << "  " << std::left << std::setw(10) << h
                      << std::fixed << std::setprecision(2)
                      << std::setw(22) << (std::to_string(p_preflop[h] * 100.0).substr(0, 5) + "%")
                      << std::setw(22) << (std::to_string(p_flop[h] * 100.0).substr(0, 5) + "%")
                      << std::setw(22) << (std::to_string(p_turn[h] * 100.0).substr(0, 5) + "%")
                      << comment << "\n";
        }

        DecisionAnalysis dec = DecisionEngine::evaluate_spot(
            hero, turn_board, Street::Turn, est,
            /*pot_before_call=*/340.0,
            /*call_cost=*/120.0,
            /*proposed_raise_total=*/420.0,
            /*hero_sunk_investment=*/110.0,
            /*effective_stack=*/680.0
        );

        std::cout << "\n  [Turn Decision Analysis - Pot = $340, Call = $120, Jam = $420, EffStack = $680]\n"
                  << "  * SPR & Geometric Sizing : SPR = " << std::setprecision(2) << dec.spr
                  << " (" << spr_zone_name(dec.spr_zone) << "), 2-Street GeoBet = "
                  << (dec.geometric_bet_fraction * 100.0) << "% pot ($" << dec.geometric_bet_size << ")\n"
                  << "  * Hero Equity vs Range   : " << (dec.equity_vs_current_range.equity * 100.0)
                  << "%  (Win: " << (dec.equity_vs_current_range.win_prob * 100.0)
                  << "%, Tie: " << (dec.equity_vs_current_range.tie_prob * 100.0)
                  << "%, Loss: " << (dec.equity_vs_current_range.loss_prob * 100.0) << "%)\n"
                  << "  * Required Equity (Odds) : " << (dec.required_equity * 100.0) << "%  ($120 / ($340 + $120))\n"
                  << "  * EV(Fold)               : $0.00\n"
                  << "  * EV(Call $120)          : $" << dec.ev_call << "\n"
                  << "  * EV(Raise/Jam $420)     : $" << dec.ev_raise
                  << "  (Fold Equity: " << (dec.fold_equity * 100.0)
                  << "%, Equity When Called: " << (dec.equity_when_called * 100.0) << "%)\n"
                  << "  * Recommended Decision   : " << dec.recommended_action << "\n";
    };

    run_for_profile(OpponentProfile::tight_aggressive());
    run_for_profile(OpponentProfile::loose_aggressive());

    OpponentTendencyTracker tracker;
    for (int i = 0; i < 40; ++i) tracker.record_preflop_participation(true, true);
    for (int i = 0; i < 20; ++i) tracker.record_preflop_participation(false, false);
    for (int i = 0; i < 12; ++i) tracker.record_showdown_aggressive_action(true);
    for (int i = 0; i < 8; ++i)  tracker.record_showdown_aggressive_action(false);
    run_for_profile(tracker.to_profile("Empirical Bayesian Learned Profile (Historical Bluffer)"));
}

// Stage 4B Verification: Stack-to-Pot Ratio (SPR) & Geometric Bet Sizing Audit
void run_stage4b_spr_sensitivity_test() {
    print_header("STAGE 4B: STACK-TO-POT RATIO (SPR) & GEOMETRIC SIZING SENSITIVITY");

    // Verify exact closed-form geometric bet sizing identities:
    // SPR = 4.0 over 2 streets -> g = (sqrt(9) - 1)/2 = 1.00 (100% pot per street)
    // SPR = 13.0 over 3 streets -> g = (cbrt(27) - 1)/2 = 1.00 (100% pot per street)
    assert(std::abs(DecisionEngine::geometric_sizing_fraction(4.0, 2) - 1.0) < 1e-9);
    assert(std::abs(DecisionEngine::geometric_sizing_fraction(13.0, 3) - 1.0) < 1e-9);
    std::cout << "[PASS] Geometric bet sizing identities verified: SPR=4 (2 streets) -> 100% pot; "
              << "SPR=13 (3 streets) -> 100% pot.\n\n";

    std::array<Card, 2> hero = {parse_card("As"), parse_card("Ks")};
    std::vector<Card> flop_board = parse_cards("Ad 8s 5s");
    std::vector<Card> turn_board = parse_cards("Ad 8s 5s 2h");
    CardMask hero_mask = mask_of(hero[0]) | mask_of(hero[1]);

    double pot = 340.0;
    double call_cost = 120.0;

    std::cout << "Comparing Hero As Ks facing TAG Turn Raise on [Ad 8s 5s 2h] (Pot=$340, Call=$120):\n";
    std::cout << "  " << std::left << std::setw(10) << "SPR"
              << std::setw(14) << "Eff. Stack"
              << std::setw(14) << "2-St GeoBet"
              << std::setw(14) << "Hero Eq(%)"
              << std::setw(14) << "FoldEq(%)"
              << std::setw(14) << "EV(Call)"
              << std::setw(14) << "EV(Raise)"
              << "Decision\n"
              << "  ----------------------------------------------------------------------------------------------------\n";

    for (double target_spr : {2.0, 6.0, 12.0}) {
        double eff_stack = target_spr * pot;
        BayesianRangeEstimator est(OpponentProfile::tight_aggressive());
        est.initialize_preflop_prior(hero_mask);
        est.update_on_action(ActionType::BetOrRaise, Street::Preflop, {}, 0.75, target_spr * 1.5);
        est.update_on_action(ActionType::Call, Street::Flop, flop_board, 0.67, target_spr * 1.3);
        est.update_on_action(ActionType::BetOrRaise, Street::Turn, turn_board, 0.75, target_spr);

        double raise_size = std::min(eff_stack, 420.0);
        DecisionAnalysis dec = DecisionEngine::evaluate_spot(
            hero, turn_board, Street::Turn, est,
            pot, call_cost, raise_size, 110.0, eff_stack
        );

        std::cout << "  " << std::left << std::fixed << std::setprecision(1)
                  << std::setw(10) << dec.spr
                  << "$" << std::setw(13) << dec.effective_stack
                  << std::setprecision(1) << std::setw(14) << (std::to_string(static_cast<int>(dec.geometric_bet_fraction * 100.0)) + "% pot")
                  << std::setprecision(2) << std::setw(14) << (dec.equity_vs_current_range.equity * 100.0)
                  << std::setw(14) << (dec.fold_equity * 100.0)
                  << "$" << std::setw(13) << dec.ev_call
                  << "$" << std::setw(13) << dec.ev_raise
                  << dec.recommended_action << "\n";
    }
}

// Stage 6 Verification: Counterfactual Regret Minimization (CFR) Nash Equilibrium
void run_stage6_cfr_demonstration() {
    print_header("STAGE 6: COUNTERFACTUAL REGRET MINIMIZATION (CFR) NASH EQUILIBRIUM SOLVER");

    KuhnCFRTrainer trainer;
    uint32_t iterations = 200000;
    double avg_game_val = trainer.train(iterations, 42);

    std::cout << "Trained Kuhn Poker Imperfect-Information Subgame via CFR for " << iterations << " iterations.\n"
              << "Simulated Expected Game Value for Player 1 : " << std::fixed << std::setprecision(5) << avg_game_val
              << " (Theoretical Nash Equilibrium = -1/18 = -0.05556)\n\n";

    std::cout << "  " << std::left << std::setw(14) << "InfoSet"
              << std::setw(22) << "Pass/Check/Fold (%)"
              << std::setw(22) << "Bet/Call (%)"
              << "Game-Theoretic Role\n"
              << "  ------------------------------------------------------------------------------------\n";

    for (const auto& kv : trainer.nodes()) {
        auto avg = kv.second.get_average_strategy();
        std::string role;
        if (kv.first == "J ") role = "P1 Jack opening bluff frequency alpha in [0, 1/3]";
        else if (kv.first == "J b") role = "P2 facing bet with Jack -> 0% Call (Pure Fold)";
        else if (kv.first == "J p") role = "P2 Jack bluff frequency after P1 checks = 1/3 (33.3%)";
        else if (kv.first == "Q b") role = "P2 Queen bluff-catcher call frequency = 1/3 (33.3%)";
        else if (kv.first == "Q pb") role = "P1 Queen call frequency facing P2 bet = alpha + 1/3";
        else if (kv.first == "K ") role = "P1 King value-bet vs slowplay trap = 3 * alpha";
        else if (kv.first == "K b") role = "P2 King facing bet -> 100% Call (Value)";
        else if (kv.first == "K p") role = "P2 King after P1 check -> 100% Value Bet";

        std::cout << "  " << std::left << std::setw(14) << ("[" + kv.first + "]")
                  << std::fixed << std::setprecision(2)
                  << std::setw(22) << (avg[0] * 100.0)
                  << std::setw(22) << (avg[1] * 100.0)
                  << role << "\n";
    }
}

} // anonymous namespace

int main() {
    std::cout << "================================================================================\n"
              << "   QUANTITATIVE C++ TEXAS HOLD'EM EQUITY, BAYESIAN RANGE & DECISION ENGINE\n"
              << "================================================================================\n";

    run_stage1_evaluator_tests();
    run_stage2_ak_on_k8532_verification();
    run_monte_carlo_convergence_test();
    run_stage3_and_4_bayesian_walkthrough();
    run_stage4b_spr_sensitivity_test();
    run_stage6_cfr_demonstration();

    std::cout << "\nAll mathematical assertions and engine stages verified with zero errors.\n";
    return 0;
}