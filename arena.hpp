#ifndef POKER_ARENA_HPP
#define POKER_ARENA_HPP

#include "poker_types.hpp"
#include "equity_engine.hpp"
#include "bayesian_range.hpp"
#include "decision_engine.hpp"

#include <array>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace poker {

constexpr int NUM_SEATS = 5;

enum class PlayerActionKind : uint8_t {
    Fold = 0,
    Check = 1,
    Call = 2,
    Bet = 3,
    Raise = 4
};

struct PlayerDecision {
    PlayerActionKind kind = PlayerActionKind::Fold;
    double amount = 0.0;       // Total street bet target for Bet/Raise, or call amount for Call
    std::string thought_log;   // Optional internal math trace (populated by BayesianEVBot)
};

struct SeatState {
    int seat_id = 0;
    std::string name;
    std::string archetype;
    double stack = 200.0;
    double street_bet = 0.0;
    double total_hand_bet = 0.0;
    std::array<Card, 2> hole = {0, 0};
    bool folded = false;
    bool all_in = false;
};

struct TableContext {
    Street street = Street::Preflop;
    std::vector<Card> board;
    double pot = 0.0;
    double current_bet = 0.0;
    double min_raise = 2.0;
    double big_blind = 2.0;
    int button_seat = 0;
    int acting_seat = 0;
    int active_players = 5;
    std::array<SeatState, NUM_SEATS> seats;
};

// Abstract interface for any bot seated at the 5-player table
class PokerAgent {
public:
    virtual ~PokerAgent() = default;
    virtual std::string name() const = 0;
    virtual std::string archetype() const = 0;

    virtual void on_hand_start(int /*my_seat*/, const TableContext& /*ctx*/) {}
    virtual void on_opponent_action(
        int /*actor_seat*/,
        ActionType /*action*/,
        Street /*street*/,
        const std::vector<Card>& /*board*/,
        double /*bet_to_pot_ratio*/,
        double /*spr*/
    ) {}
    virtual void on_showdown_reveal(int /*actor_seat*/, const std::array<Card, 2>& /*hole*/, const std::vector<Card>& /*board*/, bool /*was_aggressive*/) {}

    virtual PlayerDecision decide(int my_seat, const TableContext& ctx, std::mt19937_64& rng) = 0;
};

// Our flagship math-heavy bot: Bayesian range tracking + SPR + Equity + EV decisions
class BayesianEVBot : public PokerAgent {
public:
    explicit BayesianEVBot(std::string bot_name = "Hero_BayesBot", uint64_t mc_trials = 600);

    std::string name() const override { return name_; }
    std::string archetype() const override { return "Bayesian EV + SPR"; }

    void on_hand_start(int my_seat, const TableContext& ctx) override;
    void on_opponent_action(
        int actor_seat,
        ActionType action,
        Street street,
        const std::vector<Card>& board,
        double bet_to_pot_ratio,
        double spr
    ) override;
    void on_showdown_reveal(int actor_seat, const std::array<Card, 2>& hole, const std::vector<Card>& board, bool was_aggressive) override;

    PlayerDecision decide(int my_seat, const TableContext& ctx, std::mt19937_64& rng) override;

    const std::array<OpponentTendencyTracker, NUM_SEATS>& trackers() const { return trackers_; }

private:
    std::string name_;
    uint64_t mc_trials_;
    int my_seat_ = 0;
    std::array<OpponentTendencyTracker, NUM_SEATS> trackers_;
    std::array<BayesianRangeEstimator, NUM_SEATS> estimators_;
    std::array<bool, NUM_SEATS> vpip_recorded_{};
};

// Configurable scripted opponent archetype (Nit, TAG, LAG, Calling Station)
struct ArchetypeConfig {
    std::string name;
    std::string label;
    double preflop_play_threshold = 0.55; // Min preflop hand strength to enter pot
    double preflop_raise_threshold = 0.72;
    double postflop_aggression = 0.45;    // Frequency of betting/raising strong hands
    double bluff_frequency = 0.12;        // Frequency of bluffing air/weak hands
    double call_looseness = 0.50;         // Willingness to call with medium/weak hands
};

class ScriptedArchetypeBot : public PokerAgent {
public:
    explicit ScriptedArchetypeBot(ArchetypeConfig cfg);

    std::string name() const override { return cfg_.name; }
    std::string archetype() const override { return cfg_.label; }

    PlayerDecision decide(int my_seat, const TableContext& ctx, std::mt19937_64& rng) override;

    static ArchetypeConfig nit();
    static ArchetypeConfig tag();
    static ArchetypeConfig lag_maniac();
    static ArchetypeConfig calling_station();

private:
    ArchetypeConfig cfg_;
};

struct SeatStats {
    std::string name;
    std::string archetype;
    uint64_t hands_played = 0;
    uint64_t vpip_hands = 0;
    uint64_t pfr_hands = 0;
    uint64_t showdowns_reached = 0;
    uint64_t showdowns_won = 0;
    double total_profit = 0.0;
    double sum_sq_profit = 0.0; // For variance & 95% confidence interval calculation
};

struct ArenaConfig {
    double small_blind = 1.0;
    double big_blind = 2.0;
    double starting_stack = 200.0; // 100 BB
    bool watch_mode = true;
    bool reveal_all_hole_cards = true; // Broadcast-style table view
    int action_delay_ms = 0;           // Optional live pacing delay per action
    uint64_t seed = 20261125ULL;
};

class FivePlayerArena {
public:
    FivePlayerArena(std::array<std::unique_ptr<PokerAgent>, NUM_SEATS> agents, ArenaConfig cfg);

    // Plays num_hands hands and returns per-seat statistics
    std::array<SeatStats, NUM_SEATS> run_match(uint64_t num_hands);

    static void print_scoreboard(const std::array<SeatStats, NUM_SEATS>& stats, double big_blind);

private:
    std::array<std::unique_ptr<PokerAgent>, NUM_SEATS> agents_;
    ArenaConfig cfg_;
    std::mt19937_64 rng_;

    void play_single_hand(uint64_t hand_num, int button_seat, std::array<SeatStats, NUM_SEATS>& stats);
    void run_betting_round(
        TableContext& ctx,
        int first_to_act,
        std::array<bool, NUM_SEATS>& vpip_flags,
        std::array<bool, NUM_SEATS>& pfr_flags,
        std::array<bool, NUM_SEATS>& agg_postflop_flags
    );
    void settle_showdown_with_side_pots(
        TableContext& ctx,
        std::array<SeatStats, NUM_SEATS>& stats,
        const std::array<bool, NUM_SEATS>& agg_postflop_flags
    );

    void maybe_sleep() const;
    static std::string position_label(int seat, int button);
    static std::string format_board(const std::vector<Card>& board);
};

} // namespace poker

#endif // POKER_ARENA_HPP