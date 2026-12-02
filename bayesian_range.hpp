#ifndef BAYESIAN_RANGE_HPP
#define BAYESIAN_RANGE_HPP

#include "poker_types.hpp"
#include <array>
#include <string>
#include <vector>
#include <map>

namespace poker {

enum class Street : uint8_t {
    Preflop = 0,
    Flop = 1,
    Turn = 2,
    River = 3
};

enum class ActionType : uint8_t {
    Fold = 0,
    Check = 1,
    Call = 2,
    BetOrRaise = 3
};

struct OpponentProfile {
    std::string name = "TAG (Tight-Aggressive)";
    double vpip_tightness = 0.75;   // Higher = tighter preflop selection (0..1)
    double pfr_aggression = 0.70;   // Likelihood of raising strong/playable hands preflop
    double postflop_bluff_freq = 0.15; // Probability of bluffing air/weak hands on postflop raises
    double semi_bluff_freq = 0.55;  // Probability of raising strong draws (flush/open-ended straight draws)
    double slowplay_trap_freq = 0.20; // Probability of flat-calling monsters instead of raising immediately

    static OpponentProfile uniform_random() {
        return {"Uniform Random (Unweighted)", 0.0, 0.50, 0.50, 0.50, 0.50};
    }
    static OpponentProfile tight_aggressive() {
        return {"TAG (Tight-Aggressive)", 0.78, 0.75, 0.10, 0.50, 0.20};
    }
    static OpponentProfile loose_aggressive() {
        return {"LAG (Loose-Aggressive / Bluffy)", 0.45, 0.80, 0.32, 0.75, 0.15};
    }
    static OpponentProfile calling_station() {
        return {"Calling Station (Passive)", 0.30, 0.25, 0.04, 0.15, 0.45};
    }
};

// Online Bayesian learner for opponent tendencies from observed hands
class OpponentTendencyTracker {
public:
    OpponentTendencyTracker(double alpha_prior = 2.0, double beta_prior = 6.0)
        : bluff_alpha_(alpha_prior), bluff_beta_(beta_prior),
          agg_alpha_(4.0), agg_beta_(4.0),
          vpip_alpha_(3.0), vpip_beta_(7.0) {}

    void record_preflop_participation(bool voluntarily_entered, bool raised) {
        if (voluntarily_entered) {
            vpip_alpha_ += 1.0;
            if (raised) agg_alpha_ += 1.0;
            else agg_beta_ += 1.0;
        } else {
            vpip_beta_ += 1.0;
        }
    }

    void record_showdown_aggressive_action(bool was_bluff) {
        if (was_bluff) bluff_alpha_ += 1.0;
        else bluff_beta_ += 1.0;
    }

    double estimated_vpip() const { return vpip_alpha_ / (vpip_alpha_ + vpip_beta_); }
    double estimated_aggression() const { return agg_alpha_ / (agg_alpha_ + agg_beta_); }
    double estimated_bluff_rate() const { return bluff_alpha_ / (bluff_alpha_ + bluff_beta_); }

    OpponentProfile to_profile(const std::string& label = "Learned Empirical Profile") const {
        OpponentProfile prof;
        prof.name = label;
        prof.vpip_tightness = std::clamp(1.0 - estimated_vpip(), 0.10, 0.90);
        prof.pfr_aggression = std::clamp(estimated_aggression(), 0.10, 0.95);
        prof.postflop_bluff_freq = std::clamp(estimated_bluff_rate(), 0.02, 0.60);
        prof.semi_bluff_freq = std::clamp(0.30 + 0.60 * estimated_bluff_rate(), 0.15, 0.85);
        prof.slowplay_trap_freq = 0.20;
        return prof;
    }

private:
    double bluff_alpha_, bluff_beta_;
    double agg_alpha_, agg_beta_;
    double vpip_alpha_, vpip_beta_;
};

struct HandGroupProbability {
    std::string group_name;
    double probability = 0.0;
    uint32_t active_combos = 0;
};

class BayesianRangeEstimator {
public:
    explicit BayesianRangeEstimator(const OpponentProfile& profile = OpponentProfile::tight_aggressive());

    // Reset to uniform valid distribution (all non-blocked combos equally likely)
    void reset_uniform(CardMask dead_cards = 0);

    // Initialize realistic preflop starting distribution based on profile
    void initialize_preflop_prior(CardMask dead_cards = 0);

    // Zero out any combos sharing a card with dead_cards and renormalize
    void apply_blockers(CardMask dead_cards);

    // Bayes' Theorem update: P(H | A) = P(A | H) * P(H) / P(A)
    // Returns P(A) = marginal probability of the observed action across the current range.
    // spr (Stack-to-Pot Ratio) adjusts commitment and range polarization postflop.
    double update_on_action(
        ActionType action,
        Street street,
        const std::vector<Card>& board,
        double bet_to_pot_ratio = 0.67,
        double spr = 6.0
    );

    // Compute likelihood P(A | H) for a specific combo without mutating state
    double action_likelihood(
        const HoleCombo& combo,
        ActionType action,
        Street street,
        const std::vector<Card>& board,
        double bet_to_pot_ratio = 0.67,
        double spr = 6.0
    ) const;

    const std::array<double, NUM_COMBOS>& weights() const { return weights_; }
    const OpponentProfile& profile() const { return profile_; }
    void set_profile(const OpponentProfile& profile) { profile_ = profile; }

    // Aggregate probability for specific rank-pair strings (e.g. "AA", "88", "AK", "76")
    double probability_of_rank_pair(const std::string& rank_pair) const;

    // Aggregate probability for canonical class (e.g. "AKs", "AKo", "AA")
    double probability_of_canonical(const std::string& canonical) const;

    // Get top K rank-pair holdings sorted by posterior probability descending
    std::vector<HandGroupProbability> top_rank_pairs(size_t k = 10) const;

    // Calculate preflop strength score in [0, 1] for a 2-card combo
    static double preflop_hand_strength(const HoleCombo& combo);

private:
    OpponentProfile profile_;
    std::array<double, NUM_COMBOS> weights_{};
    CardMask dead_mask_ = 0;

    void normalize();
};

} // namespace poker

#endif // BAYESIAN_RANGE_HPP