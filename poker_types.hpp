#ifndef POKER_TYPES_HPP
#define POKER_TYPES_HPP

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <sstream>
#include <iomanip>

namespace poker {

// Ranks: 2=0, 3=1, ..., 9=7, T=8, J=9, Q=10, K=11, A=12
// Suits: Clubs=0 (c), Diamonds=1 (d), Hearts=2 (h), Spades=3 (s)
// Card index: 0..51 where card = rank * 4 + suit
using Card = uint8_t;
using CardMask = uint64_t;

constexpr uint8_t NUM_RANKS = 13;
constexpr uint8_t NUM_SUITS = 4;
constexpr uint8_t NUM_CARDS = 52;
constexpr uint16_t NUM_COMBOS = 1326; // 52 * 51 / 2

inline constexpr uint8_t rank_of(Card c) { return c / 4; }
inline constexpr uint8_t suit_of(Card c) { return c % 4; }
inline constexpr Card make_card(uint8_t rank, uint8_t suit) { return static_cast<Card>(rank * 4 + suit); }
inline constexpr CardMask mask_of(Card c) { return 1ULL << c; }

enum class HandCategory : uint8_t {
    HighCard = 0,
    OnePair = 1,
    TwoPair = 2,
    ThreeOfAKind = 3,
    Straight = 4,
    Flush = 5,
    FullHouse = 6,
    FourOfAKind = 7,
    StraightFlush = 8
};

inline std::string category_name(HandCategory cat, uint32_t score = 0) {
    if (cat == HandCategory::StraightFlush && ((score >> 16) & 0xF) == 12) {
        return "Royal Flush";
    }
    switch (cat) {
        case HandCategory::HighCard:      return "High Card";
        case HandCategory::OnePair:       return "One Pair";
        case HandCategory::TwoPair:       return "Two Pair";
        case HandCategory::ThreeOfAKind:  return "Three of a Kind";
        case HandCategory::Straight:      return "Straight";
        case HandCategory::Flush:         return "Flush";
        case HandCategory::FullHouse:     return "Full House";
        case HandCategory::FourOfAKind:   return "Four of a Kind";
        case HandCategory::StraightFlush: return "Straight Flush";
    }
    return "Unknown";
}

inline char rank_to_char(uint8_t r) {
    constexpr const char* RANKS = "23456789TJQKA";
    return (r < 13) ? RANKS[r] : '?';
}

inline char suit_to_char(uint8_t s) {
    constexpr const char* SUITS = "cdhs";
    return (s < 4) ? SUITS[s] : '?';
}

inline uint8_t char_to_rank(char c) {
    switch (c) {
        case '2': return 0;
        case '3': return 1;
        case '4': return 2;
        case '5': return 3;
        case '6': return 4;
        case '7': return 5;
        case '8': return 6;
        case '9': return 7;
        case 'T': case 't': return 8;
        case 'J': case 'j': return 9;
        case 'Q': case 'q': return 10;
        case 'K': case 'k': return 11;
        case 'A': case 'a': return 12;
        default: throw std::invalid_argument(std::string("Invalid rank char: ") + c);
    }
}

inline uint8_t char_to_suit(char c) {
    switch (c) {
        case 'c': case 'C': return 0;
        case 'd': case 'D': return 1;
        case 'h': case 'H': return 2;
        case 's': case 'S': return 3;
        default: throw std::invalid_argument(std::string("Invalid suit char: ") + c);
    }
}

inline Card parse_card(const std::string& str) {
    if (str.size() < 2) {
        throw std::invalid_argument("Card string too short: " + str);
    }
    return make_card(char_to_rank(str[0]), char_to_suit(str[1]));
}

inline std::string card_to_string(Card c) {
    std::string s(2, ' ');
    s[0] = rank_to_char(rank_of(c));
    s[1] = suit_to_char(suit_of(c));
    return s;
}

inline std::vector<Card> parse_cards(const std::string& s) {
    std::vector<Card> result;
    std::string cleaned;
    for (char ch : s) {
        if (ch != ' ' && ch != ',' && ch != '-') {
            cleaned.push_back(ch);
        }
    }
    if (cleaned.size() % 2 != 0) {
        throw std::invalid_argument("Odd number of characters in card list: " + s);
    }
    for (size_t i = 0; i < cleaned.size(); i += 2) {
        Card c = parse_card(cleaned.substr(i, 2));
        for (Card existing : result) {
            if (existing == c) {
                throw std::invalid_argument("Duplicate card in parse_cards: " + card_to_string(c));
            }
        }
        result.push_back(c);
    }
    return result;
}

// Represents a 2-card starting hand combination (0..1325)
struct HoleCombo {
    Card c1; // Always c1 < c2
    Card c2;
    uint16_t id;
    CardMask mask;

    // Canonical rank notation: e.g. "AA", "AKs", "AKo", "64o"
    std::string canonical_name() const {
        uint8_t r1 = rank_of(c1);
        uint8_t r2 = rank_of(c2);
        uint8_t s1 = suit_of(c1);
        uint8_t s2 = suit_of(c2);
        uint8_t hi = std::max(r1, r2);
        uint8_t lo = std::min(r1, r2);
        std::string res;
        res.push_back(rank_to_char(hi));
        res.push_back(rank_to_char(lo));
        if (hi != lo) {
            res.push_back((s1 == s2) ? 's' : 'o');
        }
        return res;
    }

    // Rank-only shorthand: e.g. "AA", "AK", "64"
    std::string rank_pair_name() const {
        uint8_t r1 = rank_of(c1);
        uint8_t r2 = rank_of(c2);
        uint8_t hi = std::max(r1, r2);
        uint8_t lo = std::min(r1, r2);
        std::string res;
        res.push_back(rank_to_char(hi));
        res.push_back(rank_to_char(lo));
        return res;
    }

    std::string exact_name() const {
        // Put higher rank first for display clarity
        if (rank_of(c1) >= rank_of(c2)) {
            return card_to_string(c1) + card_to_string(c2);
        }
        return card_to_string(c2) + card_to_string(c1);
    }
};

// Global precomputed table of all 1,326 2-card combinations
class ComboTable {
public:
    static const std::array<HoleCombo, NUM_COMBOS>& all() {
        static const std::array<HoleCombo, NUM_COMBOS> table = build_table();
        return table;
    }

    static uint16_t combo_index(Card a, Card b) {
        if (a > b) std::swap(a, b);
        static const auto idx_map = build_index_map();
        return idx_map[a][b];
    }

private:
    static std::array<HoleCombo, NUM_COMBOS> build_table() {
        std::array<HoleCombo, NUM_COMBOS> t{};
        uint16_t idx = 0;
        for (Card c1 = 0; c1 < NUM_CARDS; ++c1) {
            for (Card c2 = c1 + 1; c2 < NUM_CARDS; ++c2) {
                t[idx] = HoleCombo{c1, c2, idx, mask_of(c1) | mask_of(c2)};
                ++idx;
            }
        }
        return t;
    }

    static std::array<std::array<uint16_t, NUM_CARDS>, NUM_CARDS> build_index_map() {
        std::array<std::array<uint16_t, NUM_CARDS>, NUM_CARDS> m{};
        uint16_t idx = 0;
        for (Card c1 = 0; c1 < NUM_CARDS; ++c1) {
            for (Card c2 = c1 + 1; c2 < NUM_CARDS; ++c2) {
                m[c1][c2] = idx;
                m[c2][c1] = idx;
                ++idx;
            }
        }
        return m;
    }
};

// High-speed 5-to-7 card evaluator using bitwise rank masks
// Score encoding (32-bit unsigned integer):
// Bits 20..23: HandCategory (0..8)
// Bits 16..19: Primary rank / top card of straight/flush
// Bits 12..15: Secondary rank / 2nd kicker
// Bits  8..11: Tertiary rank / 3rd kicker
// Bits  4..7 : 4th kicker
// Bits  0..3 : 5th kicker
// Strictly monotonic: score(A) > score(B) iff hand A beats hand B.
class HandEvaluator {
public:
    static uint32_t evaluate_7cards(const std::array<Card, 7>& cards) {
        CardMask mask = 0;
        for (Card c : cards) mask |= mask_of(c);
        return evaluate_mask(mask);
    }

    static uint32_t evaluate_cards(const std::vector<Card>& cards) {
        CardMask mask = 0;
        for (Card c : cards) mask |= mask_of(c);
        return evaluate_mask(mask);
    }

    static HandCategory category_of(uint32_t score) {
        return static_cast<HandCategory>((score >> 20) & 0xF);
    }

    static uint32_t evaluate_mask(CardMask mask) {
        // Extract 13-bit rank masks per suit and overall rank counts
        std::array<uint16_t, 4> suit_ranks = {0, 0, 0, 0};
        std::array<uint8_t, 13> rank_count = {0};
        uint16_t all_ranks_mask = 0;

        for (uint8_t c = 0; c < 52; ++c) {
            if ((mask >> c) & 1ULL) {
                uint8_t r = c / 4;
                uint8_t s = c % 4;
                suit_ranks[s] |= (1U << r);
                rank_count[r]++;
                all_ranks_mask |= (1U << r);
            }
        }

        // 1. Check for Flush and Straight Flush
        int flush_suit = -1;
        for (int s = 0; s < 4; ++s) {
            if (__builtin_popcount(suit_ranks[s]) >= 5) {
                flush_suit = s;
                break;
            }
        }

        if (flush_suit != -1) {
            uint16_t fmask = suit_ranks[flush_suit];
            int sf_high = find_straight_high(fmask);
            if (sf_high != -1) {
                return pack_score(HandCategory::StraightFlush, sf_high, 0, 0, 0, 0);
            }
        }

        // Group ranks by multiplicity (quads, trips, pairs, singles)
        int quad_rank = -1;
        std::array<int, 3> trip_ranks = {-1, -1, -1};
        int num_trips = 0;
        std::array<int, 4> pair_ranks = {-1, -1, -1, -1};
        int num_pairs = 0;
        std::array<int, 7> single_ranks = {-1, -1, -1, -1, -1, -1, -1};
        int num_singles = 0;

        for (int r = 12; r >= 0; --r) {
            uint8_t cnt = rank_count[r];
            if (cnt == 4) {
                quad_rank = r;
            } else if (cnt == 3) {
                trip_ranks[num_trips++] = r;
            } else if (cnt == 2) {
                pair_ranks[num_pairs++] = r;
            } else if (cnt == 1) {
                single_ranks[num_singles++] = r;
            }
        }

        // 2. Four of a Kind
        if (quad_rank != -1) {
            int kicker = -1;
            for (int r = 12; r >= 0; --r) {
                if (r != quad_rank && rank_count[r] > 0) {
                    kicker = r;
                    break;
                }
            }
            return pack_score(HandCategory::FourOfAKind, quad_rank, kicker, 0, 0, 0);
        }

        // 3. Full House (either 2 trips, or 1 trip + >=1 pair)
        if (num_trips >= 2) {
            return pack_score(HandCategory::FullHouse, trip_ranks[0], trip_ranks[1], 0, 0, 0);
        }
        if (num_trips == 1 && num_pairs >= 1) {
            return pack_score(HandCategory::FullHouse, trip_ranks[0], pair_ranks[0], 0, 0, 0);
        }

        // 4. Flush (if no Straight Flush, Quads, or Full House)
        if (flush_suit != -1) {
            uint16_t fmask = suit_ranks[flush_suit];
            std::array<int, 5> top5 = {0, 0, 0, 0, 0};
            int idx = 0;
            for (int r = 12; r >= 0 && idx < 5; --r) {
                if ((fmask >> r) & 1U) {
                    top5[idx++] = r;
                }
            }
            return pack_score(HandCategory::Flush, top5[0], top5[1], top5[2], top5[3], top5[4]);
        }

        // 5. Straight
        int st_high = find_straight_high(all_ranks_mask);
        if (st_high != -1) {
            return pack_score(HandCategory::Straight, st_high, 0, 0, 0, 0);
        }

        // 6. Three of a Kind
        if (num_trips == 1) {
            int k1 = (num_singles > 0) ? single_ranks[0] : 0;
            int k2 = (num_singles > 1) ? single_ranks[1] : 0;
            return pack_score(HandCategory::ThreeOfAKind, trip_ranks[0], k1, k2, 0, 0);
        }

        // 7. Two Pair
        if (num_pairs >= 2) {
            int p1 = pair_ranks[0];
            int p2 = pair_ranks[1];
            int kicker = -1;
            for (int r = 12; r >= 0; --r) {
                if (r != p1 && r != p2 && rank_count[r] > 0) {
                    kicker = r;
                    break;
                }
            }
            return pack_score(HandCategory::TwoPair, p1, p2, kicker, 0, 0);
        }

        // 8. One Pair
        if (num_pairs == 1) {
            int k1 = (num_singles > 0) ? single_ranks[0] : 0;
            int k2 = (num_singles > 1) ? single_ranks[1] : 0;
            int k3 = (num_singles > 2) ? single_ranks[2] : 0;
            return pack_score(HandCategory::OnePair, pair_ranks[0], k1, k2, k3, 0);
        }

        // 9. High Card
        return pack_score(
            HandCategory::HighCard,
            (num_singles > 0) ? single_ranks[0] : 0,
            (num_singles > 1) ? single_ranks[1] : 0,
            (num_singles > 2) ? single_ranks[2] : 0,
            (num_singles > 3) ? single_ranks[3] : 0,
            (num_singles > 4) ? single_ranks[4] : 0
        );
    }

private:
    static constexpr uint32_t pack_score(HandCategory cat, int r1, int r2, int r3, int r4, int r5) {
        return (static_cast<uint32_t>(cat) << 20) |
               (static_cast<uint32_t>(r1 & 0xF) << 16) |
               (static_cast<uint32_t>(r2 & 0xF) << 12) |
               (static_cast<uint32_t>(r3 & 0xF) << 8)  |
               (static_cast<uint32_t>(r4 & 0xF) << 4)  |
               (static_cast<uint32_t>(r5 & 0xF));
    }

    // Returns highest rank in a 5-card straight (3 for 5-high wheel A2345, up to 12 for Broadway TJQKA), or -1
    static int find_straight_high(uint16_t rmask) {
        for (int high = 12; high >= 4; --high) {
            uint16_t window = 0x1FU << (high - 4);
            if ((rmask & window) == window) {
                return high;
            }
        }
        // Check 5-high wheel straight: A(12) + 2(0), 3(1), 4(2), 5(3) -> mask 0x100F
        if ((rmask & 0x100FU) == 0x100FU) {
            return 3; // 5-high straight (rank 3 is '5')
        }
        return -1;
    }
};

} // namespace poker

#endif // POKER_TYPES_HPP