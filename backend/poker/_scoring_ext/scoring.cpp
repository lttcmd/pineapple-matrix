/*
 * scoring.cpp — Native C++ implementation of Pineapple OFC inner scoring loops.
 *
 * BUILD INSTRUCTIONS (requires Visual Studio Build Tools or GCC/MinGW):
 *
 *   pip install pybind11
 *   cd backend/poker/_scoring_ext
 *
 *   Windows (MSVC):
 *     python setup.py build_ext --inplace
 *
 *   Linux/macOS (GCC):
 *     python setup.py build_ext --inplace
 *
 * After building, ofc_scoring.py will automatically import the C++ version.
 * If the extension is not built, it falls back to pure Python.
 *
 * Why only these functions?
 *   is_foul / score_hand are called thousands of times per iteration from
 *   every rollout and every heuristic evaluation. They are the innermost
 *   scoring kernels and the easiest to express as pure C++.
 *
 * Card encoding (matches cards.py):
 *   card_id = suit * 13 + (rank - 2)   where rank ∈ [2,14], suit ∈ [0,3]
 *   rank = (card_id % 13) + 2
 *   suit = card_id / 13
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <cstdint>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Card decoding
// ---------------------------------------------------------------------------

static inline int card_rank(int cid) { return (cid % 13) + 2; }
static inline int card_suit(int cid) { return cid / 13; }


// ---------------------------------------------------------------------------
// 5-card evaluation
// ---------------------------------------------------------------------------

struct HandRank {
    int category;                 // 0=high_card .. 8=straight_flush
    std::array<int,5> tb5;        // tie-break ranks, descending

    int64_t scalar() const {
        constexpr int64_t base = 15;
        return static_cast<int64_t>(category) * (base*base*base*base*base)
             + static_cast<int64_t>(tb5[0]) * (base*base*base*base)
             + static_cast<int64_t>(tb5[1]) * (base*base*base)
             + static_cast<int64_t>(tb5[2]) * (base*base)
             + static_cast<int64_t>(tb5[3]) * base
             + static_cast<int64_t>(tb5[4]);
    }
};

static int straight_high(const std::vector<int>& ranks_sorted_uniq) {
    // ranks_sorted_uniq: sorted ascending, unique
    if (ranks_sorted_uniq.size() != 5) return 0;
    // Wheel: A-2-3-4-5
    if (ranks_sorted_uniq == std::vector<int>{2,3,4,5,14}) return 5;
    if (ranks_sorted_uniq.back() - ranks_sorted_uniq.front() == 4) return ranks_sorted_uniq.back();
    return 0;
}

static HandRank rank5(const std::vector<int>& cids) {
    if (cids.size() != 5) throw std::invalid_argument("rank5 needs 5 cards");

    int ranks[5], suits[5];
    for (int i = 0; i < 5; ++i) {
        ranks[i] = card_rank(cids[i]);
        suits[i] = card_suit(cids[i]);
    }

    // Count rank occurrences
    int rc[15] = {};
    for (int r : ranks) rc[r]++;

    // Flush?
    bool is_flush = (suits[0] == suits[1] && suits[1] == suits[2] &&
                     suits[2] == suits[3] && suits[3] == suits[4]);

    // Straight?
    std::vector<int> uniq;
    uniq.reserve(5);
    for (int r = 2; r <= 14; ++r) if (rc[r]) uniq.push_back(r);
    int sh = straight_high(uniq);
    bool is_straight = (sh > 0);

    // Sorted ranks descending
    std::array<int,5> rd;
    for (int i = 0; i < 5; ++i) rd[i] = ranks[i];
    std::sort(rd.begin(), rd.end(), std::greater<int>());

    if (is_flush && is_straight) return {8, {sh, 0, 0, 0, 0}};

    // Count pattern
    int mx = *std::max_element(rc, rc+15);
    std::vector<int> counts;
    for (int r = 14; r >= 2; --r) if (rc[r]) counts.push_back(rc[r]);
    std::sort(counts.begin(), counts.end(), std::greater<int>());

    if (counts[0] == 4) {
        // quads
        int qr = 0, kr = 0;
        for (int r = 14; r >= 2; --r) {
            if (rc[r] == 4) qr = r;
            else if (rc[r] == 1) kr = r;
        }
        return {7, {qr, kr, 0, 0, 0}};
    }
    if (counts[0] == 3 && counts[1] == 2) {
        // full house
        int tr = 0, pr = 0;
        for (int r = 14; r >= 2; --r) {
            if (rc[r] == 3) tr = r;
            else if (rc[r] == 2) pr = r;
        }
        return {6, {tr, pr, 0, 0, 0}};
    }
    if (is_flush) {
        return {5, {rd[0], rd[1], rd[2], rd[3], rd[4]}};
    }
    if (is_straight) {
        return {4, {sh, 0, 0, 0, 0}};
    }
    if (counts[0] == 3) {
        // trips
        int tr = 0;
        std::vector<int> kick;
        for (int r = 14; r >= 2; --r) {
            if (rc[r] == 3) tr = r;
            else if (rc[r] == 1) kick.push_back(r);
        }
        std::sort(kick.begin(), kick.end(), std::greater<int>());
        return {3, {tr, kick[0], kick[1], 0, 0}};
    }
    if (counts[0] == 2 && counts[1] == 2) {
        // two pair
        std::vector<int> pairs, kick;
        for (int r = 14; r >= 2; --r) {
            if (rc[r] == 2) pairs.push_back(r);
            else if (rc[r] == 1) kick.push_back(r);
        }
        std::sort(pairs.begin(), pairs.end(), std::greater<int>());
        return {2, {pairs[0], pairs[1], kick[0], 0, 0}};
    }
    if (counts[0] == 2) {
        // pair
        int pr = 0;
        std::vector<int> kick;
        for (int r = 14; r >= 2; --r) {
            if (rc[r] == 2) pr = r;
            else if (rc[r] == 1) kick.push_back(r);
        }
        std::sort(kick.begin(), kick.end(), std::greater<int>());
        return {1, {pr, kick[0], kick[1], kick[2], 0}};
    }
    // high card
    return {0, {rd[0], rd[1], rd[2], rd[3], rd[4]}};
}


// ---------------------------------------------------------------------------
// 3-card top-row evaluation (comparable to HandRank for foul check)
// ---------------------------------------------------------------------------

struct Top3Rank {
    int category;  // 0=high, 1=pair, 3=trips
    std::array<int,5> tb5;

    int64_t scalar() const {
        constexpr int64_t base = 15;
        return static_cast<int64_t>(category) * (base*base*base*base*base)
             + static_cast<int64_t>(tb5[0]) * (base*base*base*base)
             + static_cast<int64_t>(tb5[1]) * (base*base*base)
             + static_cast<int64_t>(tb5[2]) * (base*base)
             + static_cast<int64_t>(tb5[3]) * base
             + static_cast<int64_t>(tb5[4]);
    }
};

static Top3Rank rank3(const std::vector<int>& cids) {
    if (cids.size() != 3) throw std::invalid_argument("rank3 needs 3 cards");
    int rc[15] = {};
    int ranks[3];
    for (int i = 0; i < 3; ++i) {
        ranks[i] = card_rank(cids[i]);
        rc[ranks[i]]++;
    }
    std::sort(ranks, ranks+3, std::greater<int>());
    int r1=ranks[0], r2=ranks[1], r3=ranks[2];
    if (r1==r2 && r2==r3) return {3, {r1,0,0,0,0}};
    if (r1==r2 || r2==r3) { int pr=r2, k=(r1!=pr)?r1:r3; return {1,{pr,k,0,0,0}}; }
    return {0, {r1,r2,r3,0,0}};
}


// ---------------------------------------------------------------------------
// is_foul
// ---------------------------------------------------------------------------

static bool is_foul_impl(
    const std::vector<int>& top,
    const std::vector<int>& mid,
    const std::vector<int>& bot)
{
    if (top.size()!=3 || mid.size()!=5 || bot.size()!=5)
        throw std::invalid_argument("is_foul needs (3/5/5) board");

    HandRank mhr = rank5(mid);
    HandRank bhr = rank5(bot);
    Top3Rank thr = rank3(top);

    if (bhr.scalar() <= mhr.scalar()) return true;
    if (mhr.scalar() <= thr.scalar()) return true;
    return false;
}


// ---------------------------------------------------------------------------
// Royalty tables
// ---------------------------------------------------------------------------

static int top_royalty(const std::vector<int>& top) {
    if (top.size() != 3) return 0;
    int ranks[3];
    for (int i=0;i<3;++i) ranks[i]=card_rank(top[i]);
    std::sort(ranks,ranks+3,std::greater<int>());
    int r1=ranks[0],r2=ranks[1],r3=ranks[2];
    if (r1==r2&&r2==r3) return 10+(r1-2);  // 222->10 ... AAA->22
    int pr=-1;
    if (r1==r2) pr=r2;
    else if (r2==r3) pr=r2;
    if (pr<0) return 0;
    static const int table[15]={0,0,0,0,0,0,0,2,3,4,5,6,7,8,9};
    return (pr>=7&&pr<=14)?table[pr]:0;
}

static int mid_royalty(const std::vector<int>& mid) {
    if (mid.size()!=5) return 0;
    HandRank hr=rank5(mid);
    // Royal flush: straight_flush (cat=8) with high card A=14
    if (hr.category==8 && hr.tb5[0]==14) return 50;
    static const int table[9]={0,0,0,2,4,8,12,20,30};  // cat 0-8
    return (hr.category>=0&&hr.category<=8)?table[hr.category]:0;
}

static int bot_royalty(const std::vector<int>& bot) {
    if (bot.size()!=5) return 0;
    HandRank hr=rank5(bot);
    if (hr.category==8 && hr.tb5[0]==14) return 25;
    static const int table[9]={0,0,0,0,2,4,6,10,15};
    return (hr.category>=0&&hr.category<=8)?table[hr.category]:0;
}


// ---------------------------------------------------------------------------
// score_hand — returns (foul, score, top_roy, mid_roy, bot_roy)
// ---------------------------------------------------------------------------

static py::tuple score_hand_impl(
    const std::vector<int>& top,
    const std::vector<int>& mid,
    const std::vector<int>& bot)
{
    bool foul = is_foul_impl(top, mid, bot);
    if (foul) return py::make_tuple(true, 0, 0, 0, 0);
    int tr = top_royalty(top);
    int mr = mid_royalty(mid);
    int br = bot_royalty(bot);
    return py::make_tuple(false, tr+mr+br, tr, mr, br);
}


// ---------------------------------------------------------------------------
// pybind11 module
// ---------------------------------------------------------------------------

PYBIND11_MODULE(_scoring_ext, m) {
    m.doc() = "Native C++ OFC scoring kernels (is_foul, score_hand).";

    m.def("is_foul", &is_foul_impl,
          py::arg("top"), py::arg("middle"), py::arg("bottom"),
          "Return True if the board violates the ordering rule (bottom > middle > top).");

    m.def("score_hand", &score_hand_impl,
          py::arg("top"), py::arg("middle"), py::arg("bottom"),
          "Return (foul, total_score, top_royalty, mid_royalty, bot_royalty).");
}
