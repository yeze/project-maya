// tests/ds4_expert_prefetch_test.cpp - CPU-only checks for src/ds4/ds4_expert_prefetch.hpp.
#include "../src/ds4/ds4_expert_prefetch.hpp"
#include <cstdio>
#include <vector>

using namespace maya::ds4::prefetch;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    {   // disabled: no state, no counters
        Book b;  // enabled=false
        CHECK(b.prefetch(0, {1, 2}).empty());
        CHECK(b.size() == 0 && b.counters().predicted == 0);
        b.on_pick(0, 1);
        CHECK(b.counters().misses == 1 && b.counters().produced == 1 && b.holds(0, 1));
        CHECK(b.state(0, 1) == SlotState::Produced);
    }
    {   // predict dedups, preserves order, caps at max_n
        Book b({0, 4, true});
        auto p = b.predict({3, 1, 3, 2, 1, 5}, 3);
        CHECK((p == std::vector<uint32_t>{3, 1, 2}));
    }
    {   // prefetch -> pick hit; produced pick protected; hot skipped; counters
        Book b({4, 4, true});
        auto placed = b.prefetch(0, {1, 2});
        CHECK((placed == std::vector<uint32_t>{1, 2}));
        CHECK(b.counters().predicted == 2 && b.holds(0, 1));
        CHECK(b.state(0, 1) == SlotState::Prefetched);
        // hot again: skipped, not double predicted
        CHECK(b.prefetch(0, {1, 2, 3}).size() == 1 && b.counters().skipped_hot == 2);
        b.on_pick(0, 1);  // hit
        CHECK(b.counters().hits == 1 && b.counters().misses == 0);
        CHECK(b.state(0, 1) == SlotState::Produced);
        b.on_pick(0, 2);  // hit
        b.on_pick(0, 9);  // miss -> produced
        CHECK(b.counters().hits == 2 && b.counters().misses == 1 && b.counters().produced == 1);
        CHECK(b.state(0, 9) == SlotState::Produced);
    }
    {   // eviction: prefetched first, lowest touch; produced only when no prefetched; capacity
        Book b({2, 4, true});
        CHECK(b.prefetch(0, {1}).size() == 1);
        b.on_pick(0, 1);  // produced (touch 2)
        CHECK(b.prefetch(0, {2}).size() == 1);  // prefetched (touch 3)
        // full (2 slots), both: produced 1, prefetched 2; new prefetch 3 must replace prefetched 2
        CHECK(b.prefetch(0, {3}).size() == 1);
        CHECK(b.holds(0, 3) && !b.holds(0, 2) && b.holds(0, 1));
        CHECK(b.counters().evicted_prefetched == 1);
        // mark 3 produced too; now all produced, no room -> crowded
        b.on_pick(0, 3);
        CHECK(b.prefetch(0, {4}).empty());
        CHECK(b.counters().crowded == 1 && b.counters().predicted == 3);
        // evict_one prefers produced? both are produced now: lowest touch (1) goes
        uint32_t ex = 99;
        CHECK(b.evict_one(0, &ex) && ex == 1);
        CHECK(b.counters().evicted_produced == 1);
        CHECK(b.evict_one(0, &ex) && ex == 3);
        CHECK(!b.evict_one(0, &ex));
        // produced vs prefetched eviction: prefetched always first
        Book c({2, 2, true});
        c.prefetch(0, {5}); c.on_pick(0, 5);  // produced 5
        c.prefetch(0, {6});                   // prefetched 6
        CHECK(c.evict_one(0, &ex) && ex == 6);
        CHECK(c.holds(0, 5) && !c.holds(0, 6));
    }
    {   // layers are independent; determinism
        Book b({2, 2, true});
        CHECK(b.prefetch(0, {1}).size() == 1);
        CHECK(b.prefetch(1, {1}).size() == 1);
        CHECK(b.holds(0, 1) && b.holds(1, 1));
        CHECK(b.prefetch(1, {2}).size() == 1 && b.holds(1, 2) && b.holds(0, 1));
        Book d({2, 2, true});
        d.prefetch(0, {1}); d.prefetch(1, {1}); d.on_pick(0, 1);
        CHECK(b.counters().predicted == 3 && d.counters().predicted == 2);
    }
    std::puts("ds4_expert_prefetch_test: ALL OK");
    return 0;
}
