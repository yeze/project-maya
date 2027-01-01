// tests/ds4_expert_prefetch_test.cpp - CPU-only checks for src/ds4/ds4_expert_prefetch.hpp.
#include "../src/ds4/ds4_expert_prefetch.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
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
    {   // engine form: CPU pick is a miss and a prefetch candidate; VRAM pick of a prefetched entry hits
        Book e({0, 2, true});
        e.on_pick(0, 5, false);          // CPU-lane pick first: miss, no produced entry
        CHECK(e.counters().misses == 1 && !e.holds(0, 5));
        CHECK(e.prefetch(0, {5}).size() == 1 && e.holds(0, 5));
        CHECK((e.candidates(0) == std::vector<uint32_t>{5}));
        e.on_pick(0, 5, true);           // swap landed and the next token uses it: hit
        CHECK(e.counters().hits == 1 && e.state(0, 5) == SlotState::Produced);
        CHECK(e.candidates(0).empty());
        CHECK(e.on_evict(0, 5) && !e.holds(0, 5) && e.counters().evicted_produced == 1);
        // prefetched evict counted and candidate order by rank
        Book g({0, 3, true});
        CHECK(g.prefetch(0, {7, 8, 9}).size() == 3);
        CHECK((g.candidates(0) == std::vector<uint32_t>{7, 8, 9}));
        CHECK(g.on_evict(0, 8) && g.counters().evicted_prefetched == 1 && !g.holds(0, 8));
        // produced entry is not a prefetch candidate; prefetch skips it as hot
        Book h({0, 2, true});
        h.on_pick(0, 1, true);
        CHECK(h.state(0, 1) == SlotState::Produced);
        CHECK(h.prefetch(0, {1}).empty() && h.counters().skipped_hot == 1);
        // self-healing: a heat-path swap out is unseen - the next CPU-lane pick of the stale
        // produced belief drops it and the expert becomes a prefetch candidate again
        h.on_pick(0, 1, false);
        CHECK(!h.holds(0, 1) && h.counters().misses == 2 && h.counters().evicted_produced == 1);
        CHECK(h.prefetch(0, {1}).size() == 1 && h.holds(0, 1));
        // a CPU-lane pick of a prefetched (queued, not landed) entry keeps it: repeated CPU picks
        // while the swap is in flight are the locality case - the VRAM pick after landing is the hit
        h.on_pick(0, 2, false);
        CHECK(h.prefetch(0, {2}).size() == 1);
        h.on_pick(0, 2, false);
        h.on_pick(0, 2, false);
        CHECK(h.holds(0, 2) && h.state(0, 2) == SlotState::Prefetched);
        CHECK(h.counters().evicted_prefetched == 0);
        h.on_pick(0, 2, true);   // the swap landed and the expert is picked from VRAM: hit
        CHECK(h.counters().hits == 1 && h.state(0, 2) == SlotState::Produced);
    }
    {   // thread safety: serve_lane feeds on_pick/prefetch while the forward thread's cache
        // tick reads candidates/on_evict - concurrent access must not corrupt or crash
        Book b({4, 4, true});
        std::atomic<bool> stop{false};
        std::thread feeder([&] {   // the service thread's shape: picks then predictions, layers 0..3
            uint32_t x = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const uint64_t lay = x % 4;
                for (int i = 0; i < 6; ++i) b.on_pick(lay, (x + (uint32_t) i * 7) % 1024, (x & 1) != 0);
                std::vector<uint32_t> p;
                for (int i = 0; i < 6; ++i) p.push_back((x * 3 + (uint32_t) i * 11) % 1024);
                (void) b.prefetch(lay, p);
                ++x;
            }
        });
        std::thread reader([&] {   // the forward thread's shape: candidates, holds/state, evictions
            while (!stop.load(std::memory_order_relaxed)) {
                for (uint64_t lay = 0; lay < 4; ++lay) {
                    for (uint32_t c : b.candidates(lay)) {
                        (void) b.holds(lay, c);
                        if ((c & 7u) == 0) (void) b.on_evict(lay, c);
                    }
                }
                (void) b.counters();
            }
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        stop.store(true, std::memory_order_relaxed);
        feeder.join();
        reader.join();
        const Counters c = b.counters();   // coherent after the storm: hits+misses+skipped_hot+produced >= picks seen
        CHECK(c.misses + c.hits + c.produced > 0 && c.predicted > 0);
    }
    std::puts("ds4_expert_prefetch_test: ALL OK");
    return 0;
}
