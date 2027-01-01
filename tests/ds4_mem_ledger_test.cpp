// tests/ds4_mem_ledger_test.cpp - CPU-only checks for src/ds4/ds4_mem_ledger.hpp.
#include "../src/ds4/ds4_mem_ledger.hpp"
#include <cstdio>
#include <string>
#include <vector>
#include <atomic>
#include <thread>

using maya::ds4::mem::Entry;
using maya::ds4::mem::Ledger;
using maya::ds4::mem::State;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static Entry mk(const char* id, uint64_t bytes, State st, double v = 0.0, int prio = 0,
                bool pinned = false, bool in_use = false) {
    Entry e;
    e.id = id; e.owner = "test"; e.kind = "k"; e.bytes = bytes; e.state = st;
    e.value_per_byte = v; e.priority = prio; e.pinned = pinned; e.in_use = in_use;
    return e;
}
static std::vector<std::string> g_evicted;
static uint64_t evict_all(const Entry& e) { g_evicted.push_back(e.id); return e.bytes; }
static uint64_t evict_none(const Entry&) { return 0; }
static uint64_t evict_partial(const Entry& e) { g_evicted.push_back(e.id); return e.bytes / 2; }

int main() {
    {   // conservation, state changes, capacity refusal
        Ledger L(1000);
        CHECK(L.add(mk("a", 100, State::Committed)));
        CHECK(L.add(mk("r", 200, State::Reserve)));
        CHECK(L.add(mk("c1", 300, State::Cache, 2.0)));
        CHECK(L.add(mk("u", 100, State::Unknown)));
        auto t = L.totals();
        CHECK(t.committed == 100 && t.reserve == 200 && t.cache == 300 && t.unknown == 100);
        CHECK(L.free_bytes() == 300);
        CHECK(L.set_state("a", State::Cache));
        CHECK(L.totals().cache == 400 && L.totals().committed == 0);
        CHECK(L.set_state("a", State::Committed));
        CHECK(!L.add(mk("big", 2000, State::Cache)));
        CHECK(L.add(mk("c1", 200, State::Cache)));  // replace; used 600
        CHECK(L.free_bytes() == 400);
        CHECK(L.claim("req", "kv", 100, evict_all).ok);
        CHECK(L.erase("a") && !L.erase("a"));
        auto ce = L.claim_entry(mk("grant", 100, State::Committed), evict_all);
        CHECK(ce.ok && ce.available == 400);
        CHECK(L.totals().used() == 600);
        CHECK(L.erase("grant") && L.totals().used() == 500);
    }
    {   // eviction order: lowest value first; pinned / in-use / committed / reserve / unknown never offered
        Ledger L(1000);
        CHECK(L.add(mk("a", 300, State::Committed)));
        CHECK(L.add(mk("c_hi", 300, State::Cache, 5.0)));
        CHECK(L.add(mk("c_lo", 300, State::Cache, 1.0)));
        CHECK(L.add(mk("pin", 100, State::Cache, 0.1, 0, true)));
        g_evicted.clear();
        auto c = L.claim("req", "kv", 100, evict_all);
        CHECK(c.ok && c.freed == 300);
        CHECK(g_evicted.size() == 1 && g_evicted[0] == "c_lo");
        CHECK(L.free_bytes() == 300);
        // in-use cache with the lowest value is skipped
        CHECK(L.add(mk("use", 200, State::Cache, 0.01, 0, false, true)));
        g_evicted.clear();
        c = L.claim("req", "kv", 200, evict_all);
        CHECK(c.ok && c.freed == 300 && g_evicted.size() == 1 && g_evicted[0] == "c_hi");
        // only pinned/in-use cache left: claim fails honestly
        CHECK(L.add(mk("c_hi2", 50, State::Cache, 0.0, 0, false, true)));
        g_evicted.clear();
        c = L.claim("req", "kv", 500, evict_all);
        CHECK(!c.ok && g_evicted.empty());
    }
    {   // partial free: entry stays with reduced bytes, is offered only once per claim
        Ledger P(100);
        CHECK(P.add(mk("x", 80, State::Cache, 1.0)));
        CHECK(P.add(mk("k", 20, State::Committed)));
        g_evicted.clear();
        auto c = P.claim("r", "kv", 50, evict_partial);
        CHECK(!c.ok && c.freed == 40);
        CHECK(g_evicted == std::vector<std::string>{"x"});
        auto snap = P.snapshot();
        CHECK(snap.size() == 2 && snap[0].id == "k" && snap[1].id == "x" && snap[1].bytes == 40);
    }
    {   // conservative mode: bad reconcile blocks eviction; clean reconcile clears it
        Ledger C(100);
        CHECK(C.add(mk("a", 50, State::Committed)));
        CHECK(C.add(mk("cache", 50, State::Cache, 1.0)));
        C.set_tolerance(10);
        CHECK(!C.reconcile(80));  // diff 20 > 10
        CHECK(C.conservative());
        g_evicted.clear();
        auto c = C.claim("r", "kv", 30, evict_all);
        CHECK(!c.ok && c.conservative && g_evicted.empty());
        CHECK(C.reconcile(100));
        CHECK(!C.conservative());
        c = C.claim("r", "kv", 30, evict_all);
        CHECK(c.ok && g_evicted.size() == 1 && g_evicted[0] == "cache");
    }
    {   // yield_to_free stops at target; evict-none fails without claiming success
        Ledger Y(1000);
        CHECK(Y.add(mk("c1", 200, State::Cache, 1.0)));
        CHECK(Y.add(mk("c2", 200, State::Cache, 2.0)));
        CHECK(Y.add(mk("base", 600, State::Committed)));
        g_evicted.clear();
        CHECK(Y.yield_to_free(200, evict_all) == 200);
        CHECK(g_evicted == std::vector<std::string>{"c1"});
        CHECK(Y.yield_to_free(100, evict_none) == 0);      // already free enough
        CHECK(Y.yield_to_free(300, evict_none) == 0);      // would need c2 but callback frees nothing
        CHECK(Y.yield_to_free(300, evict_all) == 200);
        CHECK(g_evicted.size() == 2 && g_evicted[1] == "c2");
        CHECK(Y.stats().yields == 2 && Y.stats().yield_bytes == 400);
        auto snap = Y.snapshot();
        CHECK(snap.size() == 1 && snap[0].id == "base");
    }
    {   // tie-break: equal value -> lower priority, then id
        Ledger T(100);
        CHECK(T.add(mk("b", 25, State::Cache, 1.0, 1)));
        CHECK(T.add(mk("a", 25, State::Cache, 1.0, 2)));
        CHECK(T.add(mk("c", 25, State::Cache, 1.0, 1)));
        CHECK(T.add(mk("d", 25, State::Committed)));
        g_evicted.clear();
        CHECK(T.yield_to_free(25, evict_all) == 25);
        CHECK(g_evicted.size() == 1 && g_evicted[0] == "b");
    }
    {   // claim_entry replacement: asks only the difference, never drops old on failure
        Ledger L(100);
        CHECK(L.add(mk("a", 60, State::Committed)));
        // replace a 60 with 80: needs 20 more; free is 40 -> succeeds even though 80>free
        auto c = L.claim_entry(mk("a", 80, State::Committed), evict_all);
        CHECK(c.ok && L.totals().committed == 80 && L.free_bytes() == 20);
        // replace a 80 with 30: frees space
        c = L.claim_entry(mk("a", 30, State::Committed), evict_all);
        CHECK(c.ok && L.totals().committed == 30 && L.free_bytes() == 70);
        // replace a 30 with 90: needs 60 more, free 70 -> succeeds (old not double-counted)
        c = L.claim_entry(mk("a", 90, State::Committed), evict_all);
        CHECK(c.ok && L.totals().committed == 90 && L.free_bytes() == 10);
        // fill the last 10 with a cache entry; replacing a 90 with 95 needs 5, so b is evicted
        CHECK(L.add(mk("b", 10, State::Cache, 1.0)));
        g_evicted.clear();
        c = L.claim_entry(mk("a", 95, State::Committed), evict_all);
        CHECK(c.ok && c.freed == 10 && L.totals().committed == 95 && g_evicted.size() == 1);
        CHECK(L.free_bytes() == 5);
        // impossible replacement: old 120 stays, a concurrent claim took the room
        Ledger T(100);
        CHECK(T.add(mk("a", 50, State::Committed)));
        // claim another 50 first -> full
        CHECK(T.claim_entry(mk("x", 50, State::Committed), evict_none).ok);
        auto before = T.totals();
        auto before_s = T.stats();
        c = T.claim_entry(mk("a", 60, State::Committed), evict_none);  // needs 10 more, none free
        CHECK(!c.ok && T.totals().committed == before.committed && T.stats().claims == before_s.claims + 1 &&
              T.stats().claim_failures == before_s.claim_failures + 1);
        CHECK(T.snapshot().size() == 2);  // old a intact, x intact
        // stats on invalid entry too
        auto s1 = T.stats();
        CHECK(!T.claim_entry(mk("", 0, State::Committed), evict_none).ok);
        CHECK(T.stats().claims == s1.claims + 1 && T.stats().claim_failures == s1.claim_failures + 1);
    }
    {   // concurrent claim_entry of the last room: exactly one wins, ledger stays consistent
        Ledger C(100);
        std::atomic<int> won{0};
        std::thread t1([&] {
            if (C.claim_entry(mk("t1", 80, State::Committed), evict_none).ok) ++won;
        });
        std::thread t2([&] {
            if (C.claim_entry(mk("t2", 80, State::Committed), evict_none).ok) ++won;
        });
        t1.join(); t2.join();
        CHECK(won.load() == 1);
        CHECK(C.totals().used() == 80);
        CHECK(C.stats().claims == 2 && C.stats().claim_failures == 1);
    }
    std::puts("ds4_mem_ledger_test: ALL OK");
    return 0;
}
