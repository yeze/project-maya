// tests/ds4_kv_pool_test.cpp - CPU unit tests for the shared KV pool lease state machine.
#include "../src/ds4/ds4_kv_pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using maya::ds4::kvpool::Lease;
using maya::ds4::kvpool::IdleYield;
using maya::ds4::kvpool::Metrics;
using maya::ds4::kvpool::Pool;

static int failures = 0;
#define CHECK(x)                                                          \
    do {                                                                  \
        if (!(x)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

static void test_init_and_invalid() {
    Pool p;
    CHECK(!p.inited());
    CHECK(!p.init(0, 100));
    CHECK(!p.init(100, 0));
    CHECK(!p.init(50, 100));
    Pool q(400, 100);
    CHECK(q.inited());
    CHECK(q.total_chunks() == 4 && q.free_chunks() == 4 && q.used_chunks() == 0);
    CHECK(q.create(1) == 0);   // a 0/1-token lease still owns one granule
    CHECK(q.used_chunks() == 1 && q.free_chunks() == 3);
    const Lease* l = q.find(0);
    CHECK(l != nullptr && l->chunks == 1 && l->tokens == 100);
}

static void test_grow_and_release() {
    Pool p(400, 100);
    int a = p.create(100), b = p.create(100);
    CHECK(a == 0 && b == 1);
    CHECK(p.used_chunks() == 2 && p.free_chunks() == 2);
    CHECK(p.ensure(a, 300));
    CHECK(p.find(a)->chunks == 3 && p.find(a)->tokens == 300);
    CHECK(p.used_chunks() == 4 && p.free_chunks() == 0);
    CHECK(p.metrics().grows == 1);
    CHECK(p.ensure(a, 250));   // already covered (3 chunks) - no new grow, token stamp stays >= need
    CHECK(p.metrics().grows == 1);
    p.release(a);
    CHECK(p.used_chunks() == 1 && p.free_chunks() == 3);
    CHECK(p.find(a) == nullptr);
}

static void test_shrink_idle() {
    Pool p(400, 100);
    int a = p.create(300);
    int b = p.create(100);
    p.set_busy(a, true);   // a busy lease is never shrunk
    // nothing idle above one granule: b is 1 chunk
    CHECK(p.shrink_idle() == 0);
    p.set_busy(a, false);
    CHECK(p.shrink_idle() == 2);
    CHECK(p.find(a)->chunks == 1 && p.find(a)->tokens == 100);
    CHECK(p.used_chunks() == 2 && p.free_chunks() == 2);
    CHECK(p.metrics().shrinks == 1);
    (void) b;
}

static void test_pressure_and_reclaim() {
    Pool p(400, 100);
    int a = p.create(300);   // 3 chunks
    int b = p.create(100);   // 1 chunk, pool full
    p.set_busy(b, true);     // b is mid-flight, asking for 2
    // ensure: no free, shrink idle a (3->1, frees 2), then grant b's second chunk
    CHECK(p.ensure(b, 200));
    CHECK(p.find(a)->chunks == 1 && p.find(b)->chunks == 2);
    CHECK(p.used_chunks() == 3 && p.free_chunks() == 1);
    CHECK(p.metrics().pressure_events == 1);
    CHECK(p.metrics().shrinks == 1);
    CHECK(p.metrics().grows == 1);   // a's initial create is not a grow; b's ensure grew it once
}

static void test_preempt_only_prefill() {
    Pool p(400, 100);
    int a = p.create(300, true);   // prefill, 3 chunks
    int b = p.create(100);
    p.set_busy(a, true);           // in flight prefill -> preemptable
    p.set_busy(b, true);           // decoding session, do not preempt
    CHECK(p.ensure(b, 200));       // wants 2 chunks, none free until a is preempted
    CHECK(p.find(b)->chunks == 2);
    CHECK(p.find(a)->chunks == 1);
    CHECK(p.metrics().preemptions == 1);
    CHECK(p.metrics().pressure_events == 1);
}

static void test_no_preempt_decode_and_overflow() {
    Pool p(400, 100);
    const int a = p.create(300);   // a decoding lease: busy, not a prefill, holds 3 of the 4 chunks
    CHECK(a >= 0);
    p.set_busy(a, true);
    const int b = p.create(100);   // takes the last chunk; the pool is full
    CHECK(b >= 0);
    // b grows under pressure: a is busy but decoding -> never a preemption victim, the grow is refused
    CHECK(!p.ensure(b, 200));
    CHECK(p.find(a)->chunks == 3);   // a keeps everything it holds
    CHECK(p.find(b)->chunks == 1);
    CHECK(p.metrics().preemptions == 0);
    CHECK(p.metrics().pressure_events == 1);
    Pool q(200, 100);
    (void) q.create(100);
    const int y = q.create(50);   // one granule; pool has 0 free
    CHECK(y >= 0);
    CHECK(!q.ensure(y, 200));     // wants 2 chunks but pool has only 2 total and x holds one
    CHECK(q.metrics().pressure_events == 1);
    CHECK(q.find(y)->chunks == 1);
    // x is busy decoding -> untouched
}

static void test_reclaim_idle_lru() {
    Pool p(600, 100);   // 6 chunks
    int a = p.create(300);   // 3 chunks, oldest (tick 1)
    int b = p.create(200);   // 2 chunks
    int c = p.create(100);   // 1 chunk, the requester
    p.set_busy(c, true);
    CHECK(p.ensure(c, 200));   // needs +1 chunk: reclaims idle least-recently-used first (a: 3->1)
    CHECK(p.find(a)->chunks == 1 && p.find(a)->tokens == 100);
    CHECK(p.find(b)->chunks == 2);   // enough was freed from a alone: b keeps its cached conversation
    CHECK(p.find(c)->chunks == 2);
    CHECK(p.used_chunks() == 5 && p.free_chunks() == 1);
    CHECK(p.metrics().shrinks == 1);
    // touch b (its tick refreshes), then free both; the next pressure picks the other idle lease first
    p.set_busy(b, true);
    CHECK(p.ensure(b, 200));
    p.set_busy(b, false);
    p.set_busy(c, false);
    CHECK(p.ensure(c, 300));   // c (tick now newest of the two idle) grows: the older idle a is already 1 chunk
    CHECK(p.find(a)->chunks == 1);
}

static void test_create_over_budget_and_unknown() {
    Pool p(200, 100);
    const int a = p.create(200);   // 2 chunks: the whole pool
    CHECK(a == 0 && p.used_chunks() == 2 && p.free_chunks() == 0);
    CHECK(p.create(100) == -1);    // no room for another lease
    CHECK(p.metrics().pressure_events == 1);
    CHECK(p.metrics().leases == 1);
    CHECK(!p.ensure(999, 200));    // an unknown lease: refused, the pool untouched
    CHECK(p.find(999) == nullptr && p.used_chunks() == 2 && p.free_chunks() == 0);
    p.release(999);                // an unknown release: a no-op
    CHECK(p.used_chunks() == 2 && p.free_chunks() == 0);
    CHECK(!p.ensure(a, 300));      // above the whole pool: refused, the lease stays one chunk
    CHECK(p.find(a)->chunks == 2);
    p.release(a);
    CHECK(p.used_chunks() == 0 && p.free_chunks() == 2 && p.metrics().leases == 0);
}

static void test_preempt_stops_when_enough() {
    Pool p(500, 100);              // 5 chunks
    const int v1 = p.create(200, true);   // 2 chunks, oldest
    const int v2 = p.create(200, true);   // 2 chunks
    const int r = p.create(100);          // 1 chunk: the pool is full
    p.set_busy(v1, true);
    p.set_busy(v2, true);
    p.set_busy(r, true);
    CHECK(p.ensure(r, 200));       // needs one more chunk: only the oldest prefill is preempted
    CHECK(p.find(v1)->chunks == 1 && p.find(v2)->chunks == 2 && p.find(r)->chunks == 2);
    CHECK(p.metrics().preemptions == 1);
    CHECK(p.metrics().pressure_events == 1);
    CHECK(p.used_chunks() == 5 && p.free_chunks() == 0);
}

static void test_metrics_snapshot() {
    Pool p(1000, 100);
    const int a = p.create(100), b = p.create(200);
    p.ensure(a, 400);
    p.set_busy(a, false);
    p.set_busy(b, true);
    p.shrink_idle();
    p.add_abort();
    const Metrics m = p.metrics();
    CHECK(m.total_chunks == 10);
    CHECK(m.leases == 2);
    CHECK(m.used_chunks + m.free_chunks == m.total_chunks);
    CHECK(m.aborts == 1);
    CHECK(m.grows >= 1 && m.shrinks >= 1);
}

static void test_idle_age_filter_reclaim() {
    Pool p(600, 100);              // 6 chunks
    const int a = p.create(300);   // 3 chunks, released long ago
    const int b = p.create(200);   // 2 chunks, released just now
    const int c = p.create(100);   // requester
    p.set_busy(a, false, 1000.0);
    p.set_busy(b, false, 9000.0);
    p.set_busy(c, true, 10000.0);
    // c needs 2 more chunks: only a is idle for 5000 ms or more, so b's cached conversation stays
    CHECK(p.ensure(c, 300, 10000.0, 5000.0));
    CHECK(p.find(a)->chunks == 1 && p.find(a)->tokens == 100);
    CHECK(p.find(b)->chunks == 2 && p.find(b)->tokens == 200);
    CHECK(p.find(c)->chunks == 3);
    CHECK(p.metrics().shrinks == 1);
    // the boundary counts as idle long enough (5000 ms exactly)
    p.set_busy(b, true, 10000.0);
    p.set_busy(b, false, 15000.0);
    CHECK(p.reclaim_idle(1, 20000.0, 5000.0) == 1);
    CHECK(p.find(b)->chunks == 1);   // c (busy) unchanged; b now 1 chunk
    CHECK(p.find(c)->chunks == 3);
    p.release(c);
    // a release time replaced by a later one: last activity wins, not the earlier stamp
    const int d = p.create(200);     // 2 chunks
    p.set_busy(d, true, 1000.0);
    p.set_busy(d, false, 30000.0);
    CHECK(p.reclaim_idle(1, 32000.0, 5000.0) == 0);   // idle 2000 ms < 5000 ms: protected
    CHECK(p.find(d)->chunks == 2);
}

static void test_idle_age_filter_blocks_preempt() {
    Pool p(500, 100);                        // 5 chunks, full
    const int x = p.create(200);             // idle, active recently (protected)
    const int y = p.create(200, true);       // busy prefill (preemptable)
    const int r = p.create(100);             // busy requester
    p.set_busy(x, false, 9000.0);
    p.set_busy(y, true, 9000.0);
    p.set_busy(r, true, 10000.0);
    // r asks for 300 (needs +2): x idle 1000 ms < 5000 ms; only y may be preempted (frees 1), so ensure fails
    CHECK(!p.ensure(r, 300, 10000.0, 5000.0));
    CHECK(p.find(x)->chunks == 2);   // the hot idle lease kept its cached conversation
    CHECK(p.find(y)->chunks == 1);
    CHECK(p.find(r)->chunks == 1);
    CHECK(p.metrics().preemptions == 1);
    // with the switch off the same state reclaims x instead of failing
    CHECK(p.ensure(r, 300, 10000.0, 0.0));
    CHECK(p.find(x)->chunks == 1 && p.find(r)->chunks == 3);
}

static void test_idle_kv_yield() {
    Pool p(600, 100);              // 6 chunks, full
    const int a = p.create(300);   // 3 chunks, old
    const int b = p.create(200);   // 2 chunks, fresh
    const int c = p.create(100);   // 1 chunk, busy
    p.set_busy(a, false, 1000.0);
    p.set_busy(b, false, 9000.0);
    p.set_busy(c, true, 10000.0);
    IdleYield r = p.idle_kv_yield(2, 10000.0, 5000.0);
    CHECK(r.ok && r.freed_chunks == 2 && r.freed_tokens == 200);
    CHECK(r.need_chunks == 2);
    CHECK(p.find(a)->chunks == 1);
    CHECK(p.find(b)->chunks == 2);   // fresh idle lease untouched
    CHECK(p.find(c)->chunks == 1);   // busy lease untouched
    // nothing left that is old enough: reason names it, nothing shrinks
    IdleYield r2 = p.idle_kv_yield(1, 10000.0, 5000.0);
    CHECK(!r2.ok && r2.freed_chunks == 0 && r2.freed_tokens == 0);
    CHECK(std::string(r2.reason) == "no_lease_idle_enough");
    CHECK(p.find(b)->chunks == 2);
    // threshold 0: the explicit yield falls back to every idle lease (LRU order)
    IdleYield r3 = p.idle_kv_yield(1, 10000.0, 0.0);
    CHECK(r3.ok && r3.freed_chunks == 1 && r3.freed_tokens == 100);
    CHECK(p.find(b)->chunks == 1);
    // need 0 is a free no-op
    IdleYield r4 = p.idle_kv_yield(0, 10000.0, 5000.0);
    CHECK(r4.ok && r4.freed_chunks == 0);
    CHECK(std::string(r4.reason) == "nothing_needed");
    Pool offp;
    CHECK(std::string(offp.idle_kv_yield(1).reason) == "not_init");
}

static void test_idle_kv_yield_short_and_lru_order() {
    Pool p(500, 100);              // 5 chunks, full
    const int a = p.create(200);   // 2 chunks, oldest (tick 1)
    const int b = p.create(200);   // 2 chunks, newer (tick 2)
    const int c = p.create(100);   // 1 chunk, busy
    p.set_busy(a, false, 1000.0);
    p.set_busy(b, false, 2000.0);
    p.set_busy(c, true, 10000.0);
    IdleYield r = p.idle_kv_yield(10, 10000.0, 5000.0);   // asks for more than any idle lease holds
    CHECK(!r.ok && r.freed_chunks == 2 && r.freed_tokens == 200);
    CHECK(std::string(r.reason) == "short");
    CHECK(p.find(a)->chunks == 1 && p.find(b)->chunks == 1);
    CHECK(p.metrics().shrinks == 2);
    // a second call finds no idle lease above one granule
    IdleYield r2 = p.idle_kv_yield(1, 10000.0, 5000.0);
    CHECK(!r2.ok && r2.freed_chunks == 0);
    CHECK(std::string(r2.reason) == "no_idle_lease");
}

static void test_shrink_idle_age_filter() {
    Pool p(800, 100);
    const int a = p.create(300);   // old idle
    const int b = p.create(300);   // fresh idle
    p.set_busy(a, false, 1000.0);
    p.set_busy(b, false, 9000.0);
    CHECK(p.shrink_idle(10000.0, 5000.0) == 2);   // only a shrinks (3 -> 1)
    CHECK(p.find(a)->chunks == 1 && p.find(b)->chunks == 3);
    CHECK(p.shrink_idle(20000.0, 5000.0) == 2);   // now b is old enough too
    CHECK(p.find(b)->chunks == 1);
    CHECK(p.metrics().shrinks == 2);
}

int main() {
    test_init_and_invalid();
    test_grow_and_release();
    test_shrink_idle();
    test_pressure_and_reclaim();
    test_reclaim_idle_lru();
    test_preempt_only_prefill();
    test_no_preempt_decode_and_overflow();
    test_create_over_budget_and_unknown();
    test_preempt_stops_when_enough();
    test_metrics_snapshot();
    test_idle_age_filter_reclaim();
    test_idle_age_filter_blocks_preempt();
    test_idle_kv_yield();
    test_idle_kv_yield_short_and_lru_order();
    test_shrink_idle_age_filter();
    if (failures == 0) {
        std::printf("ds4_kv_pool_test: ALL OK; 15 tests passed\n");
        return 0;
    }
    std::printf("ds4_kv_pool_test: %d FAILURES\n", failures);
    return 1;
}
