// tests/ds4_kv_fork_test.cpp - CPU-only checks for src/ds4/ds4_kv_fork.hpp.
#include "../src/ds4/ds4_kv_fork.hpp"
#include "../src/ds4/ds4_kv_fork_vmm.hpp"
#include <cstdio>
#include <vector>
#include <cstdint>

using namespace maya::ds4::kvfork;

namespace {
struct FakeVmm {
    struct State {
        std::vector<uint64_t> created, released, mapped, unmapped;
        uint64_t next = 100;
        int fail_create_at = -1;
    };
    static State st;
    static bool create(int, size_t, uint64_t& h, std::string&) {
        if (st.fail_create_at >= 0 && static_cast<int>(st.created.size()) == st.fail_create_at) return false;
        h = st.next++; st.created.push_back(h); return true;
    }
    static void release(int, uint64_t& h) { st.released.push_back(h); h = 0; }
    static bool map(int, size_t va, size_t, uint64_t h, const std::vector<int>&, void*, std::string&) {
        st.mapped.push_back(h ^ (va << 1)); return true;
    }
    static void unmap(int, size_t va, size_t, uint64_t h) { st.unmapped.push_back(h ^ (va << 1)); }
};
FakeVmm::State FakeVmm::st;

struct FailApi {
    static int calls;
    static bool create(int, size_t, uint64_t& h, std::string&) { ++calls; h = 7; return true; }
    static void release(int, uint64_t&) {}
    static bool map(int, size_t, size_t, uint64_t, const std::vector<int>&, void*, std::string&) { return true; }
    static void unmap(int, size_t, size_t, uint64_t) {}
};
int FailApi::calls = 0;
struct Fail2 : FailApi {
    static int n;
    static bool create(int d, size_t b, uint64_t& h, std::string& w) {
        if (n++ == 1) return false;
        return FailApi::create(d, b, h, w);
    }
};
int Fail2::n = 0;
}  // namespace

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    {   // append + checkpoint + fork: shared chunks are refcounted, appends are exclusive (CoW)
        Store S(4, 100);  // 4 tokens per 100-byte granule
        auto s = S.create_session(ShareClass::Ckv);
        CHECK(s.ok());
        CHECK(S.append(s.id, 8).ok());
        CHECK(S.charged_bytes() == 200 && S.consistent());
        auto snap = S.checkpoint(s.id);
        CHECK(snap.ok() && S.snapshot_count() == 1);
        CHECK(S.exclusive_bytes(snap.id) == 0);  // shared with the still-live session
        auto child = S.fork(snap.id);
        CHECK(child.ok());
        CHECK(S.append(child.id, 4).ok());
        CHECK(S.append(s.id, 4).ok());
        const Session* ps = S.session(s.id);
        const Session* cs = S.session(child.id);
        CHECK(ps && cs && ps->tokens == 12 && cs->tokens == 12);
        CHECK(S.charged_bytes() == 400);  // shared 200 + parent new 100 + child new 100
        CHECK(S.consistent());
        // parent/child appends are different chunks; shared prefix chunks are untouched
        const Span& pnew = ps->spans.back();
        const Span& cnew = cs->spans.back();
        CHECK(pnew.chunk != cnew.chunk && pnew.logical_start == 8 && cnew.logical_start == 8);
        // releasing the live sessions leaves the snapshot holding the shared prefix
        CHECK(S.release_session(s.id) && S.release_session(child.id));
        CHECK(S.charged_bytes() == 200 && S.consistent());
        CHECK(S.exclusive_bytes(snap.id) == 200);
        CHECK(S.release_snapshot(snap.id));
        CHECK(S.charged_bytes() == 0 && S.snapshot_count() == 0 && S.consistent());
        CHECK(S.stats().bytes_freed == 400 && S.stats().chunks_freed == 4);
    }
    {   // checkpoint floors to whole granules: the partial tail granule is not shared
        Store S(4, 100);
        auto s = S.create_session(ShareClass::Ik);
        CHECK(S.append(s.id, 6).ok());  // spans: 4 (full) + 2 (partial), 200 bytes
        auto snap = S.checkpoint(s.id, 6);
        CHECK(snap.ok());
        CHECK(S.snapshot(snap.id)->tokens == 4);
        CHECK(S.snapshot(snap.id)->spans.size() == 1);
        CHECK(S.exclusive_bytes(snap.id) == 0);  // the one shared chunk is still in the session
        auto child = S.fork(snap.id);
        CHECK(S.append(child.id, 2).ok());       // starts at logical 4, allocates its own tail
        CHECK(S.session(child.id)->tokens == 6);
        CHECK(S.session(child.id)->spans.front().chunk != S.session(child.id)->spans.back().chunk);
        CHECK(S.charged_bytes() == 300);         // session 200 + child tail 100; snapshot shares the prefix
        CHECK(S.consistent());
    }
    {   // non-shareable classes refuse checkpoint/fork; nothing is refcounted
        Store S(4, 100);
        for (ShareClass c : {ShareClass::WindowRing, ShareClass::Draft, ShareClass::Recent, ShareClass::Vision, ShareClass::Other}) {
            auto s = S.create_session(c);
            CHECK(S.append(s.id, 4).ok());
            auto r = S.checkpoint(s.id);
            CHECK(r.err == Err::NotShareable);
            CHECK(S.snapshot_count() == 0 && S.consistent());
        }
    }
    {   // snapshot quota and unaccepted state gates
        Store S(4, 100, 1);  // one snapshot at a time
        auto s = S.create_session(ShareClass::Ckv, /*accepted=*/false);
        CHECK(S.append(s.id, 4).ok());
        CHECK(S.checkpoint(s.id).err == Err::NotAccepted);
        auto ok = S.create_session(ShareClass::Ckv);
        CHECK(S.append(ok.id, 4).ok());
        auto a = S.checkpoint(ok.id);
        CHECK(a.ok());
        CHECK(S.checkpoint(ok.id).err == Err::Quota);
        CHECK(S.release_snapshot(a.id));
        CHECK(S.checkpoint(ok.id).ok());
    }
    {   // append backfills the private tail chunk: 4 x 500 tokens with gt=1024 use 2 granules, not 4
        Store A(1024, 1000);
        auto s = A.create_session(ShareClass::Ckv);
        CHECK(A.append(s.id, 500).ok());
        CHECK(A.charged_bytes() == 1000);
        CHECK(A.append(s.id, 500).ok());   // fills the remaining 524 of chunk 1
        CHECK(A.charged_bytes() == 1000);
        CHECK(A.append(s.id, 500).ok());   // 24 fill + 476 in a new chunk
        CHECK(A.charged_bytes() == 2000);
        CHECK(A.append(s.id, 500).ok());   // fills the new chunk to 976; still 2 granules
        CHECK(A.charged_bytes() == 2000);
        CHECK(A.session(s.id)->tokens == 2000);
        CHECK(A.consistent());
        auto sn = A.checkpoint(s.id, 2000);  // target 1024: shares only chunk 1
        CHECK(sn.ok() && A.snapshot(sn.id)->tokens == 1024);
        CHECK(A.snapshot(sn.id)->spans.size() == 1);
        CHECK(A.session(s.id)->spans[0].chunk != A.session(s.id)->spans[1].chunk);
        CHECK(A.session(s.id)->spans[0].len_tokens == 1024);
        CHECK(A.session(s.id)->spans[1].len_tokens == 976);
        // a shared tail chunk cannot be backfilled; a new append gets a new chunk
        auto child = A.fork(sn.id);
        CHECK(A.append(child.id, 100).ok());
        CHECK(A.session(child.id)->spans.size() == 2);  // shared prefix + new exclusive chunk
        CHECK(A.charged_bytes() == 3000);
        CHECK(A.consistent());
    }
    {   // eviction pricing: lower replay savings per exclusive byte first; pinned skipped
        Store P(4, 100);
        P.set_prefill_model(1.0, 4);  // replayable cap 4 tokens
        auto s1 = P.create_session(ShareClass::Ckv);
        CHECK(P.append(s1.id, 4).ok());  // 100B, saved 4ms -> 0.04 ms/byte
        auto snap1 = P.checkpoint(s1.id);
        CHECK(snap1.ok() && P.release_session(s1.id));
        auto s2 = P.create_session(ShareClass::Ckv);
        CHECK(P.append(s2.id, 8).ok());  // 200B, saved min(8,4)=4ms -> 0.02 ms/byte
        auto snap2 = P.checkpoint(s2.id);
        CHECK(snap2.ok() && P.release_session(s2.id));
        CHECK(P.exclusive_bytes(snap1.id) == 100 && P.exclusive_bytes(snap2.id) == 200);
        CHECK(P.value_per_byte(snap2.id) < P.value_per_byte(snap1.id));
        auto order = P.eviction_order();
        CHECK(order.size() == 2 && order[0] == snap2.id && order[1] == snap1.id);
        P.pin_snapshot(snap2.id, true);  // cheap but pinned: skip it, evict snap1
        auto ev = P.evict_snapshots(100);
        CHECK(ev.met_need && ev.freed_bytes == 100);
        CHECK(ev.evicted == std::vector<uint64_t>{snap1.id});
        CHECK(P.consistent() && P.charged_bytes() == 200 && P.snapshot_count() == 1);
        CHECK(P.release_snapshot(snap2.id) && P.charged_bytes() == 0 && P.consistent());
        CHECK(P.value_per_byte(9999) == 0.0);  // unknown id is not dereferenced
    }
    {   // bad config, failed checkpoint leaves zero side effects
        Store Z(0, 100);
        CHECK(Z.create_session(ShareClass::Ckv).err == Err::BadConfig);
        Store F(4, 100);
        auto s = F.create_session(ShareClass::Ckv);
        CHECK(F.append(s.id, 4).ok());
        const auto before = F.stats();
        CHECK(F.checkpoint(s.id, 8).err == Err::BadPosition);
        CHECK(F.snapshot_count() == 0 && F.stats().chunks_allocated == before.chunks_allocated);
        CHECK(F.consistent());
        CHECK(F.release_session(s.id) && F.charged_bytes() == 0 && F.consistent());
    }
    {   // a snapshot shared with a live session has exclusive_bytes 0 and cannot be evicted for bytes
        Store S(4, 100);
        S.set_prefill_model(5.0, 1000);
        auto s = S.create_session(ShareClass::Ckv);
        CHECK(S.append(s.id, 4).ok());
        auto sn = S.checkpoint(s.id);
        CHECK(S.exclusive_bytes(sn.id) == 0 && S.value_per_byte(sn.id) == 0.0);
        auto ev = S.evict_snapshots(100);
        CHECK(!ev.met_need && ev.freed_bytes == 0 && ev.evicted.empty());
        CHECK(S.snapshot_count() == 1 && S.consistent());
    }
    {   // byte budget refuses an append without leaking chunks
        Store B(4, 100, 0, 200);
        auto s = B.create_session(ShareClass::Ckv);
        CHECK(B.append(s.id, 8).ok());            // 200 bytes used
        CHECK(B.append(s.id, 4).err == Err::OutOfMemory);
        CHECK(B.charged_bytes() == 200 && B.consistent());
        CHECK(B.release_session(s.id) && B.charged_bytes() == 0 && B.consistent());
    }
    {   // Backing: one handle per allocated chunk; fork/checkpoint reuse handles; last ref frees
        struct FakeBacking : Backing {
            uint64_t next = 1, allocs = 0, releases = 0;
            std::vector<uint64_t> freed;
            int fail_at = -1;  // 0-based allocation index that fails (-1: never)
            bool allocate(uint64_t bytes, ShareClass, uint64_t& handle) override {
                if (fail_at >= 0 && static_cast<int>(allocs) == fail_at) return false;
                handle = next++; ++allocs; (void)bytes; return true;
            }
            void release(uint64_t handle) override { ++releases; freed.push_back(handle); }
        } F;
        Store S(4, 100, 0, 0, &F);
        auto s = S.create_session(ShareClass::Ckv);
        CHECK(S.append(s.id, 8).ok());
        CHECK(F.allocs == 2 && F.releases == 0);
        auto sn = S.checkpoint(s.id);
        CHECK(sn.ok());
        auto child = S.fork(sn.id);
        CHECK(child.ok());
        CHECK(S.append(child.id, 4).ok());
        CHECK(S.append(s.id, 4).ok());
        CHECK(F.allocs == 4);  // two prefix + two exclusive tails; fork/checkpoint allocate nothing
        const uint64_t h_prefix = S.handle_of_chunk(S.session(s.id)->spans[0].chunk);
        const uint64_t h_sub = S.handle_of_chunk(S.session(child.id)->spans.back().chunk);
        CHECK(h_prefix != 0 && h_sub != 0 && h_prefix != h_sub);
        CHECK(S.consistent());
        CHECK(S.release_session(s.id) && S.release_session(child.id));
        CHECK(F.releases == 2);  // the two exclusive tails; the prefix is still held by the snapshot
        CHECK(S.release_snapshot(sn.id));
        CHECK(F.releases == 4 && F.freed.size() == 4);
        CHECK(S.charged_bytes() == 0 && S.consistent());
        // backing allocation failure rolls back already-allocated handles and leaves the ledger untouched
        FakeBacking G; G.fail_at = 1;  // second chunk fails
        Store T(4, 100, 0, 0, &G);
        auto ts = T.create_session(ShareClass::Ckv);
        CHECK(T.append(ts.id, 8).err == Err::BackingFailed);
        CHECK(G.allocs == 1 && G.releases == 1);  // first handle released, no chunk leaked
        CHECK(T.charged_bytes() == 0 && T.session(ts.id)->tokens == 0 && T.consistent());
        {   // allocate succeeding with handle 0 is refused (0 is the no-backing sentinel)
            struct ZeroBacking : Backing {
                bool allocate(uint64_t, ShareClass, uint64_t& h) override { h = 0; return true; }
                void release(uint64_t) override {}
            };
            ZeroBacking Z;
            Store W(4, 100, 0, 0, &Z);
            auto ws = W.create_session(ShareClass::Ckv);
            CHECK(W.append(ws.id, 4).err == Err::BackingFailed);
            CHECK(W.charged_bytes() == 0 && W.session(ws.id)->tokens == 0 && W.consistent());
        }
        // set_backing refuses while chunks are live; accepts on an empty store
        FakeBacking H;
        Store V(4, 100);
        auto vs = V.create_session(ShareClass::Ckv);
        CHECK(V.append(vs.id, 4).ok());
        CHECK(!V.set_backing(&H));  // live chunk: handles must not move
        Store U(4, 100);
        CHECK(U.set_backing(&H));
    }
    {   // VMM adapter: native handles hidden; shared chunk maps to two VAs; release only on last ref
        FakeVmm::st = {};
        VmmBackingT<uint64_t, FakeVmm> B(0);
        Store S(4, 100, 0, 0, &B);
        auto s = S.create_session(ShareClass::Ckv);
        CHECK(S.append(s.id, 8).ok());
        CHECK(FakeVmm::st.created.size() == 2 && B.live_chunks() == 2 && B.live_bytes() == 200);
        auto sn = S.checkpoint(s.id);
        auto child = S.fork(sn.id);
        CHECK(child.ok() && S.append(child.id, 4).ok());
        CHECK(FakeVmm::st.created.size() == 3);  // fork allocated nothing, child tail one chunk
        const uint64_t h0 = S.handle_of_chunk(S.session(s.id)->spans[0].chunk);
        const uint64_t h1 = S.handle_of_chunk(S.session(child.id)->spans[0].chunk);
        CHECK(h0 == h1 && h0 >= 1 && h0 < 100);  // local id, same handle for the shared prefix
        CHECK(B.map_into_view(h0, 0x1000, {0}, nullptr));
        CHECK(B.map_into_view(h0, 0x2000, {0}, nullptr));  // same native handle in two slot VAs
        CHECK(B.view_maps(h0) == 2 && FakeVmm::st.mapped.size() == 2);
        CHECK(FakeVmm::st.mapped[0] != FakeVmm::st.mapped[1]);
        CHECK(B.unmap_view(h0, 0x1000) && B.view_maps(h0) == 1 && FakeVmm::st.unmapped.size() == 1);
        CHECK(!B.unmap_view(999, 0x3000));
        // a release with a live view is refused (the pool unmaps before the last release)
        B.release(h0);
        CHECK(B.stats().release_blocked == 1 && B.live(h0));
        CHECK(B.unmap_view(h0, 0x2000) && B.all_views_unmapped(h0) && B.view_maps(h0) == 0);
        CHECK(S.release_session(s.id) && S.release_session(child.id));
        CHECK(FakeVmm::st.released.size() == 1);  // child's exclusive tail freed; shared prefix still held
        CHECK(S.release_snapshot(sn.id));
        CHECK(FakeVmm::st.released.size() == 3 && B.live_chunks() == 0 && B.live_bytes() == 0);
        CHECK(FakeVmm::st.released[0] != 0 && FakeVmm::st.released.size() == FakeVmm::st.created.size());
        CHECK(S.charged_bytes() == 0 && S.consistent());
    }
    {   // VMM adapter create failure propagates as BackingFailed and releases nothing
        FailApi::calls = 0; Fail2::n = 0;
        VmmBackingT<uint64_t, Fail2> B(0);
        Store S(4, 100, 0, 0, &B);
        auto s = S.create_session(ShareClass::Ckv);
        CHECK(S.append(s.id, 8).err == Err::BackingFailed);
        CHECK(S.charged_bytes() == 0 && B.live_chunks() == 0 && S.consistent());
    }
    std::puts("ds4_kv_fork_test: ALL OK");
    return 0;
}
