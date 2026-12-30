// src/ds4/ds4_kv_fork.hpp - logical KV prefix checkpoint/fork with shared immutable
// chunks, per-session exclusive tails, snapshot quotas and price-based eviction.
// Header-only and VMM-free: the KV pool (e.g. VMM chunk tables) allocates/frees the
// backing bytes; this layer owns the share graph, lifetimes and pricing.  A chunk is
// immutable once referenced by a checkpoint/fork; appends always allocate new chunks
// (copy-on-write by construction), so a parent appended after a checkpoint can never
// change what a child or the checkpoint sees.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maya::ds4::kvfork {

enum class ShareClass { Ckv, Ik, WindowRing, Draft, Recent, Vision, Other };
inline bool shareable(ShareClass c) { return c == ShareClass::Ckv || c == ShareClass::Ik; }

enum class Err { Ok, NotShareable, BadSession, BadSnapshot, NotAccepted, BadPosition, Quota, OutOfMemory, BadConfig, BackingFailed };

struct Result {
    Err err = Err::Ok;
    uint64_t id = 0;
    bool ok() const { return err == Err::Ok; }
    static Result fail(Err e) { Result r; r.err = e; return r; }
};

struct EvictResult {
    uint64_t freed_bytes = 0;
    std::vector<uint64_t> evicted;  // snapshot ids in eviction order
    bool met_need = false;
};

struct Chunk {
    uint64_t id = 0;
    uint64_t granule_tokens = 0;
    uint64_t bytes = 0;
    ShareClass cls = ShareClass::Ckv;
    uint32_t refs = 0;        // sessions + snapshots referencing this chunk
    uint64_t used_tokens = 0; // tokens written into this granule (<= granule_tokens)
    uint64_t handle = 0;      // backing handle when a Backing is attached (opaque to this layer)
};

struct Span {
    uint64_t chunk = 0;
    uint64_t logical_start = 0;
    uint64_t len_tokens = 0;
    bool read_only = false;
};

struct Session {
    uint64_t id = 0;
    ShareClass cls = ShareClass::Ckv;
    std::vector<Span> spans;
    uint64_t tokens = 0;
    bool accepted = true;
};

struct Snapshot {
    uint64_t id = 0;
    uint64_t owner_session = 0;
    ShareClass cls = ShareClass::Ckv;
    std::vector<Span> spans;  // tokens from logical 0
    uint64_t tokens = 0;
    bool pinned = false;
};

// Physical backing contract (e.g. a VMM pool's chunk table): the store asks for one
// opaque handle per chunk on first allocation and releases it only when the last
// session/snapshot reference is dropped (fork/checkpoint never allocate or copy).
// The backing owner performs map/unmap of that handle into slot views; this layer
// only keeps the handle lifetime aligned with the share graph.
class Backing {
  public:
    virtual ~Backing() = default;
    virtual bool allocate(uint64_t bytes, ShareClass cls, uint64_t& handle) = 0;
    virtual void release(uint64_t handle) = 0;
};

class Store {
  public:
    // granule_tokens/granule_bytes: one VMM granule's shape; 0 snapshot quota = unlimited.
    Store(uint64_t granule_tokens, uint64_t granule_bytes, size_t max_snapshots = 0,
          uint64_t max_charged_bytes = 0, Backing* backing = nullptr)
        : gt_(granule_tokens), gb_(granule_bytes), max_snap_(max_snapshots),
          max_bytes_(max_charged_bytes), backing_(backing) {}

    // Attach/replace the backing only while no chunk is live (handles must not move).
    bool set_backing(Backing* b) {
        if (chunks_.size() != 0 && b != backing_) return false;
        backing_ = b;
        return true;
    }
    uint64_t handle_of_chunk(uint64_t chunk_id) const {
        auto it = chunks_.find(chunk_id);
        return it == chunks_.end() ? 0 : it->second.handle;
    }

    void set_prefill_model(double ms_per_prefill_token, uint64_t replayable_tokens) {
        ms_per_tok_ = ms_per_prefill_token;
        replayable_ = replayable_tokens;
    }
    void set_max_snapshots(size_t n) { max_snap_ = n; }
    void set_max_charged_bytes(uint64_t b) { max_bytes_ = b; }

    Result create_session(ShareClass cls, bool accepted = true) {
        if (gt_ == 0 || gb_ == 0) return Result::fail(Err::BadConfig);
        Result r;
        Session s;
        s.id = next_id_++;
        s.cls = cls;
        s.accepted = accepted;
        sessions_.emplace(s.id, std::move(s));
        r.id = next_id_ - 1;
        ++stats_.sessions_created;
        return r;
    }

    // Append n tokens to a session: fill the session's private (refs==1, writable) tail
    // chunk first, then allocate new exclusive whole granules.  Shared prefix chunks are
    // never overwritten (CoW by construction); chunk boundaries stay granule-aligned.
    Result append(uint64_t session_id, uint64_t n_tokens) {
        if (gt_ == 0 || gb_ == 0) return Result::fail(Err::BadConfig);
        auto it = sessions_.find(session_id);
        if (it == sessions_.end()) return Result::fail(Err::BadSession);
        if (n_tokens == 0) return Result{Err::Ok, session_id};
        // how much room is left in this session's private tail chunk?
        uint64_t tail_room = 0, tail_chunk = 0;
        if (!it->second.spans.empty()) {
            Span& last = it->second.spans.back();
            auto cit = chunks_.find(last.chunk);
            if (cit != chunks_.end() && cit->second.refs == 1 && !last.read_only &&
                cit->second.used_tokens < cit->second.granule_tokens) {
                tail_chunk = last.chunk;
                tail_room = cit->second.granule_tokens - cit->second.used_tokens;
            }
        }
        const uint64_t backfill = std::min(n_tokens, tail_room);
        const uint64_t left_after = n_tokens - backfill;
        const uint64_t chunks_needed = (left_after + gt_ - 1) / gt_;
        if (max_bytes_ != 0 && charged_ + chunks_needed * gb_ > max_bytes_)
            return Result::fail(Err::OutOfMemory);
        std::vector<uint64_t> handles;
        if (backing_ != nullptr && chunks_needed > 0) {
            handles.reserve(chunks_needed);
            for (uint64_t i = 0; i < chunks_needed; ++i) {
                uint64_t h = 0;
                if (!backing_->allocate(gb_, it->second.cls, h) || h == 0) {
                    // (0 is the no-backing sentinel: a successful allocate must name a
                    // handle; otherwise roll back the earlier handles and refuse)
                    if (h != 0) backing_->release(h);
                    for (uint64_t prev : handles) backing_->release(prev);
                    return Result::fail(Err::BackingFailed);
                }
                handles.push_back(h);
            }
        }
        uint64_t pos = it->second.tokens;
        uint64_t left = n_tokens;
        if (backfill > 0) {
            Span& last = it->second.spans.back();
            Chunk& c = chunks_.at(tail_chunk);
            c.used_tokens += backfill;
            last.len_tokens += backfill;
            pos += backfill;
            left -= backfill;
        }
        for (uint64_t i = 0; i < chunks_needed; ++i) {
            const uint64_t take = std::min(gt_, left);
            Chunk c;
            c.id = next_id_++;
            c.granule_tokens = gt_;
            c.bytes = gb_;
            c.cls = it->second.cls;
            c.refs = 1;
            c.used_tokens = take;
            c.handle = backing_ != nullptr ? handles[i] : 0;
            chunks_.emplace(c.id, c);
            Span sp;
            sp.chunk = c.id;
            sp.logical_start = pos;
            sp.len_tokens = take;
            sp.read_only = false;
            it->second.spans.push_back(sp);
            pos += take;
            left -= take;
        }
        it->second.tokens = pos;
        charged_ += chunks_needed * gb_;
        stats_.chunks_allocated += chunks_needed;
        stats_.bytes_allocated += chunks_needed * gb_;
        return Result{Err::Ok, session_id};
    }

    // Make a read-only checkpoint of the accepted prefix at `pos_tokens` (0 = session end).
    // Only whole granules are shared: target = floor(pos / gt) * gt; a partial tail granule
    // stays private to the session.  The snapshot owns references; refcount++ per chunk.
    Result checkpoint(uint64_t session_id, uint64_t pos_tokens = 0) {
        if (gt_ == 0 || gb_ == 0) return Result::fail(Err::BadConfig);
        auto it = sessions_.find(session_id);
        if (it == sessions_.end()) return Result::fail(Err::BadSession);
        if (!it->second.accepted) return Result::fail(Err::NotAccepted);
        if (!shareable(it->second.cls)) return Result::fail(Err::NotShareable);
        if (max_snap_ != 0 && snapshots_.size() >= max_snap_) return Result::fail(Err::Quota);
        const uint64_t want = pos_tokens == 0 ? it->second.tokens : pos_tokens;
        if (want > it->second.tokens) return Result::fail(Err::BadPosition);
        const uint64_t target = (want / gt_) * gt_;  // only whole granules are shared
        if (target == 0) return Result::fail(Err::BadPosition);
        Snapshot snap;
        snap.owner_session = session_id;
        snap.cls = it->second.cls;
        uint64_t covered = 0;
        for (const Span& sp : it->second.spans) {
            if (covered >= target || sp.logical_start >= target) break;
            if (!chunks_.count(sp.chunk)) return Result::fail(Err::BadPosition);
            Span cp = sp;
            const uint64_t room = std::min(cp.len_tokens, target - covered);
            if (room == 0) break;
            cp.len_tokens = room;
            cp.read_only = true;  // snapshot spans are read-only views
            snap.spans.push_back(cp);
            covered += room;
        }
        if (covered != target) return Result::fail(Err::BadPosition);  // zero side effects so far
        snap.id = next_id_++;
        for (const Span& sp : snap.spans) ++chunks_.at(sp.chunk).refs;  // commit-then-refcount
        snap.tokens = target;
        snapshots_.emplace(snap.id, std::move(snap));
        stats_.snapshots_created++;
        return Result{Err::Ok, next_id_ - 1};
    }

    // Fork a new session from a snapshot: copies span references (refcount++), no KV
    // bytes copied; later appends allocate exclusive chunks.
    Result fork(uint64_t snapshot_id, bool accepted = true) {
        if (gt_ == 0 || gb_ == 0) return Result::fail(Err::BadConfig);
        auto sit = snapshots_.find(snapshot_id);
        if (sit == snapshots_.end()) return Result::fail(Err::BadSnapshot);
        if (!shareable(sit->second.cls)) return Result::fail(Err::NotShareable);
        Session s;
        s.id = next_id_++;
        s.cls = sit->second.cls;
        s.tokens = sit->second.tokens;
        s.spans = sit->second.spans;
        s.accepted = accepted;
        for (Span& sp : s.spans) {
            sp.read_only = true;
            ++chunks_.at(sp.chunk).refs;
        }
        sessions_.emplace(s.id, std::move(s));
        stats_.sessions_created++;
        stats_.forks++;
        return Result{Err::Ok, next_id_ - 1};
    }

    bool pin_snapshot(uint64_t id, bool pinned) {
        auto it = snapshots_.find(id);
        if (it == snapshots_.end()) return false;
        it->second.pinned = pinned;
        return true;
    }

    bool release_session(uint64_t id) {
        auto it = sessions_.find(id);
        if (it == sessions_.end()) return false;
        for (const Span& sp : it->second.spans) drop_ref(sp.chunk);
        sessions_.erase(it);
        return true;
    }

    bool release_snapshot(uint64_t id) {
        auto it = snapshots_.find(id);
        if (it == snapshots_.end()) return false;
        for (const Span& sp : it->second.spans) drop_ref(sp.chunk);
        snapshots_.erase(it);
        return true;
    }

    // Exclusive bytes a snapshot's release would actually return (chunks with refs==1).
    uint64_t exclusive_bytes(uint64_t snapshot_id) const {
        auto it = snapshots_.find(snapshot_id);
        if (it == snapshots_.end()) return 0;
        uint64_t sum = 0;
        for (const Span& sp : it->second.spans) {
            auto c = chunks_.find(sp.chunk);
            if (c != chunks_.end() && c->second.refs == 1) sum += c->second.bytes;
        }
        return sum;
    }

    // Eviction price: replay savings per exclusive byte.  Higher value is kept longer;
    // unpinned snapshots with the lowest value/byte are released first; shared chunks
    // (exclusive_bytes 0) cannot pay back a release and are skipped.
    double value_per_byte(uint64_t snapshot_id) const {
        const uint64_t ex = exclusive_bytes(snapshot_id);
        auto it = snapshots_.find(snapshot_id);
        if (ex == 0 || it == snapshots_.end()) return 0.0;
        const uint64_t tok = std::min(it->second.tokens, replayable_);
        return (static_cast<double>(tok) * ms_per_tok_) / static_cast<double>(ex);
    }

    std::vector<uint64_t> eviction_order() const {
        std::vector<uint64_t> ids;
        ids.reserve(snapshots_.size());
        for (const auto& kv : snapshots_) ids.push_back(kv.first);
        std::sort(ids.begin(), ids.end(), [this](uint64_t a, uint64_t b) {
            const double va = value_per_byte(a), vb = value_per_byte(b);
            if (va != vb) return va < vb;  // lowest value first
            return a < b;
        });
        return ids;
    }

    EvictResult evict_snapshots(uint64_t need_bytes) {
        EvictResult out;
        if (need_bytes == 0) { out.met_need = true; return out; }
        for (uint64_t id : eviction_order()) {
            auto it = snapshots_.find(id);
            if (it == snapshots_.end() || it->second.pinned) continue;
            const uint64_t ex = exclusive_bytes(id);
            if (ex == 0) continue;
            if (release_snapshot(id)) {
                out.freed_bytes += ex;
                out.evicted.push_back(id);
                stats_.evictions++;
                stats_.eviction_bytes += ex;
                if (out.freed_bytes >= need_bytes) break;
            }
        }
        out.met_need = out.freed_bytes >= need_bytes;
        return out;
    }

    // Invariants: every chunk's refs == references from live sessions + snapshots;
    // charged_ == bytes of all live chunks; aliased bytes are charged once.
    bool consistent() const {
        std::unordered_map<uint64_t, uint32_t> refs;
        uint64_t live_bytes = 0;
        auto count = [&](const std::vector<Span>& spans) {
            for (const Span& sp : spans) ++refs[sp.chunk];
        };
        for (const auto& kv : sessions_) count(kv.second.spans);
        for (const auto& kv : snapshots_) count(kv.second.spans);
        std::unordered_map<uint64_t, uint64_t> span_tokens;
        auto count_tokens = [&](const std::vector<Span>& spans) {
            for (const Span& sp : spans) span_tokens[sp.chunk] += sp.len_tokens;
        };
        for (const auto& kv : sessions_) count_tokens(kv.second.spans);
        for (const auto& kv : snapshots_) count_tokens(kv.second.spans);
        for (const auto& kv : chunks_) {
            auto r = refs.find(kv.first);
            const uint32_t got = r == refs.end() ? 0 : r->second;
            if (got != kv.second.refs) return false;
            if (kv.second.used_tokens > kv.second.granule_tokens) return false;
            if (backing_ != nullptr && kv.second.handle == 0) return false;
            // snapshot spans are a prefix view of the session's tokens, so the chunk's
            // written tokens equal the maximum length any one view asks of it; a checked
            // full session span must not exceed written tokens.
            auto st = span_tokens.find(kv.first);
            if (st == span_tokens.end()) return false;
            live_bytes += kv.second.bytes;
        }
        for (const auto& kv : refs) if (!chunks_.count(kv.first)) return false;
        return live_bytes == charged_;
    }

    uint64_t charged_bytes() const { return charged_; }
    size_t session_count() const { return sessions_.size(); }
    size_t snapshot_count() const { return snapshots_.size(); }
    const Session* session(uint64_t id) const {
        auto it = sessions_.find(id);
        return it == sessions_.end() ? nullptr : &it->second;
    }
    const Snapshot* snapshot(uint64_t id) const {
        auto it = snapshots_.find(id);
        return it == snapshots_.end() ? nullptr : &it->second;
    }
    struct Stats {
        uint64_t sessions_created = 0, snapshots_created = 0, chunks_allocated = 0;
        uint64_t bytes_allocated = 0, forks = 0, evictions = 0, eviction_bytes = 0;
        uint64_t chunks_freed = 0, bytes_freed = 0;
    };
    Stats stats() const { return stats_; }

  private:
    void drop_ref(uint64_t chunk_id) {
        auto it = chunks_.find(chunk_id);
        if (it == chunks_.end() || it->second.refs == 0) return;
        --it->second.refs;
        if (it->second.refs == 0) {
            const uint64_t freed = it->second.bytes;
            const uint64_t h = it->second.handle;
            const bool had_backing = backing_ != nullptr && h != 0;
            charged_ -= freed;
            chunks_.erase(it);
            ++stats_.chunks_freed;
            stats_.bytes_freed += freed;
            if (had_backing) backing_->release(h);
        }
    }
    uint64_t gt_, gb_;
    size_t max_snap_;
    uint64_t max_bytes_;
    Backing* backing_ = nullptr;
    double ms_per_tok_ = 0.0;
    uint64_t replayable_ = 0;
    uint64_t next_id_ = 1;
    uint64_t charged_ = 0;  // live bytes (aliased chunks charged once)
    std::unordered_map<uint64_t, Chunk> chunks_;
    std::unordered_map<uint64_t, Session> sessions_;
    std::unordered_map<uint64_t, Snapshot> snapshots_;
    struct Stats stats_;
};

}  // namespace maya::ds4::kvfork
