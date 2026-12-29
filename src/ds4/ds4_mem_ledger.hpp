// src/ds4/ds4_mem_ledger.hpp - one byte ledger per store: every byte held is one entry;
// owners keep their eviction policy, the ledger only registers, accounts, reconciles and
// mediates claims.  Header-only and CUDA-free so CPU tests build it directly.
//
// States: Committed (active request bytes/state), Reserve (in-flight growth the cache must
// not take), Cache (evictable; the owner gives value_per_byte/priority), Unknown (cannot
// be accounted exactly: driver/workspace/page-cache estimates).
// claim() is advisory (it returns ok without holding room; a concurrent thread can take
// the room at once) - use claim_entry() for a real allocation (it holds a Committed grant).
// A claim checks free room first; if short, Cache entries are offered to the owner's
// callback in ascending (value_per_byte, priority, id) order.  Callbacks free only their
// own cache and return bytes actually freed; they must not call this ledger.  The ledger
// erases/reduces the entry from that return value.  Committed/Reserve/Unknown/in_use/pinned
// entries are never offered.  A failed reconcile (|ledger - OS sample| > tolerance) enters
// conservative mode: no cache is evicted until a reconcile is clean again.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::ds4::mem {

enum class State { Committed, Reserve, Cache, Unknown };

struct Entry {
    std::string id;
    std::string owner;
    std::string kind;
    State state = State::Committed;
    uint64_t bytes = 0;
    double value_per_byte = 0.0;  // seconds saved per byte (estimated unless owner says measured)
    int priority = 0;             // tie-breaker; lower evicted first
    bool in_use = false;          // in-flight kernel/page must finish before eviction
    bool pinned = false;          // checkpoint/snapshot or otherwise non-evictable
};

struct Totals {
    uint64_t committed = 0, reserve = 0, cache = 0, unknown = 0;
    uint64_t used() const { return committed + reserve + cache + unknown; }
};

struct Claim {
    bool ok = false;
    uint64_t need = 0;
    uint64_t available = 0;
    uint64_t freed = 0;
    bool conservative = false;
    std::string reason;
};

struct Stats {
    uint64_t claims = 0, claim_failures = 0, yields = 0, yield_bytes = 0;
    uint64_t reconciles = 0, conservative_reads = 0;
};

class Ledger {
  public:
    explicit Ledger(uint64_t capacity_bytes = 0) : capacity_(capacity_bytes) {}
    Ledger(const Ledger&) = delete;
    Ledger& operator=(const Ledger&) = delete;

    void set_capacity(uint64_t bytes) { std::lock_guard<std::mutex> lk(mu_); capacity_ = bytes; }
    uint64_t capacity() const { std::lock_guard<std::mutex> lk(mu_); return capacity_; }
    void set_tolerance(uint64_t bytes) { std::lock_guard<std::mutex> lk(mu_); tolerance_ = bytes; }
    bool conservative() const { std::lock_guard<std::mutex> lk(mu_); return conservative_; }
    uint64_t last_diff() const { std::lock_guard<std::mutex> lk(mu_); return last_diff_; }

    // Register (or replace) one entry.  Fails if bytes are 0 or the store would overflow.
    bool add(Entry e) {
        if (e.bytes == 0 || e.id.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(e.id);
        uint64_t old = 0;
        if (it != entries_.end()) old = it->second.bytes;
        if (capacity_ != 0 && totals_.used() - old + e.bytes > capacity_) return false;
        if (it != entries_.end()) {
            totals_.sub(it->second);
            entries_.erase(it);
        }
        totals_.add(e);
        entries_.emplace(e.id, std::move(e));
        return true;
    }

    bool erase(const std::string& id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(id);
        if (it == entries_.end()) return false;
        totals_.sub(it->second);
        entries_.erase(it);
        return true;
    }

    bool set_state(const std::string& id, State s) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(id);
        if (it == entries_.end()) return false;
        if (it->second.state == s) return true;
        totals_.sub(it->second);
        it->second.state = s;
        totals_.add(it->second);
        return true;
    }

    bool set_in_use(const std::string& id, bool v) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(id);
        if (it == entries_.end()) return false;
        it->second.in_use = v;
        return true;
    }

    bool set_pinned(const std::string& id, bool v) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(id);
        if (it == entries_.end()) return false;
        it->second.pinned = v;
        return true;
    }

    // Compare the ledger's accounted bytes with an OS/device sample; a mismatch larger than
    // tolerance enters conservative mode (no eviction).  A clean read clears the mode.
    bool reconcile(uint64_t os_reported_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t used = totals_.used();
        const uint64_t diff = used > os_reported_bytes ? used - os_reported_bytes : os_reported_bytes - used;
        const uint64_t tol = tolerance_ ? tolerance_ : std::max<uint64_t>(1, capacity_ / 20);
        conservative_ = diff > tol;
        last_diff_ = diff;
        ++stats_.reconciles;
        return !conservative_;
    }

    // Claim bytes for an owner before allocating.  `evict` frees an offered cache entry and
    // returns bytes actually freed; it must not call this ledger.
    using EvictFn = uint64_t (*)(const Entry&);
    Claim claim(const std::string& owner, const std::string& kind, uint64_t bytes, EvictFn evict) {
        (void) owner;
        (void) kind;
        Claim c = make_room(bytes, evict);
        c.need = bytes;
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.claims;
        if (!c.ok) ++stats_.claim_failures;
        return c;
    }

    // Claim and reserve one entry atomically (the ledger holds it as Committed until the owner
    // erases or changes its state).  Used before an allocation: the entry is the room grant.
    // Replacing an existing id asks room only for the byte difference and never removes the
    // old entry until the replacement is validated and committed.
    Claim claim_entry(Entry e, EvictFn evict) {
        Claim out;
        out.need = e.bytes;
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.claims;
        }
        auto fail = [&](const char* why) {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.claim_failures;
            out.reason = why;
            return out;
        };
        if (e.bytes == 0 || e.id.empty()) return fail("empty entry");
        uint64_t old_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = entries_.find(e.id);
            if (it != entries_.end()) old_bytes = it->second.bytes;
        }
        const uint64_t need_extra = e.bytes > old_bytes ? e.bytes - old_bytes : 0;
        Claim room = make_room(need_extra, evict);
        out.freed = room.freed;
        if (!room.ok) {
            out.conservative = room.conservative;
            out.available = room.available;
            out.reason = room.reason;
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.claim_failures;
            return out;
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(e.id);
        const uint64_t cur_old = it == entries_.end() ? 0 : it->second.bytes;
        const uint64_t used_without = totals_.used() - cur_old;
        if (capacity_ != 0 && used_without + e.bytes > capacity_) {
            ++stats_.claim_failures;
            out.available = free_locked();
            out.reason = "room taken before the grant";
            return out;
        }
        if (it != entries_.end()) {
            totals_.sub(it->second);
            entries_.erase(it);
        }
        totals_.add(e);
        entries_.emplace(e.id, std::move(e));
        out.ok = true;
        out.available = free_locked();
        out.reason = "granted";
        return out;
    }

    // Pressure path: release cache entries until at least `target_free` bytes are free.
    // Returns bytes freed (0 when already free, in conservative mode, or nothing evictable).
    uint64_t yield_to_free(uint64_t target_free, EvictFn evict) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (capacity_ == 0 || free_locked() >= target_free) return 0;
        }
        // make_room(n) guarantees free >= n; asking for target_free keeps used <= capacity-target_free
        Claim c = make_room(target_free, evict);
        if (c.freed > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            ++stats_.yields;
            stats_.yield_bytes += c.freed;
        }
        return c.freed;
    }

    Totals totals() const { std::lock_guard<std::mutex> lk(mu_); return totals_.t; }
    Stats stats() const { std::lock_guard<std::mutex> lk(mu_); return stats_; }
    uint64_t free_bytes() const { std::lock_guard<std::mutex> lk(mu_); return free_locked(); }

    std::vector<Entry> snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Entry> v;
        v.reserve(entries_.size());
        for (const auto& kv : entries_) v.push_back(kv.second);
        std::sort(v.begin(), v.end(), [](const Entry& a, const Entry& b) { return a.id < b.id; });
        return v;
    }

  private:
    class TotalsAcc {
      public:
        Totals t;
        void add(const Entry& e) { add_bytes(e.state, e.bytes); }
        void sub(const Entry& e) { add_bytes(e.state, 0, e.bytes); }
        uint64_t used() const { return t.used(); }
        void add_bytes(State s, uint64_t plus, uint64_t minus = 0) {
            uint64_t delta = plus ? plus : minus;
            uint64_t* f = nullptr;
            switch (s) {
                case State::Committed: f = &t.committed; break;
                case State::Reserve: f = &t.reserve; break;
                case State::Cache: f = &t.cache; break;
                case State::Unknown: f = &t.unknown; break;
            }
            if (!f) return;
            if (plus) *f += delta; else *f -= delta;
        }
    };

    uint64_t free_locked() const {
        if (capacity_ == 0) return std::numeric_limits<uint64_t>::max();
        const uint64_t u = totals_.used();
        return u >= capacity_ ? 0 : capacity_ - u;
    }

    Claim make_room(uint64_t bytes, EvictFn evict) {
        Claim out;
        std::vector<std::string> offered;
        for (;;) {
            std::string victim;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (capacity_ == 0 || totals_.used() + bytes <= capacity_) {
                    out.ok = true;
                    out.available = free_locked();
                    out.reason = "free room";
                    return out;
                }
                if (conservative_) {
                    out.conservative = true;
                    out.available = free_locked();
                    out.reason = "conservative mode (ledger/OS mismatch); no eviction";
                    return out;
                }
                const Entry* best = nullptr;
                for (const auto& kv : entries_) {
                    const Entry& e = kv.second;
                    if (e.state != State::Cache || e.in_use || e.pinned) continue;
                    if (std::find(offered.begin(), offered.end(), e.id) != offered.end()) continue;
                    if (!best || e.value_per_byte < best->value_per_byte ||
                        (e.value_per_byte == best->value_per_byte &&
                         (e.priority < best->priority ||
                          (e.priority == best->priority && e.id < best->id))))
                        best = &e;
                }
                if (!best) {
                    out.available = free_locked();
                    out.reason = "no evictable cache entry";
                    return out;
                }
                victim = best->id;
                offered.push_back(victim);
            }
            Entry copy;
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = entries_.find(victim);
                if (it == entries_.end() || it->second.state != State::Cache ||
                    it->second.in_use || it->second.pinned)
                    continue;
                copy = it->second;
            }
            uint64_t got = (evict && copy.bytes) ? evict(copy) : 0;
            if (got > copy.bytes) got = copy.bytes;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (got > 0) {
                    auto it = entries_.find(victim);
                    if (it != entries_.end() && it->second.state == State::Cache &&
                        it->second.bytes == copy.bytes) {
                        totals_.sub(it->second);
                        it->second.bytes -= got;
                        totals_.add(it->second);
                        if (it->second.bytes == 0) entries_.erase(it);
                    }
                    out.freed += got;
                }
                if (totals_.used() + bytes <= capacity_) {
                    out.ok = true;
                    out.available = free_locked();
                    out.reason = "evicted cache";
                    return out;
                }
            }
        }
    }

    mutable std::mutex mu_;
    uint64_t capacity_ = 0;
    uint64_t tolerance_ = 0;
    uint64_t last_diff_ = 0;
    bool conservative_ = false;
    TotalsAcc totals_;
    Stats stats_;
    std::unordered_map<std::string, Entry> entries_;
};

}  // namespace maya::ds4::mem
