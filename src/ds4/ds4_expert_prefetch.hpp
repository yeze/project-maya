// src/ds4/ds4_expert_prefetch.hpp - CPU-only bookkeeping for predictive expert prefetch (137).
//
// The policy half of the v2 MVP: when a DSpark draft step's router picks are visible for a
// layer, the next same-layer token is predicted by locality (the current picks, deduplicated,
// capped).  This class only tracks per-(layer, expert) slot state, ranks and the mechanism
// counters - it performs no DMA and owns no VRAM: the existing expert-cache / auto-yield
// slot manager stays the single placement authority and calls on_pick / on_evict / admit.
// Prefetched entries have a lower rank than produced ones (LRU evicts prefetched first);
// a prefetch never takes a produced entry or a slot reserved by the speed guarantee.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace maya::ds4::prefetch {

struct Config {
    uint64_t slots_per_layer = 0;   // 0: unlimited (tests)
    size_t max_prefetch = 4;        // candidates a window may enqueue per layer
    bool enabled = false;           // opt-in MAYA_DS4_EXPERT_PREFETCH
};

enum class SlotState { Prefetched, Produced };

struct Entry {
    SlotState state = SlotState::Prefetched;
    uint64_t touch = 0;   // monotonic admission/use stamp (LRU)
    uint64_t rank = 0;    // prefetch order in the window (lower = earlier); produced = 0
};

struct Counters {
    uint64_t predicted = 0;       // candidates enqueued
    uint64_t skipped_hot = 0;     // already prefetched or produced
    uint64_t crowded = 0;         // no room / only produced slots
    uint64_t hits = 0;            // on_pick found a prefetched entry
    uint64_t misses = 0;          // on_pick found no prefetched entry
    uint64_t produced = 0;        // produced marks
    uint64_t evicted_prefetched = 0;
    uint64_t evicted_produced = 0;
};

class Book {
  public:
    explicit Book(Config cfg = {}) : cfg_(cfg), on_(cfg.enabled) {}

    // Thread-safety: the engine's CPU-lane service thread (serve_lane) feeds on_pick /
    // prefetch while the forward thread's cache tick reads candidates / on_evict - so the
    // entry state is guarded by a mutex, and the hot-path gate is an atomic (checked a few
    // times a layer per round; the lock itself is negligible next to a layer's compute).
    // set_config must still happen before the threads start (it swaps cfg_ wholesale).
    const Config& config() const { return cfg_; }
    bool enabled() const { return on_.load(std::memory_order_relaxed); }
    void set_config(Config cfg) {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_ = cfg;
        on_.store(cfg.enabled, std::memory_order_relaxed);
    }
    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    // Predict the next same-layer token's picks from this step's picks: locality (the same
    // experts, in order, each once, capped by max_prefetch).  Deterministic; pure.
    std::vector<uint32_t> predict(const std::vector<uint32_t>& picks, size_t max_n) const {
        std::vector<uint32_t> out;
        for (uint32_t e : picks) {
            if (out.size() >= max_n) break;
            if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
        }
        return out;
    }

    // Enqueue prefetch candidates for a layer: skip entries already held (hot); place into a
    // free slot, else replace the lowest-touch Prefetched entry (produced entries are never
    // taken).  Returns the candidates actually enqueued (new prefetch placements).
    std::vector<uint32_t> prefetch(uint64_t layer, const std::vector<uint32_t>& picks) {
        std::vector<uint32_t> placed;
        if (!on_.load(std::memory_order_relaxed)) return placed;
        std::lock_guard<std::mutex> lk(mu_);
        const std::vector<uint32_t> cand = predict(picks, cfg_.max_prefetch);
        for (uint32_t e : cand) {
            const Key k{layer, e};
            auto it = entries_.find(k);
            if (it != entries_.end()) {
                ++c_.skipped_hot;
                continue;
            }
            if (cfg_.slots_per_layer > 0 && layer_size_[layer] >= cfg_.slots_per_layer) {
                const Key* victim = nullptr;
                uint64_t best_touch = 0;
                for (const auto& kv : entries_) {
                    if (kv.first.layer != layer || kv.second.state != SlotState::Prefetched) continue;
                    if (victim == nullptr || kv.second.touch < best_touch ||
                        (kv.second.touch == best_touch && kv.first.expert < victim->expert)) {
                        victim = &kv.first;
                        best_touch = kv.second.touch;
                    }
                }
                if (victim == nullptr) {
                    ++c_.crowded;
                    continue;
                }
                entries_.erase(*victim);
                --layer_size_[layer];
                ++c_.evicted_prefetched;
            }
            Entry en;
            en.state = SlotState::Prefetched;
            en.touch = ++clock_;
            en.rank = placed.size();
            entries_.emplace(k, en);
            ++layer_size_[layer];
            ++c_.predicted;
            placed.push_back(e);
        }
        return placed;
    }

    // A produced pick arrives: mark it produced (touch now), and count a hit iff it was
    // already prefetched.  Prefetch entries are never double-counted.
    void on_pick(uint64_t layer, uint32_t expert) { on_pick(layer, expert, true); }

    // Engine form: in_vram says the expert is served from a VRAM slot (a hit is then
    // possible); a CPU-lane pick is a miss and does not mark the slot produced (it can be
    // a prefetch candidate for the next token).  A produced entry needs no prefetch.
    void on_pick(uint64_t layer, uint32_t expert, bool in_vram) {
        std::lock_guard<std::mutex> lk(mu_);
        const Key k{layer, expert};
        auto it = entries_.find(k);
        if (in_vram) {
            if (it != entries_.end() && it->second.state == SlotState::Prefetched) {
                it->second.state = SlotState::Produced;
                it->second.touch = ++clock_;
                it->second.rank = 0;
                ++c_.hits;
            } else if (it == entries_.end()) {
                ++c_.misses;
                Entry en;
                en.state = SlotState::Produced;
                en.touch = ++clock_;
                entries_.emplace(k, en);
                ++layer_size_[layer];
                ++c_.produced;
            } else {
                it->second.touch = ++clock_;
            }
        } else {
            // CPU-lane pick: a miss.  If the book still believed the expert produced (a heat-path
            // swap took its VRAM slot without telling us - the expert cache stays the placement
            // owner and its normal moves bypass on_evict), drop the stale belief here so the
            // expert is prefetch-eligible again (self-healing).  A Prefetched entry survives: it
            // marks a queued or in-flight swap, and repeated CPU-lane picks while it lands are the
            // locality case the mechanism exists for - the eventual VRAM pick must still find it.
            if (it != entries_.end() && it->second.state == SlotState::Produced) {
                entries_.erase(it);
                --layer_size_[layer];
                ++c_.evicted_produced;
            }
            ++c_.misses;
        }
    }

    // Engine helper: prefetch candidates for a layer in prefetch order (lowest rank/touch
    // first), including experts currently Prefetched (a queued swap) - the caller filters
    // by its own VRAM slot table.
    std::vector<uint32_t> candidates(uint64_t layer) const {
        std::vector<std::pair<uint64_t, uint32_t>> v;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& kv : entries_) {
                if (kv.first.layer == layer && kv.second.state == SlotState::Prefetched)
                    v.push_back({kv.second.rank, kv.first.expert});
            }
        }
        std::sort(v.begin(), v.end());
        std::vector<uint32_t> out;
        for (const auto& p : v) out.push_back(p.second);
        return out;
    }

    // A slot leaves VRAM (swap out / cache rebuild): drop its tracking; counts eviction.
    bool on_evict(uint64_t layer, uint32_t expert) {
        std::lock_guard<std::mutex> lk(mu_);
        const Key k{layer, expert};
        auto it = entries_.find(k);
        if (it == entries_.end()) return false;
        if (it->second.state == SlotState::Prefetched) ++c_.evicted_prefetched;
        else ++c_.evicted_produced;
        entries_.erase(it);
        --layer_size_[layer];
        return true;
    }

    // Evict one entry for a layer: prefetched first, else produced; lowest touch breaks ties
    // (prefetched with equal touch -> lowest expert id).  Returns the evicted expert (0 if none;
    // expert ids are 0-based, so use has_evicted via the bool return).
    bool evict_one(uint64_t layer, uint32_t* out_expert = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        const Key* victim = nullptr;
        bool victim_prefetched = false;
        for (const auto& kv : entries_) {
            if (kv.first.layer != layer) continue;
            const bool pref = kv.second.state == SlotState::Prefetched;
            if (victim == nullptr ||
                (pref && !victim_prefetched) ||
                (pref == victim_prefetched &&
                 (kv.second.touch < entries_.at(*victim).touch ||
                  (kv.second.touch == entries_.at(*victim).touch &&
                   (pref ? kv.first.expert < victim->expert : kv.first.expert < victim->expert))))) {
                victim = &kv.first;
                victim_prefetched = pref;
            }
        }
        if (victim == nullptr) return false;
        if (victim_prefetched) ++c_.evicted_prefetched;
        else ++c_.evicted_produced;
        if (out_expert) *out_expert = victim->expert;
        entries_.erase(*victim);
        --layer_size_[layer];
        return true;
    }

    bool holds(uint64_t layer, uint32_t expert) const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.count(Key{layer, expert}) != 0;
    }
    SlotState state(uint64_t layer, uint32_t expert) const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.at(Key{layer, expert}).state;
    }
    Counters counters() const {
        std::lock_guard<std::mutex> lk(mu_);
        return c_;
    }

  private:
    struct Key {
        uint64_t layer;
        uint32_t expert;
        bool operator==(const Key& o) const { return layer == o.layer && expert == o.expert; }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            return static_cast<size_t>(k.layer * 1000003u) ^ static_cast<size_t>(k.expert * 2654435761u);
        }
    };
    Config cfg_;
    std::atomic<bool> on_;
    uint64_t clock_ = 0;
    Counters c_;
    std::unordered_map<Key, Entry, KeyHash> entries_;
    std::unordered_map<uint64_t, uint64_t> layer_size_;
    mutable std::mutex mu_;
};

}  // namespace maya::ds4::prefetch
