// src/ds4/ds4_kv_fork_vmm.hpp - adapter from the logical KV fork store to a VMM-like
// chunk backend (e.g. ds4_kv_pool_vmm's VmmApi).  Header-only and CUDA-free: the
// backend is a template parameter so CPU tests use a fake API; the real alias
// (VmmBackingT<CUmemGenericAllocationHandle, maya::ds4::kvpool::VmmApi>) is wired by
// the pool integration when #2209 lives on the same branch.
// Backing handles are small local ids (not native addresses); native handles stay
// inside the adapter and are never exposed to the share graph.  map_into_view maps
// one chunk's native handle into a slot VA range (shared chunks map the same native
// handle into several VAs); unmap_view only unmaps that VA and never releases.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "ds4_kv_fork.hpp"

namespace maya::ds4::kvfork {

template <class NativeHandle, class Api, class Stream = void*>
class VmmBackingT : public Backing {
  public:
    VmmBackingT(int dev, std::string* last_why = nullptr) : dev_(dev), why_(last_why) {}

    bool allocate(uint64_t bytes, ShareClass, uint64_t& handle) override {
        NativeHandle nh{};
        std::string why;
        if (!Api::create(dev_, static_cast<size_t>(bytes), nh, why)) {
            if (why_) *why_ = why;
            ++stats_.create_failed;
            return false;
        }
        handle = next_handle_++;
        ChunkRec rec;
        rec.native = nh;
        rec.bytes = bytes;
        chunks_.emplace(handle, rec);
        ++stats_.created;
        return true;
    }

    // The share graph releases a chunk only when its last reference drops; the pool
    // owner must have unmapped every slot view first (a VMM release with live mappings
    // is refused: counted in release_blocked and the handle stays live).
    void release(uint64_t handle) override {
        auto it = chunks_.find(handle);
        if (it == chunks_.end()) return;
        if (it->second.maps != 0) {
            ++stats_.release_blocked;
            return;
        }
        NativeHandle nh = it->second.native;
        Api::release(dev_, nh);
        chunks_.erase(it);
        ++stats_.released;
    }
    bool all_views_unmapped(uint64_t handle) const {
        auto it = chunks_.find(handle);
        return it == chunks_.end() || it->second.maps == 0;
    }

    // Map the chunk's native handle at `va` (bytes = the granule bytes) and grant
    // access to `devs`.  Shared chunks may be mapped at more than one VA.
    bool map_into_view(uint64_t handle, uint64_t va, const std::vector<int>& devs, Stream stream) {
        auto it = chunks_.find(handle);
        if (it == chunks_.end()) {
            ++stats_.map_failed;
            return false;
        }
        std::string why;
        if (!Api::map(dev_, static_cast<size_t>(va), static_cast<size_t>(it->second.bytes), it->second.native,
                      devs, stream, why)) {
            if (why_) *why_ = why;
            ++stats_.map_failed;
            return false;
        }
        ++it->second.maps;
        ++stats_.mapped;
        return true;
    }

    // Unmap a single view; the chunk's backing stays until the share graph releases it.
    bool unmap_view(uint64_t handle, uint64_t va) {
        auto it = chunks_.find(handle);
        if (it == chunks_.end() || it->second.maps == 0) {
            ++stats_.unmap_failed;
            return false;
        }
        Api::unmap(dev_, static_cast<size_t>(va), static_cast<size_t>(it->second.bytes), it->second.native);
        --it->second.maps;
        ++stats_.unmapped;
        return true;
    }

    bool live(uint64_t handle) const { return chunks_.count(handle) != 0; }
    uint64_t live_chunks() const { return chunks_.size(); }
    uint64_t live_bytes() const {
        uint64_t s = 0;
        for (const auto& kv : chunks_) s += kv.second.bytes;
        return s;
    }
    size_t view_maps(uint64_t handle) const {
        auto it = chunks_.find(handle);
        return it == chunks_.end() ? 0 : static_cast<size_t>(it->second.maps);
    }
    struct Stats {
        uint64_t created = 0, released = 0, create_failed = 0, release_blocked = 0;
        uint64_t mapped = 0, unmapped = 0, map_failed = 0, unmap_failed = 0;
    };
    Stats stats() const { return stats_; }

  private:
    struct ChunkRec {
        NativeHandle native{};
        uint64_t bytes = 0;
        uint32_t maps = 0;  // live VA views of this shared chunk
    };
    int dev_;
    std::string* why_;
    uint64_t next_handle_ = 1;
    std::unordered_map<uint64_t, ChunkRec> chunks_;
    Stats stats_;
};

}  // namespace maya::ds4::kvfork
