// src/ds4/ds4_mem_ledger_observe.hpp - observe-only hook for the memory ledger (141 slice 4).
//
// Called from Model::info_lines() with the VRAM lines the engine already emits; when
// MAYA_DS4_MEM_LEDGER=observe it parses each "VRAM dev=... total=... free=... weights=...
// kv=... act=... drafter=... pool=... helper=... vision_own=... prompt=... tp=..." line,
// enters every part into mem::Ledger (Committed = weights/kv/act/helper/vision_own/tp,
// Cache = prompt/drafter/pool, Unknown = rest) and appends one deterministic
// MEM_LEDGER line per GPU.  No eviction, no allocation, no engine behaviour change;
// "off" (default) appends nothing.  The "on" mode (eviction ladder) is a later slice.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "ds4_mem_ledger.hpp"

namespace maya::ds4::mem {

inline bool observe_requested(const char* v = nullptr) {
    const char* e = v != nullptr ? v : std::getenv("MAYA_DS4_MEM_LEDGER");
    return e != nullptr && (std::strcmp(e, "observe") == 0 || std::strcmp(e, "on") == 0);
}

struct VramParts {
    bool valid = false;
    int dev = -1;
    uint64_t total = 0, free = 0;
    uint64_t weights = 0, kv = 0, act = 0, drafter = 0, pool = 0, helper = 0, vision_own = 0, prompt = 0, tp = 0;
};

inline VramParts parse_vram_line(const std::string& line) {
    VramParts p;
    if (line.rfind("VRAM ", 0) != 0) return p;
    std::istringstream in(line);
    std::string tok;
    bool dev = false, total = false, free = false;
    while (in >> tok) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        try {
            if (k == "dev") { p.dev = std::stoi(v); dev = true; }
            else if (k == "total") { p.total = std::stoull(v); total = true; }
            else if (k == "free") { p.free = std::stoull(v); free = true; }
            else if (k == "weights") p.weights = std::stoull(v);
            else if (k == "kv") p.kv = std::stoull(v);
            else if (k == "act") p.act = std::stoull(v);
            else if (k == "drafter") p.drafter = std::stoull(v);
            else if (k == "pool") p.pool = std::stoull(v);
            else if (k == "helper") p.helper = std::stoull(v);
            else if (k == "vision_own") p.vision_own = std::stoull(v);
            else if (k == "prompt") p.prompt = std::stoull(v);
            else if (k == "tp") p.tp = std::stoull(v);
        } catch (...) {
            return VramParts{};
        }
    }
    p.valid = dev && total && free;
    return p;
}

// Build the ledger for one VRAM line (exposed for tests).
inline std::string ledger_line_for(const VramParts& p, uint64_t tolerance = 0) {
    if (!p.valid) return std::string();
    Ledger led(p.total);
    if (tolerance > 0) led.set_tolerance(tolerance);
    auto add = [&](const std::string& part, State st, uint64_t b) {
        if (b == 0) return;
        Entry e;
        e.id = "gpu" + std::to_string(p.dev) + ":" + part;
        e.owner = "existing-owner";
        e.kind = part;
        e.state = st;
        e.bytes = b;
        led.add(std::move(e));
    };
    add("weights", State::Committed, p.weights);
    add("kv", State::Committed, p.kv);
    add("act", State::Committed, p.act);
    add("helper", State::Committed, p.helper);
    add("vision_own", State::Committed, p.vision_own);
    add("tp", State::Committed, p.tp);
    add("prompt", State::Cache, p.prompt);
    add("drafter", State::Cache, p.drafter);
    add("pool", State::Cache, p.pool);
    const uint64_t accounted = led.totals().used();
    const uint64_t observed = p.total > p.free ? p.total - p.free : 0;
    const uint64_t rest = observed > accounted ? observed - accounted : 0;
    add("rest", State::Unknown, rest);
    const Totals t = led.totals();
    const bool ok = led.reconcile(observed);
    std::ostringstream o;
    o << "MEM_LEDGER dev=" << p.dev << " mode=observe total=" << p.total << " free=" << p.free
      << " used=" << t.used() << " observed=" << observed << " diff=" << led.last_diff()
      << " committed=" << t.committed << " cache=" << t.cache << " unknown=" << t.unknown
      << " conservative=" << (ok ? 0 : 1) << " entries=" << led.snapshot().size();
    return o.str();
}

// Append one MEM_LEDGER line per VRAM line when the observe switch is set (in place;
// lines that cannot be parsed are left untouched, no throw).
inline void observe_vram_lines(std::vector<std::string>& lines, const char* mode = nullptr) {
    if (!observe_requested(mode)) return;
    std::vector<std::string> extra;
    for (const std::string& line : lines) {
        if (line.rfind("VRAM ", 0) != 0) continue;
        const VramParts p = parse_vram_line(line);
        if (!p.valid) continue;
        extra.push_back(ledger_line_for(p));
    }
    lines.insert(lines.end(), extra.begin(), extra.end());
}

}  // namespace maya::ds4::mem
