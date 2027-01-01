// src/ds4/ds4_pressure_monitor.hpp - CPU-only pressure sampler for the memory ledger.
// Primary signal: the pod's cgroup memory usage/limit (v2 memory.current/memory.max or
// v1 memory/memory.usage_in_bytes/memory.limit_in_bytes).  /proc/pressure/memory is the
// host-wide PSI on LPAI pods (not cgroup PD): it is reported as a reference/noise field
// and never drives an eviction by itself.  All parsing takes explicit paths so tests use
// fixtures; nothing here allocates, evicts or changes engine behaviour.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace maya::ds4::mem {

enum class CgroupSource { None, V2, V1 };

struct CgroupSample {
    bool valid = false;
    CgroupSource source = CgroupSource::None;
    uint64_t usage_bytes = 0;
    uint64_t limit_bytes = 0;  // 0 = no limit ("max") or unknown
};

struct PsiSample {
    bool valid = false;
    double some_avg10 = 0.0, some_avg60 = 0.0, some_avg300 = 0.0;
    double full_avg10 = 0.0, full_avg60 = 0.0, full_avg300 = 0.0;
};

struct PressureThresholds {
    double util_high = 0.90;        // cgroup usage/limit above this is "high"
    double growth_per_30s = 0.03;   // util growth over 30 s above this is "fast"
    double host_psi_reference = 10.0;  // report-only threshold for host-wide PSI some avg10
};

struct PressureEvent {
    bool valid = false;
    uint64_t usage_bytes = 0;
    uint64_t limit_bytes = 0;
    double util = 0.0;
    bool util_high = false;
    bool growth_fast = false;
    double growth_per_30s = 0.0;
    bool host_psi_reference = false;  // host-wide PSI above reference: observation only
    double host_psi_some_avg10 = 0.0;
};

inline bool read_uint_file(const std::string& path, uint64_t& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string s;
    if (!(f >> s)) return false;
    if (s.empty() || s[0] == '-' || s[0] == '+') return false;  // (cgroup counts are unsigned digits)
    for (char ch : s) if (ch < '0' || ch > '9') return false;
    try {
        size_t used = 0;
        unsigned long long v = std::stoull(s, &used, 10);
        if (used != s.size()) return false;
        out = static_cast<uint64_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

// Try <root>/memory.current (v2) then <root>/memory/memory.usage_in_bytes (v1);
// when rel is non-empty also try the per-cgroup subdirectory first.
inline CgroupSample read_cgroup_sample(const std::string& root, const std::string& rel = "") {
    CgroupSample s;
    std::vector<std::string> bases;
    if (!rel.empty()) bases.push_back(root + "/" + rel);
    bases.push_back(root);
    auto trimmed = [](std::string x) {
        while (!x.empty() && (x.back() == '\n' || x.back() == '\r' || x.back() == ' ' || x.back() == '\t'))
            x.pop_back();
        return x;
    };
    for (const auto& b : bases) {
        uint64_t usage = 0, limit = 0;
        if (!read_uint_file(b + "/memory.current", usage)) continue;
        std::ifstream lf(b + "/memory.max");
        std::string raw;
        if (lf && std::getline(lf, raw)) {
            raw = trimmed(raw);
            if (raw == "max") {
                limit = 0;  // unlimited
            } else if (!read_uint_file(b + "/memory.max", limit)) {
                continue;
            }
            s.valid = true;
            s.source = CgroupSource::V2;
            s.usage_bytes = usage;
            s.limit_bytes = limit;
            return s;
        }
    }
    for (const auto& b : bases) {
        uint64_t usage = 0, limit = 0;
        if (!read_uint_file(b + "/memory/memory.usage_in_bytes", usage)) continue;
        if (!read_uint_file(b + "/memory/memory.limit_in_bytes", limit)) continue;
        // cgroup v1 reports a very large number for "no limit"; keep it as a limit only
        // when it is a real ceiling (below 2^60), otherwise treat as unlimited.
        if (limit >= (1ULL << 60)) limit = 0;
        s.valid = true;
        s.source = CgroupSource::V1;
        s.usage_bytes = usage;
        s.limit_bytes = limit;
        return s;
    }
    return s;
}

inline PsiSample parse_psi_text(const std::string& text) {
    PsiSample s;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string kind;
        if (!(ls >> kind) || (kind != "some" && kind != "full")) continue;
        double avg10 = 0, avg60 = 0, avg300 = 0;
        bool got10 = false, got60 = false, got300 = false;
        std::string tok;
        while (ls >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            double x = 0;
            try {
                size_t used = 0;
                x = std::stod(v, &used);
                if (used != v.size() || !std::isfinite(x) || x < 0) continue;
            } catch (...) { continue; }
            if (k == "avg10") { avg10 = x; got10 = true; }
            else if (k == "avg60") { avg60 = x; got60 = true; }
            else if (k == "avg300") { avg300 = x; got300 = true; }
        }
        if (!(got10 && got60 && got300)) continue;
        if (kind == "some") {
            s.some_avg10 = avg10; s.some_avg60 = avg60; s.some_avg300 = avg300;
            s.valid = true;
        } else {
            s.full_avg10 = avg10; s.full_avg60 = avg60; s.full_avg300 = avg300;
        }
    }
    return s;
}

inline PsiSample read_psi_sample(const std::string& path = "/proc/pressure/memory") {
    std::ifstream f(path);
    if (!f) return PsiSample{};
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_psi_text(ss.str());
}

// One observation of the pressure ladder.  Stateful only in its previous (time, util)
// sample; an invalid cgroup sample never raises util_high/growth_fast and resets the
// growth baseline so a later real sample cannot compare across a gap.
class PressureMonitor {
  public:
    explicit PressureMonitor(PressureThresholds th = {}) : th_(th) {}

    PressureEvent observe(double now_s, const CgroupSample& cg, const PsiSample& psi) {
        PressureEvent e;
        e.host_psi_reference = psi.valid && psi.some_avg10 > th_.host_psi_reference;
        e.host_psi_some_avg10 = psi.valid ? psi.some_avg10 : 0.0;
        if (!cg.valid) {
            have_prev_ = false;
            return e;
        }
        e.valid = true;
        e.usage_bytes = cg.usage_bytes;
        e.limit_bytes = cg.limit_bytes;
        e.util = cg.limit_bytes > 0 ? static_cast<double>(cg.usage_bytes) / static_cast<double>(cg.limit_bytes) : 0.0;
        e.util_high = cg.limit_bytes > 0 && e.util > th_.util_high;
        if (have_prev_ && now_s > prev_t_) {
            const double per_s = (e.util - prev_util_) / (now_s - prev_t_);
            e.growth_per_30s = per_s * 30.0;
            e.growth_fast = per_s > 0.0 && e.growth_per_30s > th_.growth_per_30s;
        }
        prev_t_ = now_s;
        prev_util_ = e.util;
        have_prev_ = true;
        return e;
    }

    void reset() { have_prev_ = false; }
    const PressureThresholds& thresholds() const { return th_; }

  private:
    PressureThresholds th_;
    bool have_prev_ = false;
    double prev_t_ = 0.0;
    double prev_util_ = 0.0;
};

inline std::string format_pressure_event(const PressureEvent& e) {
    std::ostringstream o;
    o << "mem pressure:";
    if (!e.valid) {
        o << " cgroup=n/a";
    } else {
        o.precision(3);
        o << std::fixed << " cgroup=" << e.usage_bytes << "/" << e.limit_bytes
          << " util=" << e.util;
        if (e.util_high) o << " HIGH";
        if (e.growth_fast) {
            o << " growth30=" << e.growth_per_30s;
        }
    }
    o << " host_psi(noise) some_avg10=" << e.host_psi_some_avg10;
    if (e.host_psi_reference) o << " REF";
    return o.str();
}

}  // namespace maya::ds4::mem
