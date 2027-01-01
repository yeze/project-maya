// tests/ds4_pressure_monitor_test.cpp - CPU-only checks for src/ds4/ds4_pressure_monitor.hpp.
#include "../src/ds4/ds4_pressure_monitor.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace maya::ds4::mem;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static void put(const std::filesystem::path& p, const std::string& s) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream f(p); f << s;
}

int main() {
    namespace fs = std::filesystem;
    fs::path root = fs::temp_directory_path() / "ds4_pressure_monitor_test_fixture";
    fs::remove_all(root);
    {   // v2 cgroup with a real limit
        put(root / "v2" / "memory.current", "901\n");
        put(root / "v2" / "memory.max", "1000\n");
        auto s = read_cgroup_sample((root / "v2").string());
        CHECK(s.valid && s.source == CgroupSource::V2 && s.usage_bytes == 901 && s.limit_bytes == 1000);
        PressureMonitor m;
        auto e = m.observe(0, s, {});
        CHECK(e.valid && e.util > 0.9 && e.util_high && !e.growth_fast);
    }
    {   // v2 "max" = unlimited: valid usage, no util/high
        put(root / "v2max" / "memory.current", "500\n");
        put(root / "v2max" / "memory.max", "max\n");
        auto s = read_cgroup_sample((root / "v2max").string());
        CHECK(s.valid && s.source == CgroupSource::V2 && s.usage_bytes == 500 && s.limit_bytes == 0);
        PressureMonitor m;
        auto e = m.observe(0, s, {});
        CHECK(e.valid && e.util == 0.0 && !e.util_high);
    }
    {   // v1 cgroup under memory/ (the LPAI pod shape)
        put(root / "v1" / "memory" / "memory.usage_in_bytes", "450\n");
        put(root / "v1" / "memory" / "memory.limit_in_bytes", "1000\n");
        auto s = read_cgroup_sample((root / "v1").string());
        CHECK(s.valid && s.source == CgroupSource::V1 && s.usage_bytes == 450 && s.limit_bytes == 1000);
        put(root / "v1max" / "memory" / "memory.usage_in_bytes", "450\n");
        put(root / "v1max" / "memory" / "memory.limit_in_bytes", "9223372036854771712\n");
        auto u = read_cgroup_sample((root / "v1max").string());
        CHECK(u.valid && u.source == CgroupSource::V1 && u.limit_bytes == 0);
    }
    {   // missing/invalid files: invalid sample, no high/growth
        auto s = read_cgroup_sample((root / "nope").string());
        CHECK(!s.valid);
        PressureMonitor m;
        auto e = m.observe(0, s, {});
        CHECK(!e.valid && !e.util_high && !e.growth_fast);
    }
    {   // negative/garbage cgroup counters are rejected, not turned into huge unsigned values
        put(root / "neg" / "memory.current", "-1\n");
        put(root / "neg" / "memory.max", "1000\n");
        CHECK(!read_cgroup_sample((root / "neg").string()).valid);
        put(root / "plus" / "memory.current", "+5\n");
        put(root / "plus" / "memory.max", "1000\n");
        CHECK(!read_cgroup_sample((root / "plus").string()).valid);
    }
    {   // PSI text: some/full parsers, malformed tokens ignored
        auto p = parse_psi_text(
            "some avg10=12.50 avg60=3.25 avg300=0.12 total=1234\n"
            "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n");
        CHECK(p.valid && p.some_avg10 == 12.5 && p.some_avg60 == 3.25 && p.some_avg300 == 0.12);
        CHECK(p.full_avg10 == 0.0 && p.full_avg300 == 0.0);
        auto q = parse_psi_text("some avg10=bad avg60=1 avg300=2\n");
        CHECK(!q.valid);
        CHECK(!parse_psi_text("garbage\n").valid);
        auto f = read_psi_sample((root / "nope").string());
        CHECK(!f.valid);
    }
    {   // growth over 30 s and monitor reset across invalid samples
        PressureMonitor m({0.90, 0.03, 10.0});
        CgroupSample a{true, CgroupSource::V2, 500, 1000};
        PsiSample psi; psi.valid = true; psi.some_avg10 = 5.0;
        auto e0 = m.observe(0, a, psi);
        CHECK(e0.valid && !e0.util_high && !e0.growth_fast && !e0.host_psi_reference);
        CgroupSample b{true, CgroupSource::V2, 800, 1000};
        auto e1 = m.observe(30, b, psi);  // util 0.5 -> 0.8 in 30s: +0.30 > 0.03
        CHECK(e1.growth_fast && e1.growth_per_30s > 0.29 && !e1.util_high);
        CgroupSample c{true, CgroupSource::V2, 990, 1000};
        auto e2 = m.observe(330, c, psi);  // 0.8 -> 0.99 over 300s: +0.019 per 30s, not fast
        CHECK(e2.util_high && !e2.growth_fast && e2.growth_per_30s < 0.03);
        psi.some_avg10 = 15.0;
        auto e3 = m.observe(340, c, psi);
        CHECK(e3.host_psi_reference && e3.host_psi_some_avg10 == 15.0);
        CgroupSample bad;
        auto e4 = m.observe(350, bad, psi);
        CHECK(!e4.valid && e4.host_psi_reference);
        auto e5 = m.observe(360, b, psi);  // baseline reset: no growth across the gap
        CHECK(e5.valid && !e5.growth_fast);
    }
    {   // deterministic log line
        PressureMonitor m;
        CgroupSample a{true, CgroupSource::V2, 901, 1000};
        PsiSample psi; psi.valid = true; psi.some_avg10 = 12.5;
        auto e = m.observe(0, a, psi);
        const std::string s1 = format_pressure_event(e), s2 = format_pressure_event(e);
        CHECK(s1 == s2 && s1.find("HIGH") != std::string::npos &&
              s1.find("host_psi(noise)") != std::string::npos && s1.find("REF") != std::string::npos);
    }
    fs::remove_all(root);
    std::puts("ds4_pressure_monitor_test: ALL OK");
    return 0;
}
