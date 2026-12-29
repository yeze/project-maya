// cal-store (138): the kept calibration rows - a site's key carries its scope (engine version + what the choice
// depends on), get/put round-trip through the lane-times format, and the file can be turned off.
#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>
#include "../src/ds4/ds4_cal_store.hpp"

using maya::ds4::cal::get;
using maya::ds4::cal::put;
using maya::ds4::cal::scope;
using maya::ds4::cal::store_file;

static std::string w(const char* name, const char* body) {
    std::string p = std::string(name) + ".txt";
    std::ofstream(p) << body;
    return p;
}

// v2 首切片三要素：二进制指纹（稳定且对自身可算）、锁写（.lock 伴生文件出现）、版本分量失效
static void v2_checks() {
    const std::string fp = maya::ds4::cal::binary_fingerprint();
#if !defined(_WIN32)
    assert(fp.size() == 32);
    assert(fp == maya::ds4::cal::binary_fingerprint());   // (stable within the process)
    assert(fp.find_first_not_of("0123456789abcdef") == std::string::npos);
#endif
    const std::string f2 = w("cal-lock", "");
    maya::ds4::cal::put_locked(f2, "mx-tier", "v=1 | bin=" + fp, "avx512_vnni");
    assert(get(f2, "mx-tier", "v=1 | bin=" + fp) == "avx512_vnni");
    assert(get(f2, "mx-tier", "v=1 | bin=other") == "");   // (a different binary misses the row)
    { FILE* g = std::fopen((f2 + ".lock").c_str(), "r"); assert(g != nullptr); std::fclose(g); }
    std::remove("cal-lock.txt"); std::remove("cal-lock.txt.lock");
    std::printf("v2 first-slice checks passed\n");
}

int main() {
    // scope: version prefix + the hardware it depends on (never a path or a serial)
    const std::string s = scope("cpu=avx512+vnni512");
    assert(s.find("v=") == 0);
    assert(s.find("cpu=avx512+vnni512") != std::string::npos);
    assert(s.find('/') == std::string::npos);

    // round-trip: a row written is read back, a second site does not see it, an overwrite replaces it
    const std::string f = w("cal-test", "old-site | v=x | cpu=y\tkept\n");
    put(f, "mx-tier", "v=1 | cpu=avx512", "avx512_vnni");
    assert(get(f, "mx-tier", "v=1 | cpu=avx512") == "avx512_vnni");
    assert(get(f, "other-site", "v=1 | cpu=avx512").empty());
    assert(get(f, "old-site", "v=x | cpu=y") == "kept");   // the file's earlier row is untouched
    put(f, "mx-tier", "v=1 | cpu=avx512", "avx2");
    assert(get(f, "mx-tier", "v=1 | cpu=avx512") == "avx2");
    assert(get(f, "mx-tier", "v=2 | cpu=avx512").empty());  // a rebuild's version misses the old row

    // off: no file, no rows
    std::remove("cal-test.txt");
    assert(store_file(nullptr).empty());
    put("", "mx-tier", "v=1", "x");   // (a no-op, not a crash)
    assert(get("", "mx-tier", "v=1").empty());
    v2_checks();
    std::printf("cal-store checks passed\n");
    return 0;
}

int main2() { v2_checks(); return 0; }
