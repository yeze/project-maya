// cal-store (138): the kept calibration rows - a site's key carries its scope (engine version + the pack where
// the choice depends on it + what the choice depends on), get/put_locked round-trip through the lane-times
// format, the load a row was kept under is recorded and a loaded machine keeps nothing, and the file can be
// turned off.  Included twice on purpose: a second include of the header must compile (the guard covers it all).
#include "../src/ds4/ds4_cal_store.hpp"
#include "../src/ds4/ds4_cal_store.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

// CHECK() compiles to nothing under -DNDEBUG (a Release build), and a test whose calls live inside
// CHECK() then tests nothing - CHECK stays on in every build type.
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #x); \
                                  std::exit(1); } } while (0)

using maya::ds4::cal::get;
using maya::ds4::cal::put_locked;
using maya::ds4::cal::scope;
using maya::ds4::cal::store_file;

static std::string w(const char* name, const char* body) {
    std::string p = std::string(name) + ".txt";
    std::ofstream(p) << body;
    return p;
}

int main() {
    // scope: version prefix + the pack where the choice depends on it + the hardware (never a path or a serial);
    // without MAYA_VERSION the version component is dropped, not shared as one placeholder.
    const std::string s = scope("cpu=avx512+vnni512");
    CHECK(s.find("cpu=avx512+vnni512") != std::string::npos);
    CHECK(s.find('/') == std::string::npos);
#ifdef MAYA_VERSION
    CHECK(s.find("v=") == 0);
    CHECK(s.find("pack=") == std::string::npos);          // (mx-tier's choice is pack-independent: no component)
#else
    CHECK(s.find("v=") == std::string::npos);
#endif
    const std::string sp = scope("gpu=bus=1,name=A", "md5-abcd");   // (a pack-dependent site carries it)
    CHECK(sp.find("pack=md5-abcd") != std::string::npos);
    CHECK(sp.find("gpu=bus=1,name=A") != std::string::npos);

    // round-trip: a row written is read back, a second site does not see it, an overwrite replaces it - all
    // through the one write path (put_locked; there is no unlocked put).
    const std::string f = w("cal-test", "old-site | v=x | cpu=y\tkept\n");
    CHECK(put_locked(f, "mx-tier", "v=1 | cpu=avx512", "avx512vnni"));
    CHECK(get(f, "mx-tier", "v=1 | cpu=avx512") == "avx512vnni");
    CHECK(get(f, "other-site", "v=1 | cpu=avx512").empty());
    CHECK(get(f, "old-site", "v=x | cpu=y") == "kept");   // the file's earlier row is untouched
    CHECK(put_locked(f, "mx-tier", "v=1 | cpu=avx512", "avx2"));
    CHECK(get(f, "mx-tier", "v=1 | cpu=avx512") == "avx2");
    CHECK(get(f, "mx-tier", "v=2 | cpu=avx512").empty());  // a rebuild's version misses the old row
    { FILE* g = std::fopen((f + ".lock").c_str(), "r"); CHECK(g != nullptr); std::fclose(g); }  // the lock file

    // no lock, no write: a file whose lock cannot be taken is skipped, not raced
    CHECK(!put_locked("/proc/no-such-dir/cal.txt", "mx-tier", "v=1", "avx2"));

    // nothing to keep: empty values or no file are quiet no-ops
    CHECK(!put_locked(f, "mx-tier", "v=1", ""));
    CHECK(!put_locked("", "mx-tier", "v=1", "avx2"));
    CHECK(get("", "mx-tier", "v=1").empty());

    // the binary fingerprint: stable within the process, 32 hex ("" only where the exe cannot be read)
    const std::string fp = maya::ds4::cal::binary_fingerprint();
#if !defined(_WIN32)
    CHECK(fp.size() == 32);
    CHECK(fp == maya::ds4::cal::binary_fingerprint());
    CHECK(fp.find_first_not_of("0123456789abcdef") == std::string::npos);
#endif

    // the load a row is kept under: parsed from the first field, an unreadable one is -1 and not held against
    // the measurement, and only a quiet machine keeps its answer
    CHECK(maya::ds4::cal::parse_load1("12.34 10.00 8.00 3/4 5") == 12.34);
    CHECK(maya::ds4::cal::parse_load1("") == -1.0);
    CHECK(maya::ds4::cal::parse_load1("abc") == -1.0);
    CHECK(maya::ds4::cal::load1() >= -1.0);   // (whatever this machine says, it parses)

    // force: off unless DS4_CAL_FORCE=1
    CHECK(!maya::ds4::cal::forced());
#ifdef _WIN32
    _putenv("DS4_CAL_FORCE=1");
#else
    setenv("DS4_CAL_FORCE", "1", 1);
#endif
    CHECK(maya::ds4::cal::forced());
#ifdef _WIN32
    _putenv("DS4_CAL_FORCE=");
#else
    unsetenv("DS4_CAL_FORCE");
#endif

    // the store's file: DS4_CAL overrides everything, "none" turns it off, a bare site name joins the default
    // directory, a site's own path is kept as-is, and with neither there is nothing to keep
    maya::ds4::cal::set_default_dir("/tmp/cal-store-dir");
    CHECK(store_file("mx-tier.txt") == "/tmp/cal-store-dir/mx-tier.txt");
    CHECK(store_file("/a/site/own.txt") == "/a/site/own.txt");
#ifdef _WIN32
    _putenv("DS4_CAL=/by/hand.txt");
#else
    setenv("DS4_CAL", "/by/hand.txt", 1);
#endif
    CHECK(store_file("mx-tier.txt") == "/by/hand.txt");
    CHECK(store_file("/a/site/own.txt") == "/by/hand.txt");
#ifdef _WIN32
    _putenv("DS4_CAL=none");
#else
    setenv("DS4_CAL", "none", 1);
#endif
    CHECK(store_file("mx-tier.txt").empty());
    CHECK(store_file(nullptr).empty());
#ifdef _WIN32
    _putenv("DS4_CAL=");
#else
    unsetenv("DS4_CAL");
#endif
    maya::ds4::cal::set_default_dir("");
    CHECK(store_file("mx-tier.txt").empty());   // (the standalone case: measure, don't keep)

    std::remove("cal-test.txt"); std::remove("cal-test.txt.lock");
    std::printf("cal-store checks passed\n");
    return 0;
}
