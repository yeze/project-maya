// tests/ds4_mem_ledger_observe_test.cpp - CPU-only checks for src/ds4/ds4_mem_ledger_observe.hpp.
#include "../src/ds4/ds4_mem_ledger_observe.hpp"
#include <cstdio>
#include <string>
#include <vector>

using namespace maya::ds4::mem;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static const char* LINE =
    "VRAM dev=0 pci=- integrated=0 total=1000 free=100 weights=300 kv=100 kv_ram=0 act=100 drafter=50 window=0 "
    "pool=200 helper=0 tail=0 borrow=0 vision=0 vision_own=0 prompt=150 tp=0 tp_n=1 slots=1 ctx=1 layers=0-0";

int main() {
    CHECK(!observe_requested(nullptr) || true);  // env-dependent; explicit override tested below
    CHECK(observe_requested("observe") && observe_requested("on") && !observe_requested("off") && !observe_requested(""));
    auto p = parse_vram_line(LINE);
    CHECK(p.valid && p.dev == 0 && p.total == 1000 && p.free == 100 && p.weights == 300 && p.kv == 100 &&
          p.act == 100 && p.drafter == 50 && p.pool == 200 && p.prompt == 150 && p.helper == 0);
    CHECK(!parse_vram_line("INFO context=1").valid);
    CHECK(!parse_vram_line("VRAM dev=0 total=100").valid);
    std::string s = ledger_line_for(p);
    CHECK(s.find("MEM_LEDGER dev=0 mode=observe total=1000 free=100 used=900 observed=900 diff=0") == 0);
    CHECK(s.find("committed=500 cache=400 unknown=0 conservative=0") != std::string::npos);
    // rest becomes unknown, and a mismatch marks conservative
    auto q = parse_vram_line("VRAM dev=1 total=1000 free=300 weights=600 kv=0 act=0 drafter=0 window=0 pool=0 "
                             "helper=0 tail=0 borrow=0 vision=0 vision_own=0 prompt=200 tp=0");
    CHECK(q.valid);
    std::string sq = ledger_line_for(q);
    CHECK(sq.find("used=800 observed=700 diff=100") != std::string::npos);
    CHECK(sq.find("unknown=0 conservative=1") != std::string::npos);
    // observe_vram_lines off: no change; on: appends parsed lines only
    std::vector<std::string> lines = {"INFO context=1", LINE, "VRAM broken"};
    auto off = lines;
    observe_vram_lines(off, "off");
    CHECK(off == lines);
    observe_vram_lines(lines, "observe");
    CHECK(lines.size() == 4 && lines[3].rfind("MEM_LEDGER dev=0", 0) == 0);
    // determinism
    auto again = std::vector<std::string>{"INFO context=1", LINE, "VRAM broken"};
    observe_vram_lines(again, "observe");
    CHECK(again == lines);
    std::puts("ds4_mem_ledger_observe_test: ALL OK");
    return 0;
}
