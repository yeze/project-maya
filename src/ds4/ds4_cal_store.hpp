// The engine's calibration results, kept from one start to the next (138): a start measures some choices on the
// hardware it finds - the CPU lane's MXFP4 tier, the lane's stream factors, a draft's cost - and the A/B protocol
// pins them off because two arms may measure differently.  Kept in a file, keyed by what the choice depends on
// (the engine version, the pack, the CPU or GPU it was measured on), a start reads its predecessor's answer instead
// of measuring again: same machine, same version, same choice - and an A/B arm shares the file instead of pinning.
//
// The format is the lane-times file's (ds4_pcie.hpp's cal_get/cal_put: "key<TAB>values" lines), so one file can
// hold every site's rows; each site's key carries its own scope, and DS4_CAL=none turns all of it off.
//
// Writing goes through put_locked() alone (an advisory lock around the read-modify-write, then cal_put's unique
// temp name + rename): a caller that cannot take the lock skips the write rather than racing.
#ifndef MAYA_DS4_CAL_STORE_H
#define MAYA_DS4_CAL_STORE_H
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif
#include <string>
#include "ds4_pcie.hpp"

namespace maya::ds4::cal {

/// The store's default directory (the engine sets it at boot: the pack's cal-cache/, or a writable neighbor when
/// the pack is read-only).  A site without a directory of its own keeps its rows in a file under this one; with
/// neither set the site measures as before (the standalone tools' case).
inline std::string& default_dir_() { static std::string d; return d; }
inline void set_default_dir(const std::string& d) { default_dir_() = d; }

/// The store's file for a site: DS4_CAL (a path, or "none": not kept) overrides everything; else `site` - a bare
/// name joined to the default directory, or a site's own full path (the lane's lane-times.txt stays that site's
/// file - a choice may keep its own).  "" where nothing is set: measure, don't keep.
inline std::string store_file(const char* site) {
    const char* e = std::getenv("DS4_CAL");
    if (e != nullptr) return std::string(e) == "none" ? std::string() : e;
    if (site == nullptr) return std::string();
    if (std::strchr(site, '/') != nullptr) return site;   // (a site's own file, as the lane's is today)
    const std::string& d = default_dir_();
    return d.empty() ? std::string() : d + "/" + site;
}

/// The scope a calibration was measured in, as the key's tail: the engine version (a rebuild may change what is
/// measured), the pack where the choice depends on it (a site that does not - the MXFP4 tier is pack-independent -
/// omits it), and what the choice depends on - the CPU (its capability bits, as the MXFP4 tier does) or a GPU
/// (its bus id and name).  Never a full path or a PCI id alone: same CPU capabilities, same answer.  Without
/// MAYA_VERSION (a standalone build) the version component is dropped rather than shared as one placeholder.
inline std::string scope(const std::string& hw, const std::string& pack = std::string()) {
    std::string s;
#ifdef MAYA_VERSION
    s = "v=" MAYA_VERSION;
#endif
    if (!pack.empty()) { if (!s.empty()) s += " | "; s += "pack=" + pack; }
    if (!s.empty()) s += " | ";
    return s + hw;
}

inline std::string get(const std::string& file, const std::string& site, const std::string& hw_scope) {
    if (file.empty()) return std::string();
    return pcie::cal_get(file, site + " | " + hw_scope);
}

/// One writer at a time (the #2344 pattern): an advisory exclusive lock on `path` + ".lock" around the
/// read-modify-write, the lock file never removed.  ok() is false where the lock could not be taken - the
/// caller then skips the write instead of racing (an unlocked writer is not offered; the write is put_locked
/// or nothing).  POSIX here; the Windows arm follows #2344's LockFileEx shape when this store reaches a
/// Windows build.
class write_lock {
public:
    explicit write_lock(const std::string& path) {
#if !defined(_WIN32)
        fd_ = ::open((path + ".lock").c_str(), O_RDWR | O_CREAT, 0666);
        if (fd_ >= 0 && ::flock(fd_, LOCK_EX) != 0) { ::close(fd_); fd_ = -1; }
#endif
    }
    ~write_lock() {
#if !defined(_WIN32)
        if (fd_ >= 0) { ::flock(fd_, LOCK_UN); ::close(fd_); }
#endif
    }
    bool ok() const { return fd_ >= 0; }
private:
    int fd_ = -1;
};

/// The one write path: the whole read-modify-write under the lock, cal_put's unique temp name + rename inside.
/// Returns false where the row was not kept (nothing to keep, no file, or no lock).
inline bool put_locked(const std::string& file, const std::string& site, const std::string& hw_scope,
                       const std::string& vals) {
    if (file.empty() || vals.empty()) return false;
    const write_lock lk(file);   // (the whole read-modify-write is one critical section)
    if (!lk.ok()) return false;  // (no lock: skip the write rather than race)
    pcie::cal_put(file, site + " | " + hw_scope, vals,
                  [](const std::string& a, const std::string& b) { return std::rename(a.c_str(), b.c_str()) == 0; },
                  /*locked=*/true);   // (write_lock above holds the sidecar's lock; cal_put must not re-take it)
    return true;
}

/// The engine binary's own fingerprint (a 128-bit value over /proc/self/exe, two de-correlated FNV-1a passes -
/// the second salts each byte with its offset over the whole file; identity, not secrecy): a rebuild's rows must
/// not be read as this build's (#2344's file_lock pattern guards the write; this guards the key).  "" where the
/// executable cannot be read.
inline std::string binary_fingerprint() {
    static const std::string cached = [] {
#if !defined(_WIN32)
        FILE* f = std::fopen("/proc/self/exe", "rb");
        if (f == nullptr) return std::string();
        const uint64_t prime = 1099511628211ull, basis = 14695981039346656037ull;
        uint64_t h1 = basis, h2 = basis;
        size_t off = 0;
        char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0)
            for (size_t i = 0; i < n; ++i, ++off) {
                h1 = (h1 ^ (uint8_t) buf[i]) * prime;
                h2 = (h2 ^ (uint8_t) (buf[i] ^ (uint8_t) off)) * prime;   // (offset-salted: decorrelated whole-file)
            }
        std::fclose(f);
        char out[33];
        std::snprintf(out, sizeof out, "%016llx%016llx", (unsigned long long) h1, (unsigned long long) h2);
        return std::string(out);
#else
        return std::string();
#endif
    }();
    return cached;
}

// The load a measurement was taken under (N3): a value kept under a loaded machine is that machine's bad hour
// kept forever, so a row records its load and a start that measures over load1>50 does not keep the answer.
inline double parse_load1(const char* s) {
    if (s == nullptr || *s == '\0') return -1.0;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    return end == s || v < 0 ? -1.0 : v;
}
/// The machine's load average over the last minute; -1 where it cannot be read (then not a reason to skip).
inline double load1() {
#if !defined(_WIN32)
    if (FILE* f = std::fopen("/proc/loadavg", "r")) {
        char s[64];
        const bool ok = std::fgets(s, sizeof s, f) != nullptr;
        std::fclose(f);
        if (ok) return parse_load1(s);
    }
#endif
    return -1.0;
}
/// A row is kept only when it was measured under a quiet-enough machine (load1 <= 50; an unreadable load is not
/// held against the measurement).
inline bool load_quiet() {
    const double l = load1();
    return l < 0 || l <= 50.0;
}
/// DS4_CAL_FORCE=1: measure again this start (the row is re-kept if the machine is quiet).
inline bool forced() {
    const char* e = std::getenv("DS4_CAL_FORCE");
    return e != nullptr && std::strcmp(e, "1") == 0;
}

}  // namespace maya::ds4::cal
#endif
