// The engine's calibration results, kept from one start to the next (138): a start measures some choices on the
// hardware it finds - the CPU lane's MXFP4 tier, the lane's stream factors, a draft's cost - and the A/B protocol
// pins them off because two arms may measure differently.  Kept in a file, keyed by what the choice depends on
// (the engine version, the CPU or GPU it was measured on), a start reads its predecessor's answer instead of
// measuring again: same machine, same version, same choice - and an A/B arm shares the file instead of pinning.
//
// The format is the lane-times file's (ds4_pcie.hpp's cal_get/cal_put: "key<TAB>values" lines), so one file can
// hold every site's rows; each site's key carries its own scope, and DS4_CAL=none turns all of it off.
#ifndef MAYA_DS4_CAL_STORE_H
#define MAYA_DS4_CAL_STORE_H
#include <cstdio>
#include <cstdlib>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif
#include <cstring>
#include <string>
#include "ds4_pcie.hpp"

namespace maya::ds4::cal {

/// The store's file: DS4_CAL (a path, or "none": not kept); `dflt` is the site's own default (a pack's
/// lane-times.txt stays that site's file - a choice may keep its own, as the lane's does today).
inline std::string store_file(const char* dflt) {
    const char* e = std::getenv("DS4_CAL");
    if (e != nullptr) return std::string(e) == "none" ? std::string() : e;
    return dflt == nullptr ? std::string() : dflt;
}

/// The scope a calibration was measured in, as the key's tail: the engine version (a rebuild may change what is
/// measured) plus what the choice depends on - the CPU (its brand string, as the MXFP4 tier does) or a GPU (its
/// bus id and name).  Never a full path or a PCI id alone: same CPU model, same answer.
inline std::string scope(const std::string& hw) {
#ifdef MAYA_VERSION
    return std::string("v=" MAYA_VERSION) + " | " + hw;
#else
    return "v=? | " + hw;
#endif
}

inline std::string get(const std::string& file, const std::string& site, const std::string& hw_scope) {
    if (file.empty()) return std::string();
    return pcie::cal_get(file, site + " | " + hw_scope);
}
inline void put(const std::string& file, const std::string& site, const std::string& hw_scope,
                const std::string& vals) {
    if (file.empty() || vals.empty()) return;
    pcie::cal_put(file, site + " | " + hw_scope, vals,
                  [](const std::string& a, const std::string& b) { return std::rename(a.c_str(), b.c_str()) == 0; });
}

}  // namespace maya::ds4::cal
#endif

namespace maya::ds4::cal {

/// The engine binary's own fingerprint (a 128-bit value over /proc/self/exe, two independent FNV-1a passes —
/// identity, not secrecy): a rebuild's rows must not be read as this build's (#2344's file_lock pattern guards
/// the write; this guards the key).  "" where the executable cannot be read.
inline std::string binary_fingerprint() {
    static const std::string cached = [] {
#if !defined(_WIN32)
        FILE* f = std::fopen("/proc/self/exe", "rb");
        if (f == nullptr) return std::string();
        uint64_t h1 = 1469598103934665603ull, h2 = 14695981039346656037ull;   // (two offset bases)
        char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0)
            for (size_t i = 0; i < n; ++i) {
                h1 = (h1 ^ (uint8_t) buf[i]) * 1099511628211ull;
                h2 = (h2 ^ (uint8_t) buf[(i * 7 + 13) % n]) * 1099511628211ull;   // (a de-correlated second pass)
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

/// One writer at a time (the #2344 pattern): an advisory exclusive lock on `path` + ".lock" around the
/// read-modify-write, the lock file never removed.  POSIX here; the Windows arm follows #2344's LockFileEx
/// shape when this store reaches a Windows build.
class write_lock {
public:
    explicit write_lock(const std::string& path) {
#if !defined(_WIN32)
        fd_ = ::open((path + ".lock").c_str(), O_RDWR | O_CREAT, 0666);
        if (fd_ >= 0) ::flock(fd_, LOCK_EX);
#endif
    }
    ~write_lock() {
#if !defined(_WIN32)
        if (fd_ >= 0) { ::flock(fd_, LOCK_UN); ::close(fd_); }
#endif
    }
private:
    int fd_ = -1;
};

inline void put_locked(const std::string& file, const std::string& site, const std::string& hw_scope,
                       const std::string& vals) {
    if (file.empty() || vals.empty()) return;
    const write_lock lk(file);   // (the whole read-modify-write is one critical section)
    pcie::cal_put(file, site + " | " + hw_scope, vals,
                  [](const std::string& a, const std::string& b) { return std::rename(a.c_str(), b.c_str()) == 0; });
}

}  // namespace maya::ds4::cal
