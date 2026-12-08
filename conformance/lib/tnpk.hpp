// TNPK record container: header-only C++17 reader/writer.
// Format description lives in conformance/lib/tnpk.mjs. Native conformance
// runners (Vulkan today; Metal and CUDA next) include this file directly.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tnpk {

enum DType : uint32_t { F32 = 0, U32 = 1, U8 = 2 };

struct Record {
    uint32_t dtype = F32;
    uint32_t count = 0;
    std::vector<uint8_t> bytes; // 4-byte aligned by std::vector's allocator
};

inline uint32_t pad4(uint32_t n) { return (n + 3u) & ~3u; }

// 64-bit FNV-1a, used to tie a result file to the exact scene pack it came from.
inline uint64_t fnv1a64(const uint8_t* data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) { h ^= data[i]; h *= 0x100000001b3ull; }
    return h;
}

class File {
public:
    static File read(const std::string& path) {
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) throw std::runtime_error("TNPK: cannot open " + path);
        std::vector<uint8_t> raw;
        uint8_t buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) raw.insert(raw.end(), buf, buf + n);
        std::fclose(fp);

        File f;
        f.fnv_ = fnv1a64(raw.data(), raw.size());
        if (raw.size() < 12 || std::memcmp(raw.data(), "TNPK", 4) != 0) throw std::runtime_error("TNPK: bad magic in " + path);
        size_t off = 4;
        auto u32 = [&](const char* what) {
            if (off + 4 > raw.size()) throw std::runtime_error(std::string("TNPK: truncated (") + what + ") in " + path);
            uint32_t v;
            std::memcpy(&v, raw.data() + off, 4);
            off += 4;
            return v;
        };
        if (u32("version") != 1u) throw std::runtime_error("TNPK: unsupported version in " + path);
        uint32_t nrec = u32("count");
        for (uint32_t r = 0; r < nrec; ++r) {
            uint32_t nameLen = u32("name length");
            if (nameLen > 256u || off + pad4(nameLen) > raw.size()) throw std::runtime_error("TNPK: bad record name in " + path);
            std::string name(reinterpret_cast<const char*>(raw.data() + off), nameLen);
            off += pad4(nameLen);
            Record rec;
            rec.dtype = u32("dtype");
            rec.count = u32("element count");
            if (rec.dtype > U8) throw std::runtime_error("TNPK: unknown dtype for " + name);
            uint64_t byteLen = uint64_t(rec.count) * (rec.dtype == U8 ? 1u : 4u);
            uint64_t padded = (byteLen + 3u) & ~uint64_t(3);
            if (off + padded > raw.size()) throw std::runtime_error("TNPK: truncated data for " + name);
            rec.bytes.assign(raw.begin() + off, raw.begin() + off + size_t(byteLen));
            off += size_t(padded);
            f.records_.emplace(std::move(name), std::move(rec));
        }
        return f;
    }

    bool has(const std::string& name) const { return records_.count(name) != 0; }
    uint64_t fnv() const { return fnv_; }

    uint32_t count(const std::string& name) const {
        auto it = records_.find(name);
        return it == records_.end() ? 0u : it->second.count;
    }
    // Returns nullptr for a missing or empty record (optional mesh arrays).
    const float* f32(const std::string& name) const { return static_cast<const float*>(typed(name, F32)); }
    const uint32_t* u32(const std::string& name) const { return static_cast<const uint32_t*>(typed(name, U32)); }

    float scalarF(const std::string& name) const { return require(name, F32, 1).bytes.empty() ? 0.0f : *f32(name); }
    uint32_t scalarU(const std::string& name) const { return *static_cast<const uint32_t*>(static_cast<const void*>(require(name, U32, 1).bytes.data())); }
    const float* vecF(const std::string& name, uint32_t n) const { return static_cast<const float*>(static_cast<const void*>(require(name, F32, n).bytes.data())); }

    void putF32(const std::string& name, const float* data, size_t n) { put(name, F32, data, n, 4); }
    void putU32(const std::string& name, const uint32_t* data, size_t n) { put(name, U32, data, n, 4); }
    void putText(const std::string& name, const std::string& s) { put(name, U8, s.data(), s.size(), 1); }

    void write(const std::string& path) const {
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) throw std::runtime_error("TNPK: cannot write " + path);
        auto w32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, fp); };
        const uint8_t zeros[4] = {0, 0, 0, 0};
        std::fwrite("TNPK", 1, 4, fp);
        w32(1u);
        w32(uint32_t(order_.size()));
        for (const auto& name : order_) {
            const Record& rec = records_.at(name);
            w32(uint32_t(name.size()));
            std::fwrite(name.data(), 1, name.size(), fp);
            std::fwrite(zeros, 1, pad4(uint32_t(name.size())) - name.size(), fp);
            w32(rec.dtype);
            w32(rec.count);
            if (!rec.bytes.empty()) std::fwrite(rec.bytes.data(), 1, rec.bytes.size(), fp);
            std::fwrite(zeros, 1, pad4(uint32_t(rec.bytes.size())) - rec.bytes.size(), fp);
        }
        if (std::fclose(fp) != 0) throw std::runtime_error("TNPK: failed writing " + path);
    }

private:
    const void* typed(const std::string& name, uint32_t dtype) const {
        auto it = records_.find(name);
        if (it == records_.end() || it->second.count == 0) return nullptr;
        if (it->second.dtype != dtype) throw std::runtime_error("TNPK: wrong dtype for " + name);
        return it->second.bytes.data();
    }
    const Record& require(const std::string& name, uint32_t dtype, uint32_t n) const {
        auto it = records_.find(name);
        if (it == records_.end()) throw std::runtime_error("TNPK: missing record " + name);
        if (it->second.dtype != dtype || it->second.count != n) throw std::runtime_error("TNPK: unexpected shape for " + name);
        return it->second;
    }
    void put(const std::string& name, uint32_t dtype, const void* data, size_t n, size_t elem) {
        Record rec;
        rec.dtype = dtype;
        rec.count = uint32_t(n);
        rec.bytes.resize(n * elem);
        if (n) std::memcpy(rec.bytes.data(), data, n * elem);
        if (!records_.count(name)) order_.push_back(name);
        records_[name] = std::move(rec);
    }

    std::map<std::string, Record> records_;
    std::vector<std::string> order_;
    uint64_t fnv_ = 0;
};

} // namespace tnpk
