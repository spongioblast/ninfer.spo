#pragma once

// Minimal .npy reader for DeepSeek-V4.1 parity fixtures. Little-endian, C order, version 1-3.
// bf16 arrays are written by the fixture scripts as uint16 ("<u2") holding the raw bits.

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::test::npy {

struct Array {
  std::string dtype;  // numpy descr, e.g. "<f4", "<u2", "<i4", "<i8", "|u1", "|b1"
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;

  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
  size_t item_size() const { return dtype.empty() ? 0 : static_cast<size_t>(std::stoi(dtype.substr(2))); }

  template <class T>
  const T* as(const char* expected) const {
    if (dtype != expected) throw std::runtime_error("npy dtype " + dtype + ", expected " + expected);
    return reinterpret_cast<const T*>(bytes.data());
  }
  const float* f32() const { return as<float>("<f4"); }
  const uint16_t* bf16_bits() const { return as<uint16_t>("<u2"); }
  const int32_t* i32() const { return as<int32_t>("<i4"); }
  const int64_t* i64() const { return as<int64_t>("<i8"); }
  const uint8_t* u8() const { return as<uint8_t>("|u1"); }

  std::vector<float> to_f32() const {
    std::vector<float> out(static_cast<size_t>(numel()));
    if (dtype == "<f4") {
      std::memcpy(out.data(), bytes.data(), out.size() * 4);
    } else if (dtype == "<u2") {
      const uint16_t* p = bf16_bits();
      for (size_t i = 0; i < out.size(); ++i) {
        uint32_t u = static_cast<uint32_t>(p[i]) << 16;
        std::memcpy(&out[i], &u, 4);
      }
    } else {
      throw std::runtime_error("npy to_f32 unsupported dtype " + dtype);
    }
    return out;
  }
};

namespace detail {

inline std::string field(const std::string& header, const std::string& key) {
  size_t at = header.find("'" + key + "'");
  if (at == std::string::npos) throw std::runtime_error("npy header lacks " + key);
  at = header.find(':', at) + 1;
  while (at < header.size() && header[at] == ' ') ++at;
  if (header[at] == '\'') {
    size_t end = header.find('\'', at + 1);
    return header.substr(at + 1, end - at - 1);
  }
  if (header[at] == '(') return header.substr(at + 1, header.find(')', at) - at - 1);
  size_t end = header.find_first_of(",}", at);
  return header.substr(at, end - at);
}

}  // namespace detail

inline Array load(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  char magic[8];
  in.read(magic, 8);
  if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("not an npy file: " + path.string());
  uint32_t header_len = 0;
  if (magic[6] == 1) {
    uint16_t len16 = 0;
    in.read(reinterpret_cast<char*>(&len16), 2);
    header_len = len16;
  } else {
    in.read(reinterpret_cast<char*>(&header_len), 4);
  }
  std::string header(header_len, '\0');
  in.read(header.data(), header_len);

  Array out;
  out.dtype = detail::field(header, "descr");
  if (detail::field(header, "fortran_order").find("True") != std::string::npos) {
    throw std::runtime_error("fortran-order npy unsupported: " + path.string());
  }
  std::string shape = detail::field(header, "shape");
  size_t pos = 0;
  while (pos < shape.size()) {
    size_t comma = shape.find(',', pos);
    std::string part = shape.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (part.find_first_of("0123456789") != std::string::npos) out.shape.push_back(std::stoll(part));
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  out.bytes.resize(static_cast<size_t>(out.numel()) * out.item_size());
  in.read(reinterpret_cast<char*>(out.bytes.data()), static_cast<std::streamsize>(out.bytes.size()));
  if (!in) throw std::runtime_error("truncated npy: " + path.string());
  return out;
}

}  // namespace ninfer::test::npy
