#pragma once
// Vector-file I/O shared by the CLI and the unit tests. The same files are
// produced and consumed by tests/oracle/*.py, which parse an identical
// format — one file, three consumers, one convention.
//
// Format (whitespace-separated; lines starting with '#' are comments):
//   # anything
//   <N> <num_primes P>
//   <q_1> <psi_1>
//   ...
//   <q_P> <psi_P>
//   COEFFS
//   <coeff 0 as decimal, arbitrary precision, in [0, Q)>   (N lines)

#include "ntt/param_gen.hpp"
#include <unordered_set>
#include <charconv>
#include <cstdint>
#include <string_view>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ntt {

struct VectorFile {
  uint64_t n = 0;
  std::vector<uint64_t> q;         // RNS primes
  std::vector<uint64_t> psi;       // per-prime primitive 2N-th roots of unity
  std::vector<std::string> coeffs; // decimal big-int coefficients
};

namespace detail {

inline std::vector<std::string> tokenize(std::istream &in) {
  std::vector<std::string> tokens;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line[0] == '#')
      continue;
    std::istringstream ls(line);
    std::string tok;
    while (ls >> tok)
      tokens.push_back(tok);
  }
  return tokens;
}

} // namespace detail

// Structural fields and CLI counts must be whole unsigned decimal tokens.
template <typename UInt = uint64_t>
inline UInt parse_unsigned(std::string_view token) {
  UInt value{};
  if (token.empty())
    throw std::invalid_argument("empty unsigned integer");
  const auto end = token.data() + token.size();
  const auto result = std::from_chars(token.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end)
    throw std::invalid_argument("invalid unsigned decimal integer");
  return value;
}

inline VectorFile read_vector(std::istream &in) {
  const std::vector<std::string> t = detail::tokenize(in);

  size_t p = 0;
  auto next = [&t, &p]() -> std::string {
    if (p >= t.size())
      throw std::runtime_error("vector file: truncated");
    return t[p++];
  };

  VectorFile vf;
  vf.n = parse_unsigned(next());
  const uint64_t num_primes = parse_unsigned(next());
  detail::validate_dimension(vf.n);
  if (num_primes == 0)
    throw std::runtime_error("vector file: need >= 1 prime");

  // Per-limb (q, psi) pairs chosen by tests/oracle/gen_vectors.py: each q
  // satisfies (2n) | (q-1) and each psi has order exactly 2n mod its q.
  std::unordered_set<uint64_t> seen;
  for (uint64_t k = 0; k < num_primes; ++k) {
    vf.q.push_back(parse_unsigned(next()));
    if (!seen.insert(vf.q.back()).second)
      throw std::invalid_argument("vector file: duplicate modulus");
    vf.psi.push_back(parse_unsigned(next()));
    detail::validate_root(vf.n, vf.q.back(), vf.psi.back());
  }
  if (next() != "COEFFS")
    throw std::runtime_error("vector file: expected COEFFS");
  // Coefficients stay decimal strings on purpose: they are drawn from
  // [0, Q) for the full RNS product Q — hundreds of bits, far beyond
  // uint64 — and every consumer reduces them per-limb on demand.
  // Digits-only check keeps the format strictly decimal: no signs, no hex.
  for (uint64_t i = 0; i < vf.n; ++i) {
    std::string c = next();
    for (char ch : c)
      if (ch < '0' || ch > '9')
        throw std::runtime_error("vector file: bad coefficient");
    vf.coeffs.push_back(std::move(c));
  }
  if (p != t.size() || in.bad())
    throw std::runtime_error("vector file: unexpected trailing data or read error");
  // Compare with Q once using the largest coefficient. Stop growing the
  // decimal product as soon as it has more digits than any input.
  std::string_view largest = "0";
  for (const auto &digits : vf.coeffs) {
    const auto first = digits.find_first_not_of('0');
    if (first == std::string::npos) continue;
    const auto value = std::string_view(digits).substr(first);
    if (value.size() > largest.size() || (value.size() == largest.size() && value > largest))
      largest = value;
  }
  std::string product = "1";
  for (auto prime : vf.q) {
    __uint128_t carry = 0;
    for (auto digit = product.rbegin(); digit != product.rend(); ++digit) {
      carry += static_cast<__uint128_t>(*digit - '0') * prime;
      *digit = static_cast<char>('0' + carry % 10);
      carry /= 10;
    }
    if (carry) product.insert(0, std::to_string(static_cast<uint64_t>(carry)));
    if (product.size() > largest.size()) return vf;
  }
  if (product.size() < largest.size() || largest >= product)
    throw std::invalid_argument("vector file: coefficient outside [0,Q)");
  return vf;
}

inline VectorFile read_vector_file(const std::string &path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open vector file: " + path);
  return read_vector(in);
}

// Reduce an arbitrary-precision decimal string mod q, Horner over digits:
// ((d0*10 + d1)*10 + d2)... — one mul-add-mod per digit, no bignum needed.
// Use a wide intermediate for the larger supported primes.
inline uint64_t reduce_decimal_mod(const std::string &decimal, uint64_t q) {
  if (!q || decimal.empty())
    throw std::invalid_argument("decimal reduction needs digits and a nonzero modulus");
  uint64_t r = 0;
  for (char ch : decimal) {
    if (ch < '0' || ch > '9')
      throw std::invalid_argument("invalid decimal digit");
    const auto digit = static_cast<uint64_t>(ch - '0');
    if (q < (uint64_t{1} << 60))
      r = (r * 10 + digit) % q;
    else
      r = static_cast<uint64_t>((static_cast<__uint128_t>(r) * 10 + digit) % q);
  }
  return r;
}

} // namespace ntt
