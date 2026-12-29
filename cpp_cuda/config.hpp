#pragma once
#include "model.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

inline void require(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

inline unsigned long long integer(const std::string &s, unsigned long long max) {
  require(!s.empty() && s.find_first_not_of("0123456789") == std::string::npos,
          "Invalid integer " + s);
  auto x = std::stoull(s);
  require(x <= max, "Out of range " + s);
  return x;
}

struct Config {
  std::map<std::string, std::string> values;

  explicit Config(const std::string &path) {
    std::ifstream f(path);
    require(bool(f), "Cannot open " + path);
    std::string s, prefix;
    while (std::getline(f, s)) {
      s = s.substr(0, s.find('#'));
      s.erase(
          std::remove_if(s.begin(), s.end(), [](char c) {
            return c == ' ' || c == '\t' || c == '\r';
          }),
          s.end());
      if (s.empty())
        continue;
      if (s == "[base]" || s == "[thick]") {
        prefix = s.substr(1, s.size() - 2) + ".";
        continue;
      }
      auto i = s.find('=');
      require(
          i != std::string::npos &&
              values.emplace(prefix + s.substr(0, i), s.substr(i + 1)).second,
          "Bad line " + s);
    }
  }

  std::vector<double> get(const std::string &k, std::size_t count) const {
    auto it = values.find(k);
    require(it != values.end(), "Missing " + k);
    std::string s = it->second;
    for (char &c : s)
      if (c == '[' || c == ']' || c == ',')
        c = ' ';
    std::istringstream in(s);
    std::vector<double> v(count);
    for (auto &x : v)
      require(bool(in >> x) && std::isfinite(x), "Bad value " + k);
    in >> std::ws;
    require(in.eof(), "Extra value " + k);
    return v;
  }

  double number(const std::string &k) const { return get(k, 1)[0]; }

  Model build(const std::string &which) const {
    std::string p = which + ".";
    Model m;
    m.n = integer(values.at(p + "histories"), 1ULL << 53);
    m.seed = integer(values.at(p + "seed"), 4294967295ULL);
    m.target = number("target_rse");
    auto a = get("source", 6), d = get(p + "detector", 2),
         xs = get("materials", 10);
    double h = number("half_width"), w = number("detector_half_width"),
           l = number("shield_start"), i = number("interface"),
           r = number(p + "shield_end"), q = number("strength");
    require(m.n >= 2 && m.target > 0 && m.target < 1 && q > 0 && w > 0 &&
                w <= h && 0 < a[0] && a[0] < a[1] && a[1] < l && l < i &&
                i < r && r < d[0] && d[0] < d[1] && d[1] < number(p + "right"),
            "Invalid model");
    for (int j : {2, 4})
      require(-h <= a[j] && a[j] < a[j + 1] && a[j + 1] <= h, "Bad source");
    std::copy(a.begin(), a.end(), m.boxes);
    double rest[] = {l, i,  -h, h,    -h,   h,  i, r,  -h,
                     h, -h, h,  d[0], d[1], -w, w, -w, w};
    std::copy(rest, rest + 18, m.boxes + 6);
    require(*std::min_element(xs.begin(), xs.end()) >= 0,
            "Negative cross section");
    for (int k = 0; k < 2; k++) {
      auto x = xs.data() + 5 * k;
      auto t = m.rates + 6 * k;
      t[0] = x[0] + x[1] + x[2];
      t[1] = x[0];
      t[2] = x[0] + x[1];
      t[3] = t[5] = x[3] + x[4];
      t[4] = x[3];
    }
    m.scale = q / ((d[1] - d[0]) * 4 * w * w);
    return m;
  }
};
