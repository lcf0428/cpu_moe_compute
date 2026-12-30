// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

// One demand channel owns the pinned inputs/output and its reusable scratch.
// Match resident_substitution.py, including both batch-wide source vetoes.
class ResidentSubstitution {
  using Id = int64_t;
  Id experts_, k_, capacity_;
  float lower_, upper_;
  const float* scores_;
  const int32_t* observed_;
  Id* effective_;
  std::vector<float> boundary_, work_;
  std::vector<uint8_t> blocked_, selected_;
  std::vector<Id> sources_, residents_;
  std::vector<Id> demand_delta_;

 public:
  ResidentSubstitution(Id experts, Id k, Id capacity, double band,
                       uintptr_t scores, uintptr_t observed, uintptr_t effective)
      : experts_(experts), k_(k), capacity_(capacity), lower_(1.0 - band), upper_(1.0 + band),
        scores_(reinterpret_cast<const float*>(scores)), observed_(reinterpret_cast<const int32_t*>(observed)),
        effective_(reinterpret_cast<Id*>(effective)) {
    if (k < 1 || k >= experts || capacity < 1 || !(band > 0 && band <= 1) || !scores || !observed || !effective)
      throw std::invalid_argument("Invalid resident substitution channel");
    boundary_.resize(capacity);
    work_.resize(experts);
    demand_delta_.resize(experts);
    blocked_.resize(experts);
    selected_.resize(experts);
    sources_.reserve(k);
    residents_.reserve(experts);
  }

  Id experts() const { return experts_; }
  Id demand_delta(Id expert) const { return demand_delta_[expert]; }

  bool matches(Id experts, Id k, Id capacity) const {
    return experts == experts_ && k == k_ && capacity == capacity_;
  }

  // Input IDs are already masked (-1 for invalid/zero-weight routes).
  // Always publish all rows, including exact prompt tails and graph padding.
  void apply(uintptr_t ids, uintptr_t mapping, Id rows, int map_size) {
    if (!ids || !mapping || rows < 0 || rows > capacity_ || (map_size != 4 && map_size != 8))
      throw std::invalid_argument("Invalid resident substitution input");
    auto* routes = reinterpret_cast<Id*>(ids);
    auto resident = [&](Id e) {
      return map_size == 8 ? reinterpret_cast<const Id*>(mapping)[e] >= 0
                           : reinterpret_cast<const int32_t*>(mapping)[e] >= 0;
    };
    std::fill(demand_delta_.begin(), demand_delta_.end(), 0);
    std::copy_n(routes, rows * k_, effective_);
    const Id active = std::clamp<Id>(*observed_, 0, rows);
    if (!active) return;
    std::fill(blocked_.begin(), blocked_.end(), 0);
    for (Id r = 0; r < active; ++r) {
      auto* row = routes + r * k_;
      auto* s = scores_ + r * experts_;
      // A partial top-k cannot establish a trustworthy band. Keep its misses exact.
      boundary_[r] = -1;
      bool complete = true, miss = false;
      float weakest = INFINITY;
      std::fill(selected_.begin(), selected_.end(), 0);
      for (Id j = 0; j < k_; ++j) {
        Id e = row[j];
        if (e < 0 || e >= experts_ || selected_[e]) { complete = false; continue; }
        selected_[e] = 1;
        weakest = std::min(weakest, s[e]);
        miss |= !resident(e);
      }
      if (!miss) continue;
      float peak = -INFINITY;
      for (Id e = 0; e < experts_; ++e) {
        if (!std::isfinite(s[e])) { complete = false; break; }
        if (!selected_[e]) peak = std::max(peak, s[e]);
      }
      if (complete) {
        if (peak > weakest) {
          std::copy_n(s, experts_, work_.begin());
          std::nth_element(work_.begin(), work_.begin() + k_, work_.end(), std::greater<float>());
          peak = work_[k_];
        }
        boundary_[r] = std::max(0.0f, peak);
      }
      for (Id j = 0; j < k_; ++j) {
        Id e = row[j];
        if (e >= 0 && e < experts_ && !resident(e) && (!complete || s[e] >= boundary_[r] * upper_))
          blocked_[e] = 1;
      }
    }

    // Don't let a shortage in one row change the pairing order in later rows.
    for (Id r = 0; r < active; ++r) {
      const float b = boundary_[r];
      if (b < 0) continue;
      auto* row = routes + r * k_;
      auto* s = scores_ + r * experts_;
      sources_.clear();
      residents_.clear();
      std::fill(selected_.begin(), selected_.end(), 0);
      for (Id j = 0; j < k_; ++j) {
        selected_[row[j]] = 1;
        if (!resident(row[j]) && !blocked_[row[j]]) sources_.push_back(j);
      }
      if (sources_.empty()) continue;
      for (Id e = 0; e < experts_; ++e)
        if (!selected_[e] && resident(e) && s[e] >= b * lower_ && s[e] <= b) residents_.push_back(e);
      std::sort(sources_.begin(), sources_.end(), [&](Id a, Id b) {
        return s[row[a]] == s[row[b]] ? a < b : s[row[a]] > s[row[b]];
      });
      std::sort(residents_.begin(), residents_.end(), [&](Id a, Id b) {
        return s[a] == s[b] ? a < b : s[a] > s[b];
      });
      size_t kept = sources_.size() - std::min(sources_.size(), residents_.size());
      for (size_t i = kept; i < sources_.size(); ++i)
        effective_[r * k_ + sources_[i]] = residents_[i - kept];
    }
    for (Id i = 0; i < active * k_; ++i) {
      Id e = routes[i];
      if (e >= 0 && e < experts_ && effective_[i] == e) blocked_[e] = 1;
    }
    for (Id i = 0; i < active * k_; ++i) {
      if (effective_[i] != routes[i] && blocked_[routes[i]]) effective_[i] = routes[i];
      if (effective_[i] != routes[i]) {
        ++demand_delta_[routes[i]];
        --demand_delta_[effective_[i]];
      }
      routes[i] = effective_[i];
    }
  }
};
