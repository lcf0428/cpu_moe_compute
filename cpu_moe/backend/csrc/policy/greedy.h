// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "compute/kernels.hpp"
#include "policy/lrc.h"
#include <stdexcept>

// All costs are nanoseconds. Shape-dependent baselines are indexed by rows - 1.
struct GreedyCosts {
  Id cpu_start, cpu_expert, cpu_tile, cpu_route, copy, npu_expert, npu_tile, width;
  std::vector<Id> cpu_empty, npu_start;

  void validate() const {
    auto valid = [](const std::vector<Id>& costs) {
      return std::all_of(costs.begin(), costs.end(), [](Id v) { return v >= 0; });
    };
    if (cpu_start < 0 || cpu_expert < 0 || cpu_tile < 0 || cpu_route < 0 ||
        copy <= 0 || npu_expert < 0 || npu_tile < 0 || width < 1 ||
        cpu_empty.empty() || cpu_empty.size() != npu_start.size() ||
        !valid(cpu_empty) || !valid(npu_start))
      throw std::invalid_argument("Invalid greedy CPU MoE calibration");
  }

  Id prefix(const std::vector<Id>& missing, const std::vector<Id>& targets,
            const std::vector<Id>& counts, const std::vector<Id>& mapping,
            size_t rows, Id routes, Id limit) const {
    if (!limit || !rows) return 0;
    if (rows > npu_start.size()) throw std::invalid_argument("Uncalibrated CPU MoE shape");
    using Cost = __int128;
    auto cpu = [&](Id m) -> Cost {
      return cpu_expert + Cost(cpu_tile) * (1 + (m - 1) / kt_nz::kTokenTile) + Cost(cpu_route) * m;
    };
    auto npu = [&](Id m) -> Cost {
      return m ? npu_expert + Cost(npu_tile) * (1 + (m - 1) / width) : 0;
    };
    Cost remaining = cpu_start, device = npu_start[rows - 1];
    for (Id e : missing) remaining += cpu(counts[e]);
    // Dispatch includes all top-k positions. The CPU and padding routes have
    // zero score, but still join the physical GMM group for slot zero.
    Id zero = routes;
    for (size_t e = 0; e < counts.size(); ++e) {
      if (mapping[e] > 0 && counts[e]) {
        zero -= counts[e];
        device += npu(counts[e]);
      }
    }
    Cost best = std::max(remaining, device + npu(zero));
    Id chosen = 0;
    for (Id k = 1; k <= limit; ++k) {
      const Id m = counts[missing[k - 1]];
      remaining -= cpu(m);
      device += copy;
      if (targets[k - 1] != 0) {
        zero -= m;
        device += npu(m);
      }
      const Cost host = size_t(k) == missing.size() ? cpu_empty[rows - 1] : remaining;
      const Cost elapsed = std::max(host, device + npu(zero));
      if (elapsed < best) { best = elapsed; chosen = k; }
    }
    return chosen;
  }
};
