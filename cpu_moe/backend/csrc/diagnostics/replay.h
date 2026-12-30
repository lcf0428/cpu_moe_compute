// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

// Poll is the only producer of layer records. Python periodically swaps out
// completed batches. No file I/O, Python callbacks or stream sync on the poller.
struct ReplayRecord {
  uint64_t task = 0, layer = 0, rows = 0, active = 0, routes = 0, hits = 0;
  uint64_t copied = 0, evicted = 0, bytes = 0, limit = 0, planner_ns = 0;
  bool graph = false;
  std::array<uint64_t, 9> ticks{};
  std::vector<uint32_t> missing, cpu, groups, substituted;
};

template <typename T>
class TraceQueue {
  std::mutex mutex_;
  std::vector<T> records_;
  size_t dropped_ = 0;
 public:
  void push(T&& row) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (records_.size() < 16384) records_.push_back(std::move(row));
    else ++dropped_;
  }
  auto drain() {
    std::vector<T> batch;
    std::lock_guard<std::mutex> lock(mutex_);
    batch.swap(records_);
    return std::make_pair(std::move(batch), std::exchange(dropped_, 0));
  }
};

struct ReplayProbe {
  using Mark = void (*)(void*, void*);
  uintptr_t device;
  const uint64_t* host;
  Mark launch;
  ReplayRecord pending;
  std::vector<uint32_t> counts, executed;
  std::vector<int64_t> original;

  ReplayProbe(uintptr_t device, uintptr_t host, uintptr_t launch, size_t experts)
      : device(device), host(reinterpret_cast<const uint64_t*>(host)),
        launch(reinterpret_cast<Mark>(launch)), counts(experts), original(experts) {}

  void mark_dma(int point, uintptr_t stream) const {
    launch(reinterpret_cast<void*>(device + point * 128), reinterpret_cast<void*>(stream));
  }
  // The next publication on this channel follows the previous combine and
  // its async timestamp copy. Current combine cannot pass weight_ready yet.
  void flush(TraceQueue<ReplayRecord>& output) {
    if (!pending.task) return;
    for (size_t j = 0; j < pending.ticks.size(); ++j) pending.ticks[j] = host[16 * j];
    if (!pending.copied) pending.ticks[7] = pending.ticks[8] = 0;
    output.push(std::move(pending));
    pending = ReplayRecord{};
  }
  static int64_t read(uintptr_t p, int width, size_t i) {
    return width == 4 ? reinterpret_cast<const int32_t*>(p)[i] : reinterpret_cast<const int64_t*>(p)[i];
  }
  template <class Channel>
  void begin(const Channel& c, uint64_t task, size_t rows) {
    pending.task = task;
    pending.layer = c.layer;
    pending.graph = !c.active_rows;
    pending.rows = rows;
    std::fill(counts.begin(), counts.end(), 0);
    for (size_t e = 0; e < counts.size(); ++e) original[e] = read(c.mapping, c.map_size, e);
    for (size_t r = 0; r < rows; ++r) {
      bool valid = false;
      for (size_t j = r*c.topk; j < (r+1)*c.topk; ++j) {
        auto e = read(c.ids, c.id_size, j);
        if (e >= 0 && size_t(e) < counts.size() && reinterpret_cast<const float*>(c.weights)[j] != 0) {
          ++counts[e]; ++pending.routes; valid = true;
        }
      }
      pending.active += valid;
    }
  }
  // Cache hits/misses describe original demand. CPU and NPU groups describe execution.
  template <class Channel>
  void recount(const Channel& c) {
    executed.assign(counts.size(), 0);
    for (size_t i = 0; i < pending.rows * c.topk; ++i) {
      auto e = read(c.ids, c.id_size, i);
      if (e >= 0 && size_t(e) < counts.size()) ++executed[e];
    }
  }
  template <class Channel>
  void finish(const Channel& c, size_t copied, uint64_t planner_ns) {
    pending.planner_ns = planner_ns;
    pending.copied = copied;
    for (const auto& field : c.dma_layer->fields) pending.bytes += copied * field.bytes;
    uint32_t zero = pending.rows * c.topk;
    size_t protected_slots = 0;
    for (size_t e = 0; e < counts.size(); ++e) {
      auto slot = read(c.mapping, c.map_size, e);
      if (original[e] >= 0 && slot < 0) ++pending.evicted;
      const auto n = c.substitution ? executed[e] : counts[e];
      if (counts[e]) {
        if (original[e] < 0) {
          pending.missing.push_back(counts[e]);
          if (!n) pending.substituted.push_back(counts[e]);
        } else ++pending.hits;
      }
      if (!n) continue;
      if (original[e] >= 0) ++protected_slots;
      if (slot < 0) pending.cpu.push_back(n);
      if (slot > 0) {
        pending.groups.push_back(n);
        zero -= n;
      }
    }
    if (zero) pending.groups.push_back(zero);
    pending.limit = std::min(pending.missing.size() - pending.substituted.size(), c.dma_layer->slots - protected_slots);
  }
};
