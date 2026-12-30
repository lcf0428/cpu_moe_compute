# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for the native eager and graph admission policy."""

import random

import pytest
import torch

from cpu_moe_compute import _dispatch
from cpu_moe_compute.policy import greedy
from cpu_moe_compute.runtime import CpuMissConfig


def planner(experts, slots, costs):
    native = _dispatch.NativeHostPlanner(experts, slots, 0, 0, 1, slots, None, [0.0] * experts)
    native.configure_greedy(_dispatch.GreedyCosts(*costs))
    return native


def test_balance_modes():
    assert CpuMissConfig(4, 12).balance_mode == "cpu_only"
    for mode in ("legacy", "greedy"):
        assert CpuMissConfig(4, 12, mode).balance_mode == mode
    for invalid in (True, False, "auto", None):
        with pytest.raises(ValueError, match="balance_mode"):
            CpuMissConfig(4, 12, invalid)


def test_cost_fit():
    cpu = [[1], [2], [6], [7], [8, 1], [13, 2], [1, 1, 2]]
    samples = [(c, 9 + 5 * len(c) + 4 * greedy._tiles(c, 6) + 3 * sum(c)) for c in cpu]
    assert greedy._fit_cpu(samples, 6) == [9, 5, 4, 3]
    assert greedy._fit_cpu(samples[:3], 6) == [18, 0, 0, 3]
    assert greedy._copy_slope({0: 5, 1: 7, 8: 21, 16: 37, 32: 69}) == 2
    shapes = greedy._shapes(16)
    samples = [
        (b, counts, 20 + 2 * b + 7 * len(counts) + 5 * greedy._tiles(counts, 4))
        for b in shapes for _, counts in greedy._patterns(6 * b, 24)
    ]
    assert greedy._fit_npu(samples, shapes) == (4, 7, 5, list(range(22, 53, 2)))


def test_more_than_eight_transfers_and_legacy():
    ids = torch.arange(12, 24, dtype=torch.int32).view(2, 6)
    scores = torch.ones_like(ids, dtype=torch.float32)
    mapping = torch.tensor(list(range(12)) + [-1] * 12)
    native = planner(24, 12, [0, 1000, 0, 0, 1, 2, 1, 4, [0, 0], [1, 1]])
    loads = native.prepare(ids.data_ptr(), scores.data_ptr(), mapping.data_ptr(), 2, 6, 4, 8)
    assert loads == [(i, i + 12) for i in range(12)]
    assert mapping.tolist() == [-1] * 12 + list(range(12))
    assert (ids == -1).all() and not scores.any()
    legacy = _dispatch.NativeHostPlanner(4, 2, 0, 8, 13, 2, None, [0.0] * 4, 0, 3)
    assert legacy.plan([[2, 3], [3, -1]], [[1, 1], [1, 0]], [0, 1, -1, -1]).loads == [(0, 3)]


def test_greedy_matches_recomputed_physical_groups():
    rng = random.Random(73)
    for _ in range(400):
        rows, slots, experts = rng.randint(1, 16), rng.randint(2, 10), 20
        mapping = list(range(slots)) + [-1] * (experts - slots)
        rng.shuffle(mapping)
        ids = [rng.sample(range(-1, experts + 1), 6) for _ in range(rows)]
        scores = [rng.choices([0.0, 0.5, 1.0], k=6) for _ in ids]
        start, a, q, b, d, an, qn, empty, base = [rng.randint(1, 25) for _ in range(9)]
        width = rng.choice([1, 2, 4, 8])
        native = planner(experts, slots, [start, a, q, b, d, an, qn, width, [empty] * rows, [base] * rows])
        plan = native.plan(ids, scores, mapping)
        valid = [e if 0 <= e < experts and w else -1 for row, ws in zip(ids, scores) for e, w in zip(row, ws)]
        counts = [valid.count(e) for e in range(experts)]
        misses = sorted((e for e in range(experts) if counts[e] and mapping[e] < 0), key=lambda e: (-counts[e], e))
        cold = [mapping[e] for e in range(experts) if not counts[e] and mapping[e] >= 0]
        loads = list(zip(cold, misses))

        def estimate(k):
            cpu = [counts[e] for e in misses[k:]]
            host = start + a * len(cpu) + q * greedy._tiles(cpu, 6) + b * sum(cpu) if cpu else empty
            physical = [0] * slots
            moved = {e: s for s, e in loads[:k]}
            for e in valid:
                physical[max(0, moved.get(e, mapping[e])) if e >= 0 else 0] += 1
            groups = [m for m in physical if m]
            return max(host, k * d + base + an * len(groups) + qn * greedy._tiles(groups, width))

        best = min(range(len(loads) + 1), key=estimate)
        assert plan.loads == loads[:best]
        assert [e for row in plan.cpu_ids for e in row] == [e if e in misses[best:] else -1 for e in valid]


@pytest.mark.parametrize("mode", ["cpu_only", "legacy", "greedy"])
def test_execution_selects_policy(mode, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from cpu_moe_compute.execution import layer
    from cpu_moe_compute.policy.calibration import CpuMoeCosts
    from cpu_moe_compute.runtime import CpuMoeRuntime

    runtime = CpuMoeRuntime.__new__(CpuMoeRuntime)
    runtime.stream, runtime.costs = None, {}
    runtime.config = CpuMissConfig(1, 2, mode)
    runtime.affinity = SimpleNamespace(
        dma_cpu=3, compute_cpus=((0,),), numa_nodes=(0,), poll_cpu=1, completion_cpu=2
    )
    plan = SimpleNamespace(num_experts=4, num_slots=2, nz_fields=((),) * 4)
    legacy = Mock(return_value=CpuMoeCosts(100, 110, 5))
    monkeypatch.setattr(layer, "calibrated_layer_costs", legacy)
    monkeypatch.setattr(layer, "CpuExpertBackend", Mock())
    mapping = torch.tensor([0, 1, -1, -1])
    exe = layer.CpuExpertExecution(runtime, 0, plan, mapping, 2, 64, 64)
    runtime.layers = [exe]
    assert legacy.call_count == int(mode == "legacy")
    if mode == "greedy":
        with pytest.raises(RuntimeError, match="calibrate_greedy"):
            exe.prepare(None, None, None)
        monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
        costs = _dispatch.GreedyCosts(0, 2, 0, 0, 100, 1, 0, 2, [0, 0], [1, 1])
        probe = Mock(return_value=costs)
        monkeypatch.setattr(greedy, "calibrate", probe)
        runtime.calibrate_greedy(None)
        probe.assert_called_once()
        slots, weights, _ = exe.prepare(None, torch.tensor([[1, 3]]), torch.tensor([[0.0, 1.0]]))
        assert slots.tolist() == [[0, 0]] and not weights.any()
    out = exe.native_planner.plan([[2, 1]], [[1, 1]], mapping.tolist())
    assert out.loads == ([(0, 2)] if mode == "legacy" else [])


def test_cpu_probe_executes_real_nz_kernel(monkeypatch):
    from types import SimpleNamespace

    from cpu_moe_compute import _kernels as ext

    config = ext.WorkerPoolConfig()
    config.subpool_count = 1
    config.subpool_numa_map = [0]
    config.subpool_thread_count = [1]
    config.subpool_cpus = [ext.available_worker_pool_cpus([0])[0][:1]]
    cpu = ext.CPUInfer(config)
    dim = 64
    fields = [torch.zeros((4, size), dtype=torch.uint8) for size in (4096, 2048, 256, 128)]
    pointers = [[row.data_ptr() for row in field] for field in fields]
    moe = ext.moe.NZMOE(cpu.backend_, 0, dim, dim, 2, 7, pointers)
    cfg = SimpleNamespace(layer_idx=0, hidden_size=dim, intermediate_size=dim, top_k=2, num_experts=4)
    backend = SimpleNamespace(config=cfg, _wrapper=SimpleNamespace(cpu_infer=cpu, moe=moe))

    # Host-only test, no accelerator allocator needed.
    def unpinned(fn):
        def create(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return fn(*args, **kwargs)
        return create

    for name in ("empty", "full"):
        monkeypatch.setattr(torch, name, unpinned(getattr(torch, name)))
    costs, zero = greedy._measure_cpu(backend, greedy._shapes(7))
    assert len(costs) == 4 and sum(costs) > 0 and min(costs) >= 0
    assert len(zero) == 7 and min(zero) > 0
