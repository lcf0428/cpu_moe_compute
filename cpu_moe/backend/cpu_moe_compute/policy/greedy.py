# SPDX-License-Identifier: Apache-2.0
"""Startup calibration for hit-count ordered CPU MoE admission. All times are ns."""

import logging
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

_LOG = logging.getLogger(__name__)


def _shapes(capacity):
    # Interpolate shape-dependent baselines between sampled batch sizes.
    sizes = {capacity, *(1 << i for i in range(capacity.bit_length()))}
    return sorted(sizes | {n for n in (3, 6, 12, 24) if n <= capacity})


def _baseline(shapes, times):
    return np.rint(np.interp(np.arange(1, shapes[-1] + 1), shapes, times)).astype(int).tolist()


def _fit(features, times):
    from scipy.optimize import lsq_linear

    # Drop linearly dependent terms in feature order (e.g. E == Q for small batches).
    x = np.asarray(features, dtype=float)
    keep = []
    for col in range(x.shape[1]):
        if np.linalg.matrix_rank(x[:, keep + [col]]) > len(keep):
            keep.append(col)
    fit = lsq_linear(x[:, keep], times, bounds=(0, np.inf), method="bvls")
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("Invalid nonnegative CPU MoE cost fit")
    result = np.zeros(x.shape[1])
    result[keep] = fit.x
    return result


def _tiles(counts, width):
    return sum((m + width - 1) // width for m in counts)


def _fit_cpu(samples, tile):
    features = [[1, len(counts), _tiles(counts, tile), sum(counts)] for counts, _ in samples]
    return np.rint(_fit(features, [ns for _, ns in samples])).astype(int).tolist()


def _fit_npu(samples, shapes):
    # Keep at least one training sample for every shape, including B=1.
    train, valid = [], []
    for rows in shapes:
        group = [s for s in samples if s[0] == rows]
        train.extend(group[:2] + group[3::2])
        valid.extend(group[2::2])

    def design(data, width):
        return np.array([
            [int(b == rows) for b in shapes] + [len(counts), _tiles(counts, width)]
            for rows, counts, _ in data
        ])

    def fit(data, width):
        return _fit(design(data, width), [ns for _, _, ns in data])

    def score(width):
        if not valid:
            return 0
        prediction = design(valid, width) @ fit(train, width)
        return np.mean(np.abs(prediction - [ns for _, _, ns in valid]))

    width = min((1, 2, 4, 8, 16, 32, 64, 128), key=score)
    costs = np.rint(fit(samples, width)).astype(int).tolist()
    return width, costs[-2], costs[-1], _baseline(shapes, costs[:-2])


def _copy_slope(samples):
    # Fit through the origin after subtracting the zero-load ready path.
    return round(sum(k * (ns - samples[0]) for k, ns in samples.items()) / sum(k * k for k in samples))


def _measure_cpu(backend, shapes):
    from cpu_moe_compute import _dispatch, _kernels

    cfg, wrapper = backend.config, backend._wrapper
    capacity = shapes[-1]
    probe = _kernels.moe.NZMOE(
        wrapper.cpu_infer.backend_, cfg.layer_idx, cfg.hidden_size, cfg.intermediate_size,
        cfg.top_k, capacity, wrapper.moe.weight_pointers(),
    )
    host = dict(device="cpu", pin_memory=True)
    x = torch.full((capacity, cfg.hidden_size), 0.125, dtype=torch.bfloat16, **host)
    output = torch.empty_like(x)
    ids = torch.empty((capacity, cfg.top_k), dtype=torch.int64, **host)
    weights = torch.full(ids.shape, 1.0 / cfg.top_k, dtype=torch.float32, **host)
    count = torch.empty(1, dtype=torch.int32, **host)
    task = probe.forward_task(
        count.data_ptr(), cfg.top_k, ids.data_ptr(), weights.data_ptr(), x.data_ptr(), output.data_ptr(), False
    )

    def measure(rows, pattern):
        count.fill_(rows)
        samples = []
        for rep in range(7):
            # Rotate real source experts to avoid fitting only hot cache reads.
            ids[:rows].copy_(torch.where(pattern < 0, -1, (pattern + rep * 7) % cfg.num_experts))
            start = perf_counter_ns()
            wrapper.cpu_infer.submit(task)
            wrapper.cpu_infer.sync(0)
            if rep >= 2:
                samples.append(perf_counter_ns() - start)
        return median(samples)

    def empty(n):
        return torch.full((n, cfg.top_k), -1, dtype=torch.long, device="cpu")

    zero = _baseline(shapes, [measure(n, empty(n)) for n in shapes])
    samples = []
    for rows in sorted({min(capacity, n) for n in (1, 2, 4, 6, 7, 8, 12, 13, 24, 32)}):
        single = empty(rows)
        single[:, 0] = 0
        repeated = torch.arange(cfg.top_k, device="cpu").expand(rows, -1)
        spread = torch.arange(rows * cfg.top_k, device="cpu").view_as(single) % cfg.num_experts
        skew = spread.clone()
        skew[:, 0] = 0
        skew[:, 1:] = 1 + (spread[:, 1:] - 1) % (cfg.num_experts - 1)
        for pattern in (single, repeated, spread, skew):
            counts = torch.bincount(pattern[pattern >= 0]).tolist()
            samples.append(([m for m in counts if m], measure(rows, pattern)))
    return _fit_cpu(samples, _dispatch.CPU_TOKEN_TILE), zero


def _elapsed(stream, call):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    samples = []
    for i in range(7):
        start.record(stream)
        call()
        end.record(stream)
        end.synchronize()
        if i >= 2:
            samples.append(round(start.elapsed_time(end) * 1_000_000))
    return median(samples)


def _measure_copy(plan, mapping, stream):
    from cpu_moe_compute.transfer.ready_event import NativeReadyEvent

    # Reuse one scratch slot on the same FIFO stream. Never overwrite serving weights.
    scratch = [torch.empty(sizes[0], dtype=torch.uint8, device=mapping.device) for _, _, sizes, _ in plan.fields]
    host = torch.zeros_like(mapping, device="cpu", pin_memory=True)
    target = torch.empty_like(mapping)
    ready = NativeReadyEvent()

    def copy(k):
        for e in range(k):
            for (sources, _, _, _), dst in zip(plan.fields, scratch):
                dst.copy_(sources[e], non_blocking=True)
        if k:
            target.copy_(host, non_blocking=True)
        ready.record(stream)

    sizes = sorted({min(plan.num_slots, k) for k in (0, 1, 2, 4, 8, 16, 32)})
    return _copy_slope({k: _elapsed(stream, lambda k=k: copy(k)) for k in sizes})


def _patterns(routes, slots):
    # Physical slot zero receives the residual (CPU and padded) routes.
    positions = torch.arange(routes, device="cpu")
    seen = set()
    for groups in sorted({min(routes, slots, n) for n in (1, 2, 3, 4, 6, 8, 12, 16, 32, slots)}):
        balanced = positions % groups
        skewed = balanced.clone()
        skewed[routes // 2:] = 0
        for ids in (balanced, skewed):
            counts = tuple(torch.bincount(ids).tolist())
            if counts not in seen:
                seen.add(counts)
                yield ids, counts


def _measure_npu(cfg, plan, shapes, device, stream, run_npu):
    samples = []
    for rows in shapes:
        x = torch.full((rows, cfg.hidden_size), 0.125, device=device, dtype=torch.bfloat16)
        weights = torch.full((rows, cfg.top_k), 1.0 / cfg.top_k, dtype=torch.float32, device=device)
        for ids, counts in _patterns(rows * cfg.top_k, plan.num_slots):
            slots = ids.view(rows, cfg.top_k).to(device=device, dtype=torch.int32)
            elapsed = _elapsed(stream, lambda x=x, weights=weights, slots=slots: run_npu(x, weights, slots))
            samples.append((rows, counts, elapsed))
    return _fit_npu(samples, shapes)


@torch.inference_mode()
def calibrate(backend, plan, mapping, run_npu):
    from cpu_moe_compute._dispatch import GreedyCosts

    shapes = _shapes(backend.config.max_num_tokens)
    stream = torch.npu.current_stream(mapping.device)
    cpu, zero = _measure_cpu(backend, shapes)
    copy = _measure_copy(plan, mapping, stream)
    width, expert, tile, baseline = _measure_npu(backend.config, plan, shapes, mapping.device, stream, run_npu)
    if copy <= 0 or not any(cpu) or not (any(baseline) or expert or tile):
        _LOG.warning("CPU MoE greedy timing unavailable, keeping fixed residency")
        return None
    _LOG.info(
        "CPU MoE greedy ns: CPU(start,expert,tile,route)=%s copy/expert=%d "
        "NPU(width,expert,tile)=%s rows=%s NPU_start=%s CPU_empty=%s",
        cpu, copy, (width, expert, tile), shapes, [baseline[b - 1] for b in shapes], [zero[b - 1] for b in shapes],
    )
    return GreedyCosts(*cpu, copy, expert, tile, width, zero, baseline)
