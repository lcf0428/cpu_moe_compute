"""Time CPUInfer.submit + sync on synthetic DeepSeek V4.1 NZ experts."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np


HIDDEN, INTERMEDIATE, TOP_K, EXPERTS = 5120, 2304, 6, 16
CASES = ("hot1", "rotate1", "top6", "nine", "repeat2")


def load_kernel(path):
    spec = importlib.util.spec_from_file_location("_kernels", path.resolve())
    if spec is None:
        raise ValueError(f"Expected a CPython extension, got {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_pool(ext, cpus, node):
    workers, queue, caller = cpus[:4], cpus[4], cpus[5]
    config = ext.WorkerPoolConfig()
    config.subpool_count = 1
    config.subpool_numa_map = [node]
    config.subpool_thread_count = [len(workers)]
    config.subpool_cpus = [workers]
    tasks = Path("/proc/self/task")
    existing = set(tasks.iterdir())
    cpu = ext.CPUInfer(config)
    # The pool pins its workers. Only the new TaskQueue thread inherits the mask.
    new_threads = [int(t.name) for t in set(tasks.iterdir()) - existing]
    for tid in new_threads:
        if os.sched_getaffinity(tid) == set(cpus):
            os.sched_setaffinity(tid, {queue})
    os.sched_setaffinity(0, {caller})
    pins = [sorted(os.sched_getaffinity(tid)) for tid in new_threads]
    if sorted(pins) != [[i] for i in sorted(workers + [queue])]:
        raise RuntimeError(f"Unexpected CPUInfer placement {pins}")
    return cpu


def route(ids, case, offset):
    ids.fill(-1)
    if case in ("hot1", "rotate1"):
        ids[0, 0] = 0 if case == "hot1" else offset % EXPERTS
        return 1
    if case == "nine":
        ids[:9, 0] = (np.arange(9) + offset * 9) % EXPERTS
        return 12
    if case == "top6":
        ids[0] = (np.arange(TOP_K) + offset * TOP_K) % EXPERTS
        return 1
    if case == "repeat2":
        ids[:2, 0] = offset % EXPERTS
        return 2
    if case == "mixed":
        for j, length in enumerate((1, 2, 3, 4, 5, 6, 7, 12)):
            for i in range(length):
                row = (i + 3 * j) % 12
                slot = np.flatnonzero(ids[row] < 0)[0]
                ids[row, slot] = (j + offset) % EXPERTS
        return 12
    if case == "empty":
        return 12
    raise ValueError(case)


def benchmark(args):
    ext = load_kernel(args.kernel)
    rng = np.random.default_rng(9575)
    size = HIDDEN * INTERMEDIATE
    # Gate/up and down have two FP4 weights per byte and one exponent per 32 weights.
    fields = [
        rng.integers(low, high, size=(EXPERTS, n), dtype=np.uint8)
        for low, high, n in ((0, 256, size), (0, 256, size // 2),
                             (117, 122, size // 16), (117, 122, size // 32))
    ]
    ptrs = [[expert.ctypes.data for expert in field] for field in fields]
    bits = rng.standard_normal((12, HIDDEN), dtype=np.float32).view(np.uint32)
    inputs = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    scores = rng.uniform(.03, .38, (12, TOP_K)).astype(np.float32)
    cpu = make_pool(ext, args.cpus, args.node)
    model = ext.moe.NZMOE(cpu.backend_, 0, HIDDEN, INTERMEDIATE, TOP_K, 12, ptrs)
    count = np.array([1], np.int32)
    ids = np.full((12, TOP_K), -1, np.int64)
    out = np.empty_like(inputs)
    task = model.forward_task(count.ctypes.data, TOP_K, ids.ctypes.data, scores.ctypes.data,
                              inputs.ctypes.data, out.ctypes.data, False)
    submit, sync = cpu.submit, cpu.sync

    def invoke():
        submit(task)
        sync(0)

    checks = {}
    for case in CASES + ("mixed", "empty"):
        for offset in range(3):
            count[0] = route(ids, case, offset)
            out.fill(0x7FC0)
            invoke()
            result = out[:count[0]].copy()
            inactive = (ids[:count[0]] < 0).all(axis=1)
            if np.any((result & 0x7F80) == 0x7F80) or np.any(result[inactive]):
                raise ValueError(f"Invalid output for {case} offset {offset}")
            if case != "empty" and not np.any(result):
                raise ValueError(f"Unexpected zero output for {case}")
            checks[f"{case}_{offset}"] = result

    if args.save_reference:
        with args.save_reference.open("xb") as f:
            np.savez(f, **checks)
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as golden:
            for name, result in checks.items():
                np.testing.assert_array_equal(result, golden[name], err_msg=name)
        print("Bitwise match:", sum(a.size for a in checks.values()), "BF16 values")

    digest = hashlib.sha256(b"".join(a.tobytes() for a in checks.values())).hexdigest()
    print("Output SHA256:", digest)
    timings = {}
    gc.disable()
    for case in CASES:
        values = []
        for i in range(-6, args.samples):
            count[0] = route(ids, case, i)
            start = time.perf_counter_ns()
            invoke()
            elapsed = time.perf_counter_ns() - start
            if i >= 0:
                values.append(elapsed / 1000)
        timings[case] = values
        print(case, "p50/p95/p99 (us)", np.round(np.percentile(values, [50, 95, 99]), 2))
    if args.output:
        report = dict(kernel=str(args.kernel.resolve()), cpus=args.cpus, node=args.node,
                      sha256=digest, samples_us=timings)
        with args.output.open("x") as f:
            json.dump(report, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path, help="Path to the built _kernels*.so")
    parser.add_argument("--node", required=True, type=int, help="NUMA node for the pool")
    parser.add_argument("--cpus", required=True, nargs=6, type=int,
                        help="Four worker CPUs followed by queue and caller CPUs")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--output", type=Path, help="Write raw timings to a new JSON file")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--save-reference", type=Path, help="Create baseline NPZ")
    reference.add_argument("--reference", type=Path, help="Require bitwise equality with baseline NPZ")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    cpus = set(args.cpus)
    if len(cpus) != 6 or not cpus <= os.sched_getaffinity(0):
        parser.error("Choose six distinct CPUs in the current affinity mask")
    node = Path(f"/sys/devices/system/node/node{args.node}")
    if not all((node / f"cpu{i}").exists() for i in cpus):
        parser.error("All six CPUs must belong to the requested NUMA node")
    siblings = {(node / f"cpu{i}/topology/thread_siblings_list").read_text() for i in cpus}
    if len(siblings) != 6:
        parser.error("Choose six distinct physical cores")
    os.sched_setaffinity(0, cpus)
    benchmark(args)


if __name__ == "__main__":
    main()
