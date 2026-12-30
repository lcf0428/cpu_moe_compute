# CPU MoE microbenchmark

Run from the repository root on Linux with Python, NumPy and the CPU-only
`_kernels` extension. No model weights, NPU or vLLM server are needed.
Use a separate build directory for each revision. With pybind11, hwloc
and libnuma development files available, build the current revision with

```bash
build=$(mktemp -d)
cmake -S cpu_moe/backend -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)" -DCPU_MOE_BUILD_ASCEND=OFF
cmake --build "$build" --target _kernels --parallel 1
```

For a comparison, set `baseline` to the absolute path of the previous
revision's `_kernels*.so` built for the same Python interpreter. Choose
six available physical cores on one NUMA node. The first four run the
compute pool, the last two run the queue and the caller. Replace the
example node and CPU IDs below with your allocation.

```bash
bench=cpu_moe/tools/benchmark/cpu_moe_microbench.py
run_bench() {
    OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        python3 "$bench" --node 1 --cpus 80 81 82 83 84 85 "$@"
}
run_bench "$baseline" --save-reference "$build/base.npz" --output "$build/base.json"
run_bench "$build"/_kernels*.so --reference "$build/base.npz" --output "$build/new.json"
```

Omit both reference options to time a single build. Keep the NumPy version
fixed when comparing builds. Each process creates 16 synthetic NZ MXFP4
experts (about 287 MiB), with hidden size 5120, intermediate size 2304
and top-k 6. It checks 21 forward cases including empty and mixed routes.
With `--reference`, every BF16 output must match before timing begins.

Each case warms up six times and measures 64 calls by default. Use
`--samples` to change the count. Timings cover CPUInfer submit through
sync, including input quantization and reduction. The optional JSON file
contains raw microseconds. Use new filenames for each run.

| Case | Work per call |
| --- | --- |
| hot1 | One token on the same expert |
| rotate1 | One token on a rotating expert |
| top6 | One token routed to six distinct experts |
| nine | Nine distinct single-token experts across twelve rows |
| repeat2 | Two tokens sharing one expert |

For the reported four-thread comparison, each build ran three times in
rotating order. The median of 192 calls in `nine` on an EPYC 9575F fell
from 8098 to 2611 microseconds (3.10×). This measures CPU latency only.

## x86 kernel checks

On AVX-512 BF16 hardware, compare every scale and packed byte against
the original conversion and check FP32 outputs for token counts 1–6
and partial row tiles. Compile and link separately to keep the default
floating-point environment at executable startup.

```bash
g++ -std=c++20 -O3 -ffast-math -mavx512f -mavx512bw -mavx512vl -mavx512bf16 \
    -c cpu_moe/backend/tests/test_x86_nz.cpp -o "$build/verify.o"
g++ "$build/verify.o" -o "$build/verify"
"$build/verify"
```
