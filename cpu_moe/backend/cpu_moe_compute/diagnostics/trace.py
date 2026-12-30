# SPDX-License-Identifier: Apache-2.0
"""Collect CPU task, DMA and device traces for a single native dispatcher."""

import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path

from cpu_moe_compute import _kernels

_LOG = logging.getLogger(__name__)
_FIELDS = ("task_id layer rows active_rows routes resident_hits transfer_experts evicted_experts "
           "transfer_bytes limit planner_ns graph ticks missing_counts cpu_counts physical_counts").split()
_DMA = ("channel task_id layer prefetch experts cpp_enqueue_ns cpp_dequeue_ns first_copy_call_enter_ns "
        "expert_fields_return_ns mapping_return_ns ready_record_return_ns native_tid dequeue_cpu_ns return_cpu_ns").split()


class DispatchTrace:
    def __init__(self, engine, directory, config=None, plan=None, runtime=None):
        self.engine = engine
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.thread = None
        self.error = None
        if config is not None:
            self.directory = Path(tempfile.mkdtemp(prefix=f"{config.balance_mode}-{os.getpid()}-", dir=self.directory))
            _LOG.info("CPU MoE stats directory: %s", self.directory)
            self.layers = runtime.layers
            self.metadata = dict(mode=config.balance_mode, threads=config.cpuinfer_threads, slots=plan.num_slots,
                                 top_k=runtime.layers[0].backend.config.top_k, tick_ns=1, pid=os.getpid())
            if config.balance_mode == "legacy":
                costs = next(iter(runtime.costs.values()))
                self.metadata["legacy_ns"] = [costs.first_route_ns, costs.extra_route_ns, costs.copy_expert_ns]
            self._save()
            self.stop = threading.Event()
            self.dropped = {"layers": 0, "dma": 0}
            self.thread = threading.Thread(target=self._run, name="cpu_moe_stats", daemon=True)
        self.previous_lifecycle = _kernels.lifecycle_enabled()
        self.owns_compute_trace = _kernels.start_compute_trace(str(self.directory / f"cpu_compute_{os.getpid()}.jsonl"))
        if config is not None and not self.owns_compute_trace:
            raise RuntimeError("Cannot start CPU MoE stats. Check directory permissions and existing CPU tracing")
        self.clock = {"reference_mono_ns": time.monotonic_ns(), "wall_ns": time.time_ns()}
        self.engine.set_dma_capture(True)
        # Detailed lifecycle marks contend on the writer lock in the poller.
        # Task IDs still propagate from the dispatcher to the existing CPU span.
        _kernels.set_lifecycle_enabled(config is None)
        if self.thread:
            self.thread.start()

    def _save(self):
        path = self.directory / "run.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.metadata, indent=2))
        temp.replace(path)

    def set_costs(self, costs):
        self.metadata["greedy_ns"] = costs
        self._save()

    def _dma(self, records):
        path = self.directory / f"cpu_native_dma_submit_{os.getpid()}.jsonl"
        with path.open("a") as output:
            for record in records:
                record["event"] = "cpu_moe.native_dma_submit" if "channel" in record else "cpu_moe.native_dma_flush"
                record["pid"] = os.getpid()
                record.update(self.clock)
                output.write(json.dumps(record, separators=(",", ":")) + "\n")

    def _drain(self):
        rows, dropped = self.engine.drain_replay()
        self.dropped["layers"] += dropped
        if rows:
            with (self.directory / "layers.jsonl").open("a") as output:
                for row in rows:
                    record = dict(zip(_FIELDS, row.values(), strict=True))
                    if substituted := row.substituted_counts:
                        record["substituted_counts"] = substituted
                    output.write(json.dumps(record, separators=(",", ":")) + "\n")
        dma, dropped = self.engine.drain_dma()
        self.dropped["dma"] += dropped
        if dma:
            self._dma(dict(zip(_DMA, row, strict=True)) for row in dma)

    def _run(self):
        try:
            while not self.stop.wait(0.5):
                self._drain()
        except Exception as exc:
            self.error = str(exc)
            _LOG.exception("CPU MoE stats writer stopped")

    def close(self):
        if self.thread:
            self.stop.set()
            self.thread.join()
        _kernels.set_lifecycle_enabled(self.previous_lifecycle)
        if self.owns_compute_trace:
            _kernels.stop_compute_trace()
        self.engine.set_dma_capture(False)
        if self.thread:
            self._drain()
            self.metadata.update(closed=True, dropped=self.dropped, layers=len(self.layers), error=self.error)
            self._save()
        self._dma(self.engine.dma_timings())
