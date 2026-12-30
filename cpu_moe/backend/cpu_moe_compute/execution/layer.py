# SPDX-License-Identifier: Apache-2.0
import torch

from cpu_moe_compute.execution.expert_backend import (
    CpuExpertBackend,
    CpuExpertConfig,
)
from cpu_moe_compute.policy.calibration import calibrated_layer_costs
from cpu_moe_compute.policy.cost_model import planner_cost_units


class GraphTransferContext:
    def __init__(self, transfer):
        from cpu_moe_compute.transfer.ready_event import NativeReadyEvent

        self.transfer = transfer
        self.mapping = torch.empty_like(transfer.log2phy, device="cpu", pin_memory=True)
        self.ready = NativeReadyEvent()

    def stage(self, stream):
        self.ready.reset(stream)
        self.mapping.copy_(self.transfer.log2phy, non_blocking=True)


class CpuExpertExecution:
    greedy = False
    probe = None

    def __init__(self, runtime, layer_idx, plan, mapping, top_k, hidden_size, intermediate_size):
        from cpu_moe_compute._dispatch import NativeHostPlanner
        from cpu_moe_compute.execution.nz_experts import NZWeights

        affinity = runtime.affinity
        config = runtime.config
        self.native_dma_cpu = affinity.dma_cpu
        self.layer_idx = layer_idx
        self.stream = runtime.stream
        self.plan = plan
        self.log2phy = mapping
        self.prefetch = None
        params = CpuExpertConfig(
            layer_idx=layer_idx,
            num_experts=plan.num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            cpuinfer_threads=sum(map(len, affinity.compute_cpus)),
            threadpool_count=1,
            max_num_tokens=config.max_num_tokens,
            numa_nodes=affinity.numa_nodes,
            compute_cpus=affinity.compute_cpus,
            poll_cpu=affinity.poll_cpu,
            completion_cpu=affinity.completion_cpu,
        )
        self.backend = CpuExpertBackend(params, native_weights=NZWeights(*self.plan.nz_fields))
        self.backend._host_transfer = self
        if getattr(config, "stats_dir", None):
            from cpu_moe_compute.diagnostics.replay import DeviceProbe

            self.probe = DeviceProbe(mapping.device)
        # Standalone callers predating balance_mode may still set a transfer cap.
        mode = getattr(config, "balance_mode", "legacy")
        self.greedy = mode == "greedy"
        if self.greedy:
            # The first warmup forward supplies the actual NPU quantization path.
            self.native_planner = None
            return
        limit = getattr(config, "balance_max_transfers", plan.num_slots)
        if mode == "cpu_only" or (limit == 0 and not config.lrc_enabled):
            # Fixed residency needs neither calibration nor a transfer cost model.
            self.native_planner = NativeHostPlanner(
                plan.num_experts, plan.num_slots, 0, 0, 1, 0, None, [0.0] * plan.num_experts
            )
            return
        measured = calibrated_layer_costs(runtime.costs, self.backend, plan, self.stream, mapping.device)
        first, extra, copy, fixed = planner_cost_units(config, measured)
        self.native_planner = NativeHostPlanner(
            plan.num_experts,
            plan.num_slots,
            0,  # Each planner owns a single layer of optional LRC history.
            first,
            first + copy,
            limit,
            runtime.new_policy(plan.num_experts),
            [0.0] * plan.num_experts,
            fixed,
            extra,
        )

    def install_greedy(self, costs):
        from cpu_moe_compute._dispatch import NativeHostPlanner

        if self.native_planner is not None:
            raise RuntimeError("Cannot replace a registered CPU MoE planner")
        experts = self.plan.num_experts
        slots = self.plan.num_slots
        planner = NativeHostPlanner(experts, slots, 0, 0, 1, slots if costs is not None else 0, None, [0.0] * experts)
        if costs is not None:
            planner.configure_greedy(costs)
        self.native_planner = planner

    def context(self):
        return GraphTransferContext(self)

    def prepare(self, x, ids, weights, *, substitution=None):
        if substitution is not None:
            scores, observed, _ = substitution
            if scores.shape != (ids.size(0), self.log2phy.numel()) or observed.numel() != 1:
                raise ValueError("Expected [tokens, experts] routing scores and one observation count")
        if self.greedy and self.native_planner is None:
            raise RuntimeError("Call calibrate_greedy before submitting CPU MoE work")
        if self.probe:
            self.probe.mark(0)
        valid = (ids >= 0) & (ids < self.log2phy.numel()) & (weights != 0)
        task = self.backend.submit(
            layer_idx=self.layer_idx,
            hidden_states=x,
            topk_ids=torch.where(valid, ids, -1),
            topk_weights=weights,
            substitution=substitution,
        )
        if self.probe:
            self.probe.mark(1)
        task.wait_for_weights()
        if self.probe:
            self.probe.mark(2)
        if self.prefetch is not None:
            try:
                task.prefetch_ready = self.prefetch.submit(x, valid.any(dim=1))
            except BaseException:
                task.wait()
                raise
        logical = ids if substitution is None else task.effective_ids(ids.size(0))
        slots = self.log2phy[logical.long().clamp(0, self.log2phy.numel() - 1)]
        on_device = valid & (slots >= 0)
        # Match the physical group sizes modeled in GreedyCosts, including padding.
        physical = torch.where(on_device, slots, 0) if self.greedy else slots.clamp_min(0)
        physical, scores = physical.to(ids.dtype), torch.where(on_device, weights, 0)
        if self.probe:
            self.probe.mark(3)
        return physical, scores, task
