# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock, call

import pytest
import torch

from cpu_moe_compute._dispatch import GreedyCosts, NativeHostPlanner, ResidentSubstitution
from cpu_moe_compute.execution.layer import CpuExpertExecution


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_batch_veto_padding_and_reuse(dtype):
    mapping = torch.tensor([0, 1, 2, -1, -1, -1], dtype=dtype)
    scores = torch.tensor([[1.5, 1, 0.98, 1.02, 0, 0], [1.5, 0.98, 1, 1.01, 0, 0]])
    observed = torch.tensor([2], dtype=torch.int32)
    effective = torch.empty(2, 2, dtype=torch.long)
    rule = ResidentSubstitution(6, 2, 2, 0.04, scores.data_ptr(), observed.data_ptr(), effective.data_ptr())
    planner = NativeHostPlanner(6, 3, 0, 0, 1, 0, None, [0.0] * 6)
    weights = torch.tensor([[0.6, 0.4], [0.7, 0.3]])

    def check(routes, expected):
        ids = torch.tensor(routes)
        rule.apply(ids.data_ptr(), mapping.data_ptr(), 2, mapping.element_size())
        assert ids.tolist() == effective.tolist() == expected
        assert planner.prepare(ids.data_ptr(), weights.data_ptr(), mapping.data_ptr(), 2, 2, 8, mapping.element_size()) == []
        valid = effective >= 0
        assert torch.equal((ids >= 0) ^ (valid & (mapping[effective] >= 0)), valid)
        assert mapping.tolist() == [0, 1, 2, -1, -1, -1]

    routes = [[0, 3], [0, 3]]
    check(routes, [[0, 1], [0, 2]])
    scores[1, 3] = 1.04  # Exactly on the upper bound is confident.
    check(routes, routes)
    observed.fill_(1)
    check([routes[0], [-1, -1]], [[0, 1], [-1, -1]])
    observed.zero_()  # Prompt tail through a decode graph must remain exact.
    check(routes, routes)
    observed.fill_(2)
    scores[1] = torch.tensor([1.5, 0, 0, 1.01, 1, 0])
    check(routes, routes)  # No resident available on the second row.


def test_scarce_stand_ins_keep_column_and_expert_tie_order():
    mapping = torch.tensor([1, 0, -1, -1, -1, -1])
    scores = torch.tensor([[1, 1, 1.02, 1.02, 1.01, 0]])
    observed = torch.ones(1, dtype=torch.int32)
    ids = torch.tensor([[3, 2, 4]])
    effective = torch.empty_like(ids)
    rule = ResidentSubstitution(6, 3, 1, 0.04, scores.data_ptr(), observed.data_ptr(), effective.data_ptr())
    rule.apply(ids.data_ptr(), mapping.data_ptr(), 1, 8)
    assert effective.tolist() == [[3, 0, 1]]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("mode", ["legacy", "greedy"])
def test_protects_stand_ins_and_tracks_original_demand(dtype, mode):
    mapping = torch.tensor([0, 1, 2, -1, -1, -1, -1], dtype=dtype)
    scores = torch.zeros(2, 7)
    observed = torch.tensor([2], dtype=torch.int32)
    effective = torch.empty(2, 3, dtype=torch.long)
    rule = ResidentSubstitution(7, 3, 2, 0.04, scores.data_ptr(), observed.data_ptr(), effective.data_ptr())
    planner = NativeHostPlanner(7, 3, 0, 10, 15, 3, None, [0.0] * 7)
    if mode == "greedy":
        planner.configure_greedy(GreedyCosts(0, 10, 0, 0, 5, 1, 0, 2, [0, 0], [1, 1]))

    def step(routes, source, target, loads, expected):
        ids = torch.tensor(routes)
        weights = torch.ones_like(ids, dtype=torch.float32)
        scores.zero_()
        scores.scatter_(1, ids, 1.5)
        if source is not None:
            scores[:, source], scores[:, target] = 1.01, 1
        width = mapping.element_size()
        rule.apply(ids.data_ptr(), mapping.data_ptr(), len(ids), width)
        assert effective[:len(ids)].tolist() == ids.tolist() == expected
        assert planner.prepare(ids.data_ptr(), weights.data_ptr(), mapping.data_ptr(),
                               len(ids), 3, 8, width, rule) == loads
        on_device = mapping[effective[:len(ids)]] >= 0
        assert torch.equal(ids >= 0, ~on_device)
        assert torch.equal(weights != 0, ~on_device)
        return ids.tolist()

    # Protect 0 and stand-in 1. Only slot 2 can be replaced, leaving 4 on CPU.
    cpu = step([[0, 4, 5], [0, 3, 5]], 5, 1, [(2, 3)], [[0, 4, 1], [0, 3, 1]])
    assert cpu == [[-1, 4, -1], [-1, -1, -1]]
    # Original demand for 5 breaks the tie with 2. Stand-in 1 stayed cold.
    step([[0, 2, 5]], None, None, [(1, 5)], [[0, 2, 5]])
    assert mapping.tolist() == [0, -1, -1, 2, -1, 1, -1]
    # The newly loaded 5 can serve 4. All three slots are now protected.
    cpu = step([[0, 3, 4], [0, 3, 6]], 4, 5, [], [[0, 3, 5], [0, 3, 6]])
    assert cpu == [[-1, -1, -1], [-1, -1, 6]]


def test_legacy_stand_in_preserves_history_ties():
    mapping = torch.tensor([0, 1, -1, -1])
    scores = torch.tensor([[1.0, 0.0, 1.01, 0.0]])
    observed = torch.ones(1, dtype=torch.int32)
    ids = torch.tensor([[2]])
    weights = torch.ones(1, 1)
    effective = torch.empty_like(ids)
    rule = ResidentSubstitution(4, 1, 1, 0.04, scores.data_ptr(), observed.data_ptr(), effective.data_ptr())
    planner = NativeHostPlanner(4, 2, 0, 10, 15, 2, None, [0.5] * 4)
    rule.apply(ids.data_ptr(), mapping.data_ptr(), 1, 8)
    assert effective.item() == 0
    assert planner.prepare(ids.data_ptr(), weights.data_ptr(), mapping.data_ptr(), 1, 1, 8, 8, rule) == []
    # Adding then subtracting a floating-point hit would make 0 slightly hotter than 1.
    assert planner.plan([[3]], [[1.0]], mapping.tolist()).loads == [(0, 3)]


@pytest.mark.parametrize("greedy", [False, True])
@pytest.mark.parametrize("substitute", [False, True])
def test_remaps_effective_ids_without_changing_weights(greedy, substitute):
    execution = CpuExpertExecution.__new__(CpuExpertExecution)
    execution.greedy = greedy
    execution.native_planner = Mock()
    execution.prefetch = None
    execution.layer_idx = 0
    execution.log2phy = torch.tensor([0, 1, -1, -1])
    execution.backend = Mock()
    task = execution.backend.submit.return_value
    task.effective_ids.return_value = torch.tensor([[1, 3]])
    ids = torch.tensor([[2, 3]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4]])
    sub = torch.ones(1, 4), torch.ones(1, dtype=torch.int32), 0.04
    slots, scores, _ = execution.prepare(torch.zeros(1, 64), ids, weights, substitution=sub if substitute else None)
    if not substitute:
        assert task.method_calls == [call.wait_for_weights()]
        assert execution.backend.submit.call_args.kwargs["substitution"] is None
        assert not slots.any() and not scores.any()
        return
    assert slots.tolist() == [[1, 0]] and slots.dtype == ids.dtype
    torch.testing.assert_close(scores, torch.tensor([[0.6, 0.0]]))
    assert execution.backend.submit.call_args.kwargs["topk_ids"].tolist() == [[2, 3]]
    assert task.method_calls == [call.wait_for_weights(), call.effective_ids(1)]
