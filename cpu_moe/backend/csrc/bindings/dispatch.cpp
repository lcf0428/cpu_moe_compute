// SPDX-License-Identifier: Apache-2.0
#include "policy/lrc.h"
#ifdef __linux__
#include "dispatch/dispatcher.h"
#endif

PYBIND11_MODULE(_dispatch, m) {
#ifdef __linux__
  m.attr("native_dispatch_api_version") = 1;
  m.attr("CPU_TOKEN_TILE") = kt_nz::kTokenTile;
  py::class_<GreedyCosts>(m, "GreedyCosts")
      .def("diagnostic_costs", [](const GreedyCosts& g) {
        return py::make_tuple(g.cpu_start, g.cpu_expert, g.cpu_tile, g.cpu_route, g.copy, g.npu_expert,
                              g.npu_tile, g.width, g.cpu_empty, g.npu_start, kt_nz::kTokenTile);
      })
      .def(py::init<Id, Id, Id, Id, Id, Id, Id, Id, std::vector<Id>, std::vector<Id>>(),
           py::arg("cpu_start"), py::arg("cpu_expert"), py::arg("cpu_tile"), py::arg("cpu_route"),
           py::arg("copy"), py::arg("npu_expert"), py::arg("npu_tile"), py::arg("width"),
           py::arg("cpu_empty"), py::arg("npu_start"));
  py::class_<NativePlan>(m, "NativePlan")
      .def_readonly("mapping", &NativePlan::mapping).def_readonly("loads", &NativePlan::loads)
      .def_readonly("cpu_ids", &NativePlan::ids).def_readonly("cpu_weights", &NativePlan::weights);
  py::class_<NativeHostPlanner, std::shared_ptr<NativeHostPlanner>>(m, "NativeHostPlanner")
      .def(py::init<Id, Id, Id, Id, Id, Id, Policy*, std::vector<double>, Id, Id>(),
           py::arg("experts"), py::arg("slots"), py::arg("layer"), py::arg("numerator"),
           py::arg("denominator"), py::arg("max_transfers"),
           py::arg("lrc"), py::arg("scores"), py::arg("npu_fixed_cost") = 0,
           py::arg("cpu_extra_cost") = -1, py::keep_alive<1, 8>())
      .def("configure_greedy", &NativeHostPlanner::configure_greedy)
      .def("plan", &NativeHostPlanner::plan)
      .def("plan_prefetch", &NativeHostPlanner::plan_prefetch)
      .def("prepare_prefetch", &NativeHostPlanner::prepare_prefetch)
      .def("prepare", &NativeHostPlanner::prepare, py::arg("ids"), py::arg("weights"), py::arg("mapping"),
           py::arg("tokens"), py::arg("topk"), py::arg("id_size"), py::arg("map_size"),
           py::arg("substitution") = py::none());
  m.attr("NATIVE_CPU_MAX_CHANNELS") = NativeCpuDispatcher::kMaxChannels;
  py::class_<ReplayRecord>(m, "ReplayRecord")
      .def_readonly("substituted_counts", &ReplayRecord::substituted)
      .def("values", [](const ReplayRecord& r) {
        return py::make_tuple(r.task, r.layer, r.rows, r.active, r.routes, r.hits, r.copied, r.evicted,
                              r.bytes, r.limit, r.planner_ns, r.graph, r.ticks, r.missing, r.cpu, r.groups);
      });
  py::class_<ResidentSubstitution, std::shared_ptr<ResidentSubstitution>>(m, "ResidentSubstitution")
      .def(py::init<Id, Id, Id, double, uintptr_t, uintptr_t, uintptr_t>())
      .def("apply", &ResidentSubstitution::apply);
  py::class_<NativeCpuDispatcher>(m, "NativeCpuDispatcher")
      .def(py::init<py::object, uintptr_t, uintptr_t, int, int>())
      .def("configure_dma", &NativeCpuDispatcher::configure_dma)
      .def("add_dma_layer", &NativeCpuDispatcher::add_dma_layer)
      .def("bind_dma_channel", &NativeCpuDispatcher::bind_dma_channel)
      .def("bind_substitution", &NativeCpuDispatcher::bind_substitution)
      .def("bind_probe", &NativeCpuDispatcher::bind_probe)
      .def("drain_replay", &NativeCpuDispatcher::drain_replay)
      .def("drain_dma", &NativeCpuDispatcher::drain_dma)
      .def("dma_stats", &NativeCpuDispatcher::dma_stats)
      .def("set_dma_capture", &NativeCpuDispatcher::set_dma_capture, py::call_guard<py::gil_scoped_release>())
      .def("dma_timings", &NativeCpuDispatcher::dma_timings)
      .def("add", &NativeCpuDispatcher::add, py::arg("flag"), py::arg("cpu"), py::arg("task"),
           py::arg("ids"), py::arg("weights"), py::arg("mapping"), py::arg("ready"), py::arg("weight_ready"),
           py::arg("tokens"), py::arg("topk"), py::arg("layer"), py::arg("id_size"), py::arg("map_size"),
           py::arg("planner"), py::arg("active_rows") = 0)
      .def("demand_stats", &NativeCpuDispatcher::demand_stats)
      .def("add_prefetch", &NativeCpuDispatcher::add_prefetch)
      .def("add_prefetch_after", &NativeCpuDispatcher::add_prefetch_after)
      .def("add_prefetch_for_generation", &NativeCpuDispatcher::add_prefetch_for_generation)
      .def("prefetch_stats", &NativeCpuDispatcher::prefetch_stats)
      .def("stats", &NativeCpuDispatcher::stats)
      .def("close", &NativeCpuDispatcher::close, py::call_guard<py::gil_scoped_release>());
#endif
  m.attr("api_version") = 3;
  py::class_<Policy>(m, "Policy")
      .def(py::init<Id, Id, Id, double, double, double, double, double, bool>())
      .def("add_layer", &Policy::add_layer)
      .def("num_layers", &Policy::num_layers)
      .def("step", &Policy::step)
      .def("observe", &Policy::observe)
      .def("observe_global", &Policy::observe_global)
      .def("choose", &Policy::choose)
      .def("hotness", &Policy::hotness)
      .def("hotness_array", &Policy::hotness_array)
      .def("seed", &Policy::seed)
      .def("snapshot", &Policy::snapshot);
}
