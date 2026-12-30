# SPDX-License-Identifier: Apache-2.0
"""Ascend 950PR device clock. Captured markers run on every graph replay."""

import ctypes

import torch

from cpu_moe_compute.transfer.mapped_combine import _runtime


class DeviceProbe:
    def __init__(self, device):
        self.device = torch.zeros((9, 16), dtype=torch.int64, device=device)
        self.index = self.device.device.index
        if "950" not in torch.npu.get_device_name(self.index):
            raise RuntimeError("CPU MoE stats require Ascend 950 SYS_CNT at 1 GHz")
        lib = _runtime(self.index).library
        self._mark = lib.CpuMoeTimestampOnCurrentStream
        self._mark.argtypes = (ctypes.c_void_p, ctypes.c_uint8)
        self._mark.restype = ctypes.c_int
        self._dma_mark = ctypes.cast(lib.LaunchCpuMoeTimestamp, ctypes.c_void_p).value

    def mark(self, point):
        if self._mark(self.device.data_ptr() + 128 * point, self.index):
            raise RuntimeError("Could not enqueue CPU MoE timestamp")

    def bind(self, engine, channel):
        # Different graph sizes have independent replay sequences and pinned snapshots.
        host = torch.empty_like(self.device, device="cpu", pin_memory=True)
        engine.bind_probe(channel, self.device.data_ptr(), host.data_ptr(), self._dma_mark)
        return host
