# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""One device, command recorder and kernel library for a whole alignment."""
from __future__ import annotations

from dataclasses import dataclass

import slangpy as spy

from engine.backend.compute.device import create_device
from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
from engine.backend.compute.kernels import KernelLibrary


@dataclass
class Gpu:
    device: spy.Device
    commands: CommandRecorder
    kernels: KernelLibrary

    @classmethod
    def create(cls, backend: str = "vulkan") -> "Gpu":
        device = create_device(backend)
        return cls(device, CommandRecorder(GpuRuntime(device)), KernelLibrary(device))

    def close(self) -> None:
        self.device.close()
