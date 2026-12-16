# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Indirect-dispatch support probe and readback fallback.

slang-rhi implemented ``dispatchThreadgroups`` with an indirect buffer for Metal after
slangpy 0.43.1 was cut, so on Metal the call is a silent no-op there. The probe runs one
tiny indirect dispatch and checks the result: once the bundled slang-rhi supports it, the
native path comes back on its own. Where it does not, the fallback flushes the recorded
work, reads the dispatch arguments back and records a direct dispatch — correct at the
price of a queue sync per indirect dispatch.
"""

from __future__ import annotations

import numpy as np
import slangpy as spy

_PROBE_SOURCE = """
[shader("compute")]
[numthreads(64, 1, 1)]
void indirect_probe(uint3 dtid: SV_DispatchThreadID, RWStructuredBuffer<uint> output)
{
    if (dtid.x == 0u)
        output[0] = 0xA11CEu;
}
"""

_support: dict[int, bool] = {}


def indirect_supported(runtime) -> bool:
    """Whether indirect compute dispatches actually execute (probed once per device).

    ``runtime`` is the owning ``GpuRuntime``: submissions and waits go through it so
    the queue lock ordering holds here like everywhere else.
    """
    device = runtime.device
    key = id(device)
    if key in _support:
        return _support[key]
    ok = False
    try:
        import tempfile
        from pathlib import Path

        # ``load_module_from_source`` misses slangpy's include paths; a temp file goes
        # through the same ``load_program`` path the engine's own shaders use.
        with tempfile.TemporaryDirectory(prefix="indirect_probe") as tmp:
            probe_path = Path(tmp) / "indirect_probe.slang"
            probe_path.write_text(_PROBE_SOURCE)
            program = device.slang_session.load_program(str(probe_path), ["indirect_probe"])
        kernel = device.create_compute_kernel(program)
        pipeline = kernel.pipeline
        usage = (spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
                 | spy.BufferUsage.indirect_argument)
        args = device.create_buffer(size=12, usage=usage,
                                    memory_type=spy.MemoryType.device_local)
        args.copy_from_numpy(np.array([1, 1, 1], dtype=np.uint32))
        out = device.create_buffer(size=64 * 4, usage=usage,
                                   memory_type=spy.MemoryType.device_local)
        out.copy_from_numpy(np.zeros(64, dtype=np.uint32))
        runtime.wait_for_idle()
        batch = runtime.command_batch("indirect_probe")
        pass_enc = batch.encoder.begin_compute_pass()
        shader_obj = pass_enc.bind_pipeline(pipeline)
        cursor = spy.ShaderCursor(shader_obj).find_entry_point(0)
        cursor.write({"output": out})
        pass_enc.dispatch_compute_indirect(spy.BufferOffsetPair(args, 0))
        pass_enc.end()
        runtime.wait_for_submit(runtime.submit(batch))
        ok = bool(out.to_numpy().view(np.uint32)[0] == 0xA11CE)
    except Exception:  # noqa: BLE001 - a broken driver answers "no" as well
        ok = False
    _support[key] = ok
    return ok


def read_dispatch_args(args_buf, offset: int = 0) -> tuple[int, int, int]:
    """The (x, y, z) group counts at ``offset`` in ``args_buf``, read back synchronously."""
    storage = getattr(args_buf, "storage", args_buf)
    raw = storage.to_numpy().view(np.uint32).reshape(-1)
    base = offset // 4
    x, y, z = (int(v) for v in raw[base:base + 3])
    return max(x, 0), max(y, 0), max(z, 0)
