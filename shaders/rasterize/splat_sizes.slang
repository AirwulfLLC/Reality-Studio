// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

// The largest log scale of evenly spaced live splats: a small sample the viewer takes the median
// of, so "hide big splats" can be relative to the model's own typical size.

#include "../primitives/gaussian/types.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void sampleSplatSizes(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    RWStructuredBuffer<float> sizes,                   // [samples]
    uniform uint samples,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= samples) return;
    uint live = min(num_gaussians_counter[0], max_splats);
    if (i >= live) {
        sizes[i] = asfloat(0x7FC00000u);  // NaN: no splat here.
        return;
    }
    uint gid = min(live - 1u, uint(float(i) * (float(live) / float(min(samples, live)))));
    float3 s = gaussians[gid].log_scale;
    sizes[i] = max(s.x, max(s.y, s.z));
}
