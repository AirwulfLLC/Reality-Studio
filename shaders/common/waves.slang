// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#ifndef TRAINER_WAVES_SLANG
#define TRAINER_WAVES_SLANG

// Lanes per wave. NVIDIA, AMD and Apple report it truly. Others compile with WAVE_LANES_COUNTED and
// count them: Intel's Vulkan driver reports 32 while running 16. Call initWaveLanes first thing in the
// entry point, where every lane is active.
#ifdef WAVE_LANES_COUNTED
static uint s_wave_lanes;
void initWaveLanes() { s_wave_lanes = WaveActiveCountBits(true); }
uint waveLanes() { return s_wave_lanes; }
#else
void initWaveLanes() {}
uint waveLanes() { return WaveGetLaneCount(); }
#endif

#endif // TRAINER_WAVES_SLANG
