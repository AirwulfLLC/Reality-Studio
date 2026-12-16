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


// slang's Metal target does not implement WavePrefixCountBits; this ballot-based form
// compiles everywhere a wave is at most 128 lanes (all shipping GPUs run 32 or 64).
uint wavePrefixCountBits(bool pred)
{
    uint lane = WaveGetLaneIndex();
    uint4 ballot = WaveActiveBallot(pred);
    uint count = 0u;
    for (uint word = 0u; word < 4u; ++word)
    {
        uint word_start = word * 32u;
        if (lane < word_start) break;
        uint bits = ballot[word];
        uint in_word = lane - word_start;
        if (in_word < 32u)
            bits &= (1u << in_word) - 1u;
        count += countbits(bits);
    }
    return count;
}

#endif // TRAINER_WAVES_SLANG
