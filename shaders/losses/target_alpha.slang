// What a target's alpha says when alpha itself is not supervised: 1 learn the pixel, 0 ignore it,
// one half it is sky, to be left empty (engine/data/sky.py).
#pragma once

static const float SKY_WEIGHT = 1.0;

bool isLearned(float a) { return a > 0.75; }

float4 unlearnedGrad(float target_a, float rendered_a)
{
    bool sky = target_a > 0.25;
    return float4(0.0, 0.0, 0.0, sky && rendered_a > 0.0 ? SKY_WEIGHT : 0.0);
}

// d/da of weight * (1 - a)^2 / 2: what a photo shows is solid. Splats are drawn over black, so by its
// colour alone a black surface is as good as a hole.
float solidGrad(float rendered_a, float weight)
{
    return weight * (rendered_a - 1.0);
}
