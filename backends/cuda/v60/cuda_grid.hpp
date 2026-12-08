#pragma once
#include "spatial_grid.hpp"
namespace manti::cuda60 {
// Host-built spatial grid; one output per GPU thread. Explicit, synchronous one-shot API.
std::vector<Point> gpu_grid_force(const std::vector<Point>& points,I radius);
}
