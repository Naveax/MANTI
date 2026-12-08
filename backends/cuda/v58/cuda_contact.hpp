#pragma once
#include "exact_contact.hpp"
namespace manti::cuda58 {
// Explicit synchronous GPU call. Returns exact native integer forces, no scaling/stiffness.
// Nonempty input requires a compatible CUDA device; errors throw, never silently fall back.
std::vector<Point> gpu_force(const std::vector<Point>& points,I radius);
bool gpu_available();
}
