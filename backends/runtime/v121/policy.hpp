#pragma once
#include "../v120/policy.hpp"
namespace manti::runtime121 {
// Advisory workload metadata, never trusted for arithmetic or correctness.
// Frozen research gate derived from V119/V120 observations. Unknown hints,
// short horizon or small/low-change workloads retain the exact baseline.
struct Workload{std::size_t particles=0,expected_dirty=0,horizon=0;};
inline bool admit(Workload w){
    if(w.expected_dirty>w.particles)throw std::invalid_argument("dirty hint exceeds size");
    return w.particles>=1024&&w.expected_dirty>=8&&w.horizon>=1000;
}
}
