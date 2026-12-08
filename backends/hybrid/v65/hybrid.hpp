#pragma once
#include "partition.hpp"
namespace manti::hybrid65 {
struct Result {
    std::vector<Point> forces;Partition work;
    double total_ms=0,prepare_ms=0,cpu_ms=0,gpu_ms=0;
    unsigned next_gpu_permille=0;
};
bool gpu_available();
// Explicit one-shot route. GPU share > 0 requires compiled CUDA and usable device.
// Adaptation recommends a share for the next call; caller decides whether to apply it.
Result compute(const std::vector<Point>& p,I r,unsigned gpu_permille,unsigned cpu_threads=1,bool adaptive=false);
}
