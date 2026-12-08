#include "hybrid.hpp"
#include <chrono>
#include <future>
namespace manti::hybrid65 {
#ifdef MANTI65_CUDA
namespace detail {bool device_available();std::vector<Point> gpu_range(const Grid&,I,std::size_t,std::size_t);}
#endif
bool gpu_available(){
#ifdef MANTI65_CUDA
    return detail::device_available();
#else
    return false;
#endif
}
namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct Chunk {std::vector<Point> force;double ms=0;};
}
Result compute(const std::vector<Point>& p,I r,unsigned share,unsigned threads,bool adaptive){
    if(share>1000||!threads||threads>64)throw std::invalid_argument("hybrid options");
    auto start=Clock::now();auto g=cuda60::build_grid(p,r);Result out;out.work=partition(g,share);out.next_gpu_permille=share;
    if(share&&!gpu_available())throw std::runtime_error("GPU route unavailable");
    out.prepare_ms=elapsed(start);Chunk cpu,gpu;
    auto cpu_work=[&]{auto t=Clock::now();auto f=host_range(g,r,0,out.work.cpu_count,threads);return Chunk{std::move(f),elapsed(t)};};
#ifdef MANTI65_CUDA
    auto gpu_work=[&]{auto t=Clock::now();auto f=detail::gpu_range(g,r,out.work.cpu_count,g.entries.size());return Chunk{std::move(f),elapsed(t)};};
    if(out.work.cpu_count&&out.work.gpu_count){
        // CPU executes on another host thread; CUDA stays on the calling thread/current device.
        // future destructor waits if GPU throws. No partial output is returned.
        auto pending=std::async(std::launch::async,cpu_work);gpu=gpu_work();cpu=pending.get();
    }else if(out.work.gpu_count)gpu=gpu_work();else cpu=cpu_work();
#else
    cpu=cpu_work();
#endif
    out.cpu_ms=cpu.ms;out.gpu_ms=gpu.ms;out.forces=merge(g,out.work,cpu.force,gpu.force);
    if(adaptive&&out.work.cpu_count&&out.work.gpu_count)out.next_gpu_permille=adjust(share,cpu.ms,gpu.ms);
    out.total_ms=elapsed(start);return out;
}
}
