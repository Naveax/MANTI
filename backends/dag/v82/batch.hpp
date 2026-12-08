#pragma once
#include "fixtures.hpp"
namespace manti::dag82 {
using dag70::I;using dag70::Rows;
enum class Mode {host_model,cuda};
struct Options {Mode mode=Mode::host_model;std::size_t buffer_budget=64u*1024u*1024u,max_rows=65536;};
struct Stats {std::size_t native_rows=0,gmp_rows=0,chunks=0,peak_payload_bytes=0,upload_bytes=0,download_bytes=0;};
struct Result {Rows outputs;Stats stats;};
bool gpu_available();
class Batch {
    unsigned id_;Fixture fixture_;dag66::Engine fallback_;Options options_;std::size_t capacity_=0;bool native_constants_=false;
public:
    explicit Batch(unsigned id,Options o={});
    const std::vector<Id>& inputs()const noexcept{return fallback_.inputs();}
    std::size_t capacity_rows()const noexcept{return capacity_;}
    Result evaluate(const Rows&);
};
namespace detail {
using NativeResult=dag70::detail::NativeResult;
#ifdef MANTI82_CUDA
NativeResult gpu_chunk(unsigned,std::size_t,std::size_t,const std::vector<I>&,const std::vector<unsigned char>&);
#endif
}
}
