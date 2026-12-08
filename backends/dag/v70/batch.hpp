#pragma once
#include "native_program.hpp"
#include "../v66/exact_dag.hpp"
#include <cstdint>
namespace manti::dag70 {
using dag66::Q;using dag66::Builder;using dag66::Id;using dag66::Op;
using Rows=std::vector<std::vector<Q>>;
enum class Mode {gmp,host_model,cuda};
struct Options {Mode mode=Mode::gmp;std::size_t buffer_budget=64u*1024u*1024u;std::size_t max_rows=65536;};
struct Stats {std::size_t native_rows=0,gmp_rows=0,chunks=0,peak_payload_bytes=0,upload_bytes=0,download_bytes=0;};
struct Result {Rows outputs;Stats stats;};
struct Program {std::vector<Instruction> code;std::vector<std::uint64_t> outputs;std::size_t inputs=0;bool all_constants_native=true;};
bool gpu_available();
class Batch {
    Builder source_;std::vector<Id> outputs_,inputs_;Program program_;
public:
    Batch(const Builder& b,std::vector<Id> outputs);
    const std::vector<Id>& inputs()const noexcept{return inputs_;}
    const Program& program()const noexcept{return program_;}
    Result evaluate(const Rows& rows,Options options={})const;
};
namespace detail {
struct NativeResult {std::vector<I> values;std::vector<unsigned char> valid;};
std::size_t chunk_limit(const Program&,const Options&,std::size_t remaining);
NativeResult host_chunk(const Program&,const std::vector<I>&,const std::vector<unsigned char>&);
#ifdef MANTI70_CUDA
bool device_available();
NativeResult gpu_chunk(const Program&,const std::vector<I>&,const std::vector<unsigned char>&);
#endif
}
}
