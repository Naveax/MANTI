#pragma once
#include "../v70/batch.hpp"
#include "../v77/liveness.hpp"
#include "compact_program.hpp"
#include <memory>
namespace manti::dag80 {
using dag70::Q;using dag70::Builder;using dag70::Id;using dag70::Rows;
struct Program {std::vector<Instruction> code;std::vector<std::uint64_t> outputs;std::size_t inputs=0,slots=0;bool all_constants_native=true;};
enum class Mode {host_model,cuda};
struct Options {Mode mode=Mode::host_model;std::size_t buffer_budget=64u*1024u*1024u,max_rows=65536;};
struct Stats {
    std::size_t native_rows=0,gmp_rows=0,chunks=0,capacity_rows=0,payload_bytes=0;
    std::size_t workspace_creations=0,program_upload_bytes=0,input_upload_bytes=0,download_bytes=0;
};
struct Result {Rows outputs;Stats stats;};
bool gpu_available();
namespace detail {
class Workspace {
public:
    virtual ~Workspace()=default;
    virtual dag70::detail::NativeResult run(const Program&,const std::vector<I>&,const std::vector<unsigned char>&)=0;
};
#ifdef MANTI80_CUDA
std::unique_ptr<Workspace> make_gpu(const Program&,std::size_t);
#endif
}
class PersistentBatch {
    dag77::Workspace fallback_;Program program_;Options options_;
    std::size_t capacity_=0,payload_=0;std::unique_ptr<detail::Workspace> workspace_;
    bool failed_=false;
public:
    PersistentBatch(const Builder&,std::vector<Id>,Options={});
    PersistentBatch(const PersistentBatch&)=delete;PersistentBatch& operator=(const PersistentBatch&)=delete;
    const std::vector<Id>& inputs()const noexcept{return fallback_.plan().inputs();}
    std::size_t capacity_rows()const noexcept{return capacity_;}
    std::size_t scratch_slots()const noexcept{return program_.slots;}
    std::size_t instruction_count()const noexcept{return program_.code.size();}
    std::size_t planned_payload_bytes()const noexcept{return payload_;}
    Result evaluate(const Rows&);
};
}
