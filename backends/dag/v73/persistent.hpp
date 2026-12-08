#pragma once
#include "../v70/batch.hpp"
#include <memory>
namespace manti::dag73 {
using dag70::Q;using dag70::I;using dag70::Builder;using dag70::Id;using dag70::Rows;using dag70::Program;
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
#ifdef MANTI73_CUDA
std::unique_ptr<Workspace> make_gpu(const Program&,std::size_t);
#endif
}
class PersistentBatch {
    Builder source_;std::vector<Id> outputs_;dag70::Batch batch_;Options options_;
    std::size_t capacity_=0,payload_=0;std::unique_ptr<detail::Workspace> workspace_;
    bool failed_=false;
public:
    PersistentBatch(const Builder&,std::vector<Id>,Options={});
    PersistentBatch(const PersistentBatch&)=delete;PersistentBatch& operator=(const PersistentBatch&)=delete;
    const std::vector<Id>& inputs()const noexcept{return batch_.inputs();}
    std::size_t capacity_rows()const noexcept{return capacity_;}
    Result evaluate(const Rows&);
};
}
