#pragma once
#include "../v82/fixtures.hpp"
#include <memory>
namespace manti::dag86 {
using dag82::fixture;using dag82::fixture_count;using dag82::Q;using dag82::Id;using dag82::Builder;
using dag70::I;using dag70::Rows;
enum class Mode {host_model,cuda};
struct Options {Mode mode=Mode::host_model;std::size_t buffer_budget=64u*1024u*1024u,max_rows=65536;unsigned block_threads=128;};
struct Stats {std::size_t native_rows=0,gmp_rows=0,chunks=0,peak_payload_bytes=0,upload_bytes=0,download_bytes=0,workspace_creations=0,allocated_bytes=0;unsigned block_threads=0;};
struct Result {Rows outputs;Stats stats;};
bool gpu_available();
namespace detail {
using NativeResult=dag70::detail::NativeResult;
class Workspace {public: virtual ~Workspace()=default;virtual unsigned block_threads()const noexcept=0;virtual NativeResult run(const std::vector<I>&,const std::vector<unsigned char>&)=0;};
#ifdef MANTI86_CUDA
std::unique_ptr<Workspace> make_gpu(unsigned,std::size_t,std::size_t,std::size_t,unsigned);
#endif
}
class Batch {
    unsigned id_;dag82::Fixture fixture_;dag66::Engine fallback_;Options options_;std::size_t capacity_=0;bool native_constants_=false,failed_=false;std::unique_ptr<detail::Workspace> workspace_;
public:
    explicit Batch(unsigned id,Options o={});
    Batch(const Batch&)=delete;Batch& operator=(const Batch&)=delete;
    const std::vector<Id>& inputs()const noexcept{return fallback_.inputs();}
    bool workspace_allocated()const noexcept{return bool(workspace_);}
    std::size_t capacity_rows()const noexcept{return capacity_;}
    Result evaluate(const Rows&);
};
}
