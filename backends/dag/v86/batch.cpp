#include "batch.hpp"
#include "generated.hpp"
namespace manti::dag86 {
namespace {
using namespace generated82;
std::size_t add(std::size_t a,std::size_t b){if(a>std::numeric_limits<std::size_t>::max()-b)throw std::range_error("size");return a+b;}
std::size_t mul(std::size_t a,std::size_t b){if(b&&a>std::numeric_limits<std::size_t>::max()/b)throw std::range_error("size");return a*b;}
template<unsigned K> bool run(const I* in,std::size_t n,std::size_t i,I* out){return Kernel<K>::run(in,n,i,out);}
using Fn=bool(*)(const I*,std::size_t,std::size_t,I*);
struct Descriptor{std::size_t inputs,outputs;bool native_constants;Fn call;};
template<unsigned K> constexpr Descriptor desc(){return {Kernel<K>::inputs,Kernel<K>::outputs,Kernel<K>::native_constants,run<K>};}
constexpr Descriptor descriptors[]={desc<0>(),desc<1>(),desc<2>(),desc<3>(),desc<4>()};
static_assert(sizeof(descriptors)/sizeof(descriptors[0])==fixture_count,"fixture registration");
}
bool gpu_available(){return dag70::gpu_available();}
Batch::Batch(unsigned id,Options o):id_(id),fixture_(fixture(id)),fallback_(fixture_.graph,fixture_.outputs),options_(o){
    if(o.mode!=Mode::host_model&&o.mode!=Mode::cuda)throw std::invalid_argument("mode");
    if(!o.max_rows)throw std::invalid_argument("max rows");
    if(o.mode==Mode::cuda&&!gpu_available())throw std::runtime_error("CUDA unavailable");
    const auto& d=descriptors[id];if(d.inputs!=inputs().size()||d.outputs!=fixture_.outputs.size())throw std::logic_error("kernel shape");
    native_constants_=d.native_constants;
    if(native_constants_){
        auto per=add(mul(add(d.inputs,d.outputs),sizeof(I)),1);
        if(o.buffer_budget<per)throw std::range_error("payload budget");
        capacity_=std::min(o.max_rows,o.buffer_budget/per);
    }
}
Result Batch::evaluate(const Rows& rows){
    if(failed_)throw std::logic_error("retired GPU workspace");
    for(auto& r:rows)if(r.size()!=inputs().size())throw std::invalid_argument("input count");
    const auto& d=descriptors[id_];Result result;result.outputs.resize(rows.size());
    auto replay=[&](std::size_t i){fallback_.reset(rows[i]);result.outputs[i]=fallback_.outputs();++result.stats.gmp_rows;};
    if(!native_constants_){for(std::size_t i=0;i<rows.size();++i)replay(i);return result;}
    for(std::size_t base=0;base<rows.size();){
        auto n=std::min(capacity_,rows.size()-base);std::vector<I> in(mul(n,d.inputs));std::vector<unsigned char> flags(n,1);bool any=false;
        for(std::size_t i=0;i<n;++i){
            for(std::size_t k=0;k<d.inputs;++k){auto q=dag66::canonical(rows[base+i][k]);if(!dag69::native(q,in[k*n+i]))flags[i]=0;}
            any|=flags[i]!=0;
        }
        if(!any){for(std::size_t i=0;i<n;++i)replay(base+i);base+=n;continue;}
        detail::NativeResult out;
        if(options_.mode==Mode::host_model){
            out.valid=flags;out.values.resize(mul(n,d.outputs));
            for(std::size_t i=0;i<n;++i)if(out.valid[i])out.valid[i]=d.call(in.data(),n,i,out.values.data());
        }else{
#ifdef MANTI86_CUDA
            try{
                if(!workspace_){workspace_=detail::make_gpu(id_,d.inputs,d.outputs,capacity_,options_.block_threads);++result.stats.workspace_creations;}
                out=workspace_->run(in,flags);result.stats.block_threads=workspace_->block_threads();
            }catch(...){failed_=true;throw;}
            result.stats.allocated_bytes=mul(capacity_,add(mul(add(d.inputs,d.outputs),sizeof(I)),1));
#else
            throw std::logic_error("CUDA not compiled");
#endif
            result.stats.upload_bytes=add(result.stats.upload_bytes,add(mul(in.size(),sizeof(I)),n));
            result.stats.download_bytes=add(result.stats.download_bytes,add(mul(out.values.size(),sizeof(I)),n));
        }
        ++result.stats.chunks;result.stats.peak_payload_bytes=std::max(result.stats.peak_payload_bytes,add(mul(add(in.size(),out.values.size()),sizeof(I)),n));
        for(std::size_t i=0;i<n;++i){if(!out.valid[i]){replay(base+i);continue;}
            auto& row=result.outputs[base+i];row.reserve(d.outputs);for(std::size_t k=0;k<d.outputs;++k)row.push_back(dag69::rational(out.values[k*n+i]));++result.stats.native_rows;}
        base+=n;
    }if(workspace_)result.stats.allocated_bytes=mul(capacity_,add(mul(add(d.inputs,d.outputs),sizeof(I)),1));return result;
}
}
