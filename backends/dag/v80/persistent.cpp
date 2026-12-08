#include "persistent.hpp"
namespace manti::dag80 {
namespace {
constexpr auto limit=std::numeric_limits<std::size_t>::max();
std::size_t add(std::size_t a,std::size_t b){if(a>limit-b)throw std::range_error("buffer size");return a+b;}
std::size_t mul(std::size_t a,std::size_t b){if(b&&a>limit/b)throw std::range_error("buffer size");return a*b;}
std::size_t program_bytes(const Program& p){return add(mul(p.code.size(),sizeof(Instruction)),mul(p.outputs.size(),sizeof(std::uint64_t)));}
std::size_t row_bytes(const Program& p){return add(mul(add(add(p.inputs,p.slots),p.outputs.size()),sizeof(I)),1);}
Q rational(I v){
    auto mag=v<0?std::uint64_t(0)-static_cast<std::uint64_t>(v):static_cast<std::uint64_t>(v);
    mpz_class z;mpz_import(z.get_mpz_t(),1,-1,sizeof(mag),0,0,&mag);if(v<0)z=-z;return Q(z);
}
bool native(const Q& q,I& out){
    auto z=mpq_numref(q.get_mpq_t());
    if(mpz_cmp_ui(mpq_denref(q.get_mpq_t()),1)!=0||mpz_sizeinbase(z,2)>64)return false;
    std::uint64_t mag=0;std::size_t count=0;mpz_export(&mag,&count,-1,sizeof(mag),0,0,z);
    constexpr auto sign=std::uint64_t(1)<<63;bool neg=mpz_sgn(z)<0;
    if(mag>sign||(!neg&&mag==sign))return false;
    out=neg?(mag==sign?INT64_MIN:-static_cast<I>(mag)):static_cast<I>(mag);return true;
}
Program compile(const dag77::Plan& plan){
    Program p;p.inputs=plan.inputs().size();p.slots=plan.stats().slots;
    for(auto s:plan.output_slots())p.outputs.push_back(s);
    for(const auto& n:plan.instructions()){
        Instruction ins{};ins.dst=n.dst;ins.a=n.a;ins.b=n.b;
        switch(n.op){
        case dag66::Op::input:ins.op=Code::input;break;
        case dag66::Op::constant:ins.op=Code::constant;if(!native(n.value,ins.value))p.all_constants_native=false;break;
        case dag66::Op::add:ins.op=Code::add;break;
        case dag66::Op::sub:ins.op=Code::sub;break;
        case dag66::Op::mul:ins.op=Code::mul;break;
        case dag66::Op::div:ins.op=Code::div;break;
        }
        p.code.push_back(ins);
    }return p;
}
class HostWorkspace final:public detail::Workspace {
    std::vector<I> scratch_;
public:
    HostWorkspace(const Program& p,std::size_t capacity):scratch_(mul(p.slots,capacity)){}
    dag70::detail::NativeResult run(const Program& p,const std::vector<I>& input,const std::vector<unsigned char>& flags)override{
        auto n=flags.size();dag70::detail::NativeResult out;out.valid=flags;out.values.resize(mul(n,p.outputs.size()));
        for(std::size_t i=0;i<n;++i)if(out.valid[i])out.valid[i]=dag80::evaluate_row(p.code.data(),p.code.size(),input.data(),p.outputs.data(),p.outputs.size(),n,i,scratch_.data(),out.values.data());
        return out;
    }
};
}
bool gpu_available(){return dag70::gpu_available();}
PersistentBatch::PersistentBatch(const Builder& b,std::vector<Id> outputs,Options o):fallback_(b,outputs),program_(compile(fallback_.plan())),options_(o){
    if(o.mode!=Mode::host_model&&o.mode!=Mode::cuda)throw std::invalid_argument("mode");
    if(!o.max_rows)throw std::invalid_argument("max rows");
    if(o.mode==Mode::cuda&&!gpu_available())throw std::runtime_error("CUDA unavailable");
    if(program_.all_constants_native){
        auto fixed=program_bytes(program_),per=row_bytes(program_);
        if(o.buffer_budget<fixed||o.buffer_budget-fixed<per)throw std::range_error("native buffer budget");
        capacity_=std::min(o.max_rows,(o.buffer_budget-fixed)/per);
        payload_=add(fixed,mul(per,capacity_));
    }
}
Result PersistentBatch::evaluate(const Rows& rows){
    if(failed_)throw std::logic_error("workspace failed; construct new session");
    for(const auto& r:rows)if(r.size()!=inputs().size())throw std::invalid_argument("input count");
    Result out;out.outputs.resize(rows.size());out.stats.capacity_rows=capacity_;
    const auto& p=program_;
    auto replay=[&](std::size_t i){out.outputs[i]=fallback_.evaluate(rows[i]).outputs;++out.stats.gmp_rows;};
    if(!p.all_constants_native){for(std::size_t i=0;i<rows.size();++i)replay(i);return out;}
    for(std::size_t base=0;base<rows.size();){
        auto n=std::min(capacity_,rows.size()-base);std::vector<I> input(mul(n,p.inputs));std::vector<unsigned char> flags(n,1);bool any=false;
        for(std::size_t i=0;i<n;++i){
            for(std::size_t j=0;j<p.inputs;++j){auto q=dag66::canonical(rows[base+i][j]);if(!native(q,input[j*n+i]))flags[i]=0;}
            any|=flags[i]!=0;
        }
        if(!any){for(std::size_t i=0;i<n;++i)replay(base+i);base+=n;continue;}
        dag70::detail::NativeResult result;
        try{
            if(!workspace_){
                if(options_.mode==Mode::host_model)workspace_=std::make_unique<HostWorkspace>(p,capacity_);
#ifdef MANTI80_CUDA
                else workspace_=detail::make_gpu(p,capacity_);
#else
                else throw std::logic_error("CUDA not compiled");
#endif
                ++out.stats.workspace_creations;
                if(options_.mode==Mode::cuda)out.stats.program_upload_bytes=program_bytes(p);
            }
            result=workspace_->run(p,input,flags);
        }catch(...){failed_=true;throw;}
        ++out.stats.chunks;
        if(options_.mode==Mode::cuda){
            out.stats.input_upload_bytes=add(out.stats.input_upload_bytes,add(mul(input.size(),sizeof(I)),n));
            out.stats.download_bytes=add(out.stats.download_bytes,add(mul(result.values.size(),sizeof(I)),n));
        }
        for(std::size_t i=0;i<n;++i){
            if(!result.valid[i]){replay(base+i);continue;}
            auto& r=out.outputs[base+i];r.reserve(p.outputs.size());
            for(std::size_t j=0;j<p.outputs.size();++j)r.push_back(rational(result.values[j*n+i]));++out.stats.native_rows;
        }base+=n;
    }
    // Logical fixed-capacity payload; host model reserves scratch only, other host arrays are temporary.
    out.stats.payload_bytes=workspace_?payload_:0;return out;
}
}
