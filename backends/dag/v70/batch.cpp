#include "batch.hpp"
namespace manti::dag70 {
namespace {
constexpr auto limit=std::numeric_limits<std::size_t>::max();
std::size_t add(std::size_t a,std::size_t b){if(a>limit-b)throw std::range_error("buffer size");return a+b;}
std::size_t mul(std::size_t a,std::size_t b){if(b&&a>limit/b)throw std::range_error("buffer size");return a*b;}
std::size_t program_bytes(const Program& p){return add(mul(p.code.size(),sizeof(Instruction)),mul(p.outputs.size(),sizeof(std::uint64_t)));}
std::size_t row_bytes(const Program& p){return add(mul(add(add(p.inputs,p.code.size()),p.outputs.size()),sizeof(I)),1);}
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
}
bool gpu_available(){
#ifdef MANTI70_CUDA
    return detail::device_available();
#else
    return false;
#endif
}
Batch::Batch(const Builder& b,std::vector<Id> outputs):source_(b),outputs_(std::move(outputs)){
    dag66::Engine ref(source_,outputs_);inputs_=ref.inputs();const auto& nodes=source_.nodes();
    std::vector<unsigned char> active(nodes.size());std::vector<std::uint64_t> ids(nodes.size());
    for(auto i:outputs_)active[i]=1;
    for(Id i=nodes.size();i-->0;)if(active[i]&&nodes[i].op!=Op::input&&nodes[i].op!=Op::constant)active[nodes[i].a]=active[nodes[i].b]=1;
    std::size_t input=0;
    for(Id i=0;i<nodes.size();++i)if(active[i]){
        const auto& n=nodes[i];ids[i]=program_.code.size();Instruction p{};
        switch(n.op){
        case Op::input:p.op=Code::input;p.a=input++;break;
        case Op::constant:p.op=Code::constant;if(!native(n.value,p.value))program_.all_constants_native=false;break;
        case Op::add:p.op=Code::add;break;
        case Op::sub:p.op=Code::sub;break;
        case Op::mul:p.op=Code::mul;break;
        case Op::div:p.op=Code::div;break;
        }
        if(n.op!=Op::input&&n.op!=Op::constant){p.a=ids[n.a];p.b=ids[n.b];}
        program_.code.push_back(p);
    }
    program_.inputs=input;for(auto i:outputs_)program_.outputs.push_back(ids[i]);
}
namespace detail {
std::size_t chunk_limit(const Program& p,const Options& o,std::size_t remaining){
    if(!o.max_rows)throw std::invalid_argument("max rows");
    auto fixed=program_bytes(p),per=row_bytes(p);
    if(o.buffer_budget<fixed||o.buffer_budget-fixed<per)throw std::range_error("native buffer budget");
    return std::min({remaining,o.max_rows,(o.buffer_budget-fixed)/per});
}
NativeResult host_chunk(const Program& p,const std::vector<I>& input,const std::vector<unsigned char>& flags){
    auto n=flags.size();NativeResult out;out.valid=flags;out.values.resize(mul(n,p.outputs.size()));
    std::vector<I> scratch(mul(n,p.code.size()));
    for(std::size_t i=0;i<n;++i)if(out.valid[i])
        out.valid[i]=evaluate_row(p.code.data(),p.code.size(),input.data(),p.outputs.data(),p.outputs.size(),n,i,scratch.data(),out.values.data());
    return out;
}
}
Result Batch::evaluate(const Rows& rows,Options o)const{
    for(auto& row:rows)if(row.size()!=inputs_.size())throw std::invalid_argument("input count");
    if(o.mode!=Mode::gmp&&o.mode!=Mode::host_model&&o.mode!=Mode::cuda)throw std::invalid_argument("mode");
    if(o.mode==Mode::cuda&&!gpu_available())throw std::runtime_error("CUDA unavailable");
    Result out;out.outputs.resize(rows.size());dag66::Engine fallback(source_,outputs_);
    auto replay=[&](std::size_t i){fallback.reset(rows[i]);out.outputs[i]=fallback.outputs();++out.stats.gmp_rows;};
    if(o.mode==Mode::gmp||!program_.all_constants_native){for(std::size_t i=0;i<rows.size();++i)replay(i);return out;}
    for(std::size_t base=0;base<rows.size();){
        auto n=detail::chunk_limit(program_,o,rows.size()-base);
        std::vector<I> input(mul(n,program_.inputs));std::vector<unsigned char> flags(n,1);
        bool any=false;
        for(std::size_t i=0;i<n;++i){
            for(std::size_t j=0;j<program_.inputs;++j){auto q=dag66::canonical(rows[base+i][j]);if(!native(q,input[j*n+i]))flags[i]=0;}
            any|=flags[i]!=0;
        }
        if(!any){for(std::size_t i=0;i<n;++i)replay(base+i);base+=n;continue;}
        detail::NativeResult result;
        if(o.mode==Mode::host_model)result=detail::host_chunk(program_,input,flags);
#ifdef MANTI70_CUDA
        else{
            result=detail::gpu_chunk(program_,input,flags);
            out.stats.upload_bytes=add(out.stats.upload_bytes,add(program_bytes(program_),add(mul(input.size(),sizeof(I)),n)));
            out.stats.download_bytes=add(out.stats.download_bytes,add(mul(result.values.size(),sizeof(I)),n));
        }
#else
        else throw std::logic_error("CUDA not compiled");
#endif
        ++out.stats.chunks;out.stats.peak_payload_bytes=std::max(out.stats.peak_payload_bytes,add(program_bytes(program_),mul(row_bytes(program_),n)));
        for(std::size_t i=0;i<n;++i){
            if(!result.valid[i]){replay(base+i);continue;}
            auto& r=out.outputs[base+i];r.reserve(program_.outputs.size());
            for(std::size_t j=0;j<program_.outputs.size();++j)r.push_back(rational(result.values[j*n+i]));
            ++out.stats.native_rows;
        }base+=n;
    }return out;
}
}
