#pragma once
#include "../v225/matrix.hpp"
namespace manti::matrix226 {
using matrix225::I;using matrix225::Values;using matrix225::Shape;
using matrix225::Stats;using matrix225::Workspace;using matrix225::Route;
using matrix225::Isa;using matrix225::available;using matrix225::TinyPeriodic;
using matrix225::NarrowPeriodic;using matrix225::FlatEntry;
// Tiny exact flat zero/singleton proof; remaining engines unchanged.
class TinyEntry {
    Shape s_{};
    // All accepted coordinates are <=511; the signed20 proof precedes narrowing.
    struct EntryPayload {
        std::int32_t value=0;
        std::uint16_t row=0,col=0;
    };
    static_assert(sizeof(EntryPayload)==8,"V217 exact entry payload layout");
    EntryPayload entry_{};
    bool vector_scan_=false;
    struct Proof {
        std::size_t index=0;
        I value=0;
        bool accept(std::size_t i,I x){
            if(!x)return true;
            if(value)return false;
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v226 signed20 B range");
            index=i;value=x;return true;
        }
    };
    TinyEntry(Shape s,Proof p,bool vector_scan):s_(s),entry_{static_cast<std::int32_t>(p.value),static_cast<std::uint16_t>(p.index/s.n),static_cast<std::uint16_t>(p.index%s.n)},vector_scan_(vector_scan){}
    static bool scan_scalar(const I* b,std::size_t n,std::size_t start,Proof& p){
        for(std::size_t i=start;i<n;++i)if(!p.accept(i,b[i]))return false;
        return true;
    }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2"))) static bool scan256(const I* b,std::size_t n,Proof& p){
        std::size_t i=0;
        // Independent OR accumulators avoid a long dependency chain.
        // Bitwise OR == zero iff every one of the 32 i64 values is zero.
        for(;i+32<=n;i+=32){
            const auto x0=_mm256_or_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i)),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+4)));
            const auto x1=_mm256_or_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+8)),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+12)));
            const auto x2=_mm256_or_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+16)),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+20)));
            const auto x3=_mm256_or_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+24)),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+28)));
            const auto all=_mm256_or_si256(_mm256_or_si256(x0,x1),_mm256_or_si256(x2,x3));
            if(!_mm256_testz_si256(all,all))
                for(std::size_t j=i;j<i+32;++j)if(!p.accept(j,b[j]))return false;
        }
        for(;i+4<=n;i+=4){
            const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i));
            if(!_mm256_testz_si256(v,v))
                for(std::size_t j=i;j<i+4;++j)if(!p.accept(j,b[j]))return false;
        }
        return scan_scalar(b,n,i,p);
    }
#endif
public:
    static std::optional<TinyEntry> admit(Shape s,const Values& b,bool simd=true){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v226 B shape");
        if(s.m>32||s.k>32||s.n>32)return std::nullopt;
        if(b.size()>1&&b[0]&&b[1])return std::nullopt;
        Proof proof;
        simd=simd&&available(Isa::avx2);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(!scan256(b.data(),b.size(),proof))return std::nullopt;
            return TinyEntry(s,proof,true);
        }
#endif
        if(!scan_scalar(b.data(),b.size(),0,proof))return std::nullopt;
        return TinyEntry(s,proof,false);
    }
    bool vector_scan()const noexcept{return vector_scan_;}
    Route route()const noexcept{return entry_.value?Route::exact_singleton:Route::exact_zero;}
    std::size_t retained_bytes()const noexcept{return entry_.value?sizeof(EntryPayload):0;}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v226 A aliases workspace");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v226 A shape");
        simd=simd&&available(Isa::avx2);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(!matrix218::biased_bound<1048576,2097152>(a.data(),a.size()))
                throw std::range_error("v226 A range");
        }else
#endif
        matrix215::inspect_values(a.data(),a.size(),false);
        Stats next;next.route=route();next.original_a_reads=a.size();
        next.active_b_rows=entry_.value?1:0;next.single_entry=entry_.value!=0;
        next.products=entry_.value?s_.m:0;next.retained_right_payload_bytes=retained_bytes();
        next.validation_avx2=simd;auto& out=w.panel_output;
        const auto total=s_.m*s_.n;
        next.reused_output=out.capacity()>=total;
        // Tiny output: one bulk clear, followed only by proven products.
        // All original A values have been validated before mutation.
        out.assign(total,I(0));
        if(entry_.value)
            for(std::size_t i=0;i<s_.m;++i)
                out[i*s_.n+entry_.col]=a[i*s_.k+entry_.row]*I(entry_.value);
        next.workspace_capacity_bytes=matrix216::PreparedRight::workspace_capacity_bytes(w);
        st=next;
    }
};


// Seven alternatives; admission is determined only by shape and original B.
class PreparedRight {
    using Engine=std::variant<matrix215::PreparedRight,matrix220::PrefixPeriodic,
        matrix219::WidePeriodic,NarrowPeriodic,FlatEntry,TinyPeriodic,TinyEntry>;
    Engine engine_;
    Shape s_;
    static Engine make(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v226 B shape");
        // Every V216–V220 special admission requires all dimensions >=64.
        // Directly invoke the exact same original fallback below that bound.
        if(s.m<64||s.k<64||s.n<64){
            if(s.m<=32&&s.k<=32&&s.n<=32)
                if(auto p=TinyEntry::admit(s,b))return Engine(std::in_place_index<6>,std::move(*p));
            if(s.m>=8&&s.k>=8&&s.n>=8&&s.m<=32&&s.k<=32&&s.n<=32&&s.n%4==0)
                if(auto p=TinyPeriodic::admit(s,b))
                    return Engine(std::in_place_index<5>,std::move(*p));
            return Engine(std::in_place_index<0>,s,b);
        }
        if(auto p=matrix220::PrefixPeriodic::admit(s,b))
            return Engine(std::in_place_index<1>,std::move(*p));
        if(auto p=matrix219::WidePeriodic::admit(s,b))
            return Engine(std::in_place_index<2>,std::move(*p));
        if(auto p=NarrowPeriodic::admit(s,b))
            return Engine(std::in_place_index<3>,std::move(*p));
        if(auto p=FlatEntry::admit(s,b))
            return Engine(std::in_place_index<4>,std::move(*p));
        return Engine(std::in_place_index<0>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):engine_(make(s,b)),s_(s){}
    Shape shape()const noexcept{return s_;}
    // Diagnostic only, selected before A or benchmark results are known.
    unsigned engine_index()const noexcept{return unsigned(engine_.index());}
    Route route()const noexcept{
        switch(engine_.index()){
        case 0:return std::get<0>(engine_).route();
        case 4:return std::get<4>(engine_).route();
        case 5:return Route::tiny_exact;
        case 6:return std::get<6>(engine_).route();
        default:return Route::periodic_exact;
        }
    }
    std::size_t right_payload_bytes()const noexcept{
        switch(engine_.index()){
        case 0:return std::get<0>(engine_).right_payload_bytes();
        case 1:return std::get<1>(engine_).retained_bytes();
        case 2:return std::get<2>(engine_).retained_bytes();
        case 3:return std::get<3>(engine_).retained_bytes();
        case 4:return std::get<4>(engine_).retained_bytes();
        case 5:return std::get<5>(engine_).retained_bytes();
        case 6:return std::get<6>(engine_).retained_bytes();
        default:return 0; // immutable, never valueless after construction
        }
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{return matrix215::PreparedRight::workspace_capacity_bytes(w);}
    const Values& output(const Workspace& w)const noexcept{
        return engine_.index()==0?std::get<0>(engine_).output(w):w.panel_output;
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true)const{
        switch(engine_.index()){
        case 0:std::get<0>(engine_).multiply_into(a,w,st,simd);return;
        case 1:std::get<1>(engine_).multiply_into(a,w,st,simd);break;
        case 2:std::get<2>(engine_).multiply_into(a,w,st,simd);return;
        case 3:std::get<3>(engine_).multiply_into(a,w,st,simd);break;
        case 4:std::get<4>(engine_).multiply_into(a,w,st,simd);return;
        case 5:std::get<5>(engine_).multiply_into(a,w,st,simd);return;
        case 6:std::get<6>(engine_).multiply_into(a,w,st,simd);return;
        default:throw std::logic_error("v226 invalid engine");
        }
        // Match the V218/V220 outer wrapper's receipt finalization.
        st.workspace_capacity_bytes=workspace_capacity_bytes(w);
    }
    Values multiply(const Values& a,Stats& st,bool simd=true)const{
        if(engine_.index()==0)return std::get<0>(engine_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};


} // namespace manti::matrix226
