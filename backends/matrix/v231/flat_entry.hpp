#pragma once
#include "../v230/matrix.hpp"
namespace manti::matrix231flat {
using matrix230::I;using matrix230::Values;using matrix230::Shape;
using matrix230::Stats;using matrix230::Workspace;using matrix230::Route;
using matrix230::Isa;using matrix230::available;
class FlatEntry {
    Shape s_{};
    // All accepted coordinates are <=511; the signed20 proof precedes narrowing.
    struct EntryPayload {
        std::int32_t value=0;
        std::uint16_t row=0,col=0;
    };
    static_assert(sizeof(EntryPayload)==8,"V217 exact entry payload layout");
    EntryPayload entry_{};
    unsigned scan_path_=0; // 0 scalar, 1 original AVX2, 2 extended AVX2, 3 AVX512
    struct Proof {
        std::size_t index=0;
        I value=0;
        bool accept(std::size_t i,I x){
            if(!x)return true;
            if(value)return false;
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v231 signed20 B range");
            index=i;value=x;return true;
        }
    };
    FlatEntry(Shape s,Proof p,unsigned scan_path):s_(s),entry_{static_cast<std::int32_t>(p.value),static_cast<std::uint16_t>(p.index/s.n),static_cast<std::uint16_t>(p.index%s.n)},scan_path_(scan_path){}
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
    // The first 32 coordinates use the original admission proof. The
    // remaining block scan preserves absolute indexes and first-error order.
    // Every skipped lane belongs to a block proven bitwise zero.
    __attribute__((target("avx2"),noinline)) static bool scan256_tail(const I* b,std::size_t n,std::size_t i,Proof& p){
        for(;i+64<=n;i+=64){
            __m256i a[4],c[4];
            for(unsigned j=0;j<4;++j){
                a[j]=_mm256_or_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+8*j)),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+8*j+4)));
                c[j]=_mm256_or_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+32+8*j)),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i+36+8*j)));
            }
            auto lo=_mm256_or_si256(_mm256_or_si256(a[0],a[1]),_mm256_or_si256(a[2],a[3]));
            auto hi=_mm256_or_si256(_mm256_or_si256(c[0],c[1]),_mm256_or_si256(c[2],c[3]));
            auto all=_mm256_or_si256(lo,hi);
            if(!_mm256_testz_si256(all,all)){
                if(!_mm256_testz_si256(lo,lo))for(std::size_t j=i;j<i+32;++j)if(!p.accept(j,b[j]))return false;
                if(!_mm256_testz_si256(hi,hi))for(std::size_t j=i+32;j<i+64;++j)if(!p.accept(j,b[j]))return false;
            }
        }
        for(;i+4<=n;i+=4){auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+i));if(!_mm256_testz_si256(v,v))for(std::size_t j=i;j<i+4;++j)if(!p.accept(j,b[j]))return false;}
        return scan_scalar(b,n,i,p);
    }
    __attribute__((target("avx512f"),noinline)) static bool scan512_tail(const I* b,std::size_t n,std::size_t i,Proof& p){
        for(;i+64<=n;i+=64){
            auto a=_mm512_or_si512(_mm512_loadu_si512(b+i),_mm512_loadu_si512(b+i+8));
            auto c=_mm512_or_si512(_mm512_loadu_si512(b+i+16),_mm512_loadu_si512(b+i+24));
            auto d=_mm512_or_si512(_mm512_loadu_si512(b+i+32),_mm512_loadu_si512(b+i+40));
            auto e=_mm512_or_si512(_mm512_loadu_si512(b+i+48),_mm512_loadu_si512(b+i+56));
            auto all=_mm512_or_si512(_mm512_or_si512(a,c),_mm512_or_si512(d,e));
            if(_mm512_test_epi64_mask(all,all))for(std::size_t j=i;j<i+64;++j)if(!p.accept(j,b[j]))return false;
        }
        for(;i+8<=n;i+=8){auto v=_mm512_loadu_si512(b+i);if(_mm512_test_epi64_mask(v,v))for(std::size_t j=i;j<i+8;++j)if(!p.accept(j,b[j]))return false;}
        return scan_scalar(b,n,i,p);
    }
#endif
public:
    static std::optional<FlatEntry> admit(Shape s,const Values& b,bool simd=true,bool allow_wide=true){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v231 B shape");
        if(s.m<64||s.k<64||s.n<64)return std::nullopt;
        if(b[0]&&b[1])return std::nullopt;
        Proof proof;
        simd=simd&&available(Isa::avx2);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            // Medium working set only; retain the original path outside
            // the independently measured range. Never sample to accept B.
            if(b.size()>=4096&&b.size()<=65536){
                if(!scan256(b.data(),32,proof))return std::nullopt;
                const bool wide=allow_wide&&available(Isa::avx512bw);
                if(!(wide?scan512_tail(b.data(),b.size(),32,proof):scan256_tail(b.data(),b.size(),32,proof)))return std::nullopt;
                return FlatEntry(s,proof,wide?3u:2u);
            }
            if(!scan256(b.data(),b.size(),proof))return std::nullopt;
            return FlatEntry(s,proof,1u);
        }
#endif
        if(!scan_scalar(b.data(),b.size(),0,proof))return std::nullopt;
        return FlatEntry(s,proof,0u);
    }
    bool vector_scan()const noexcept{return scan_path_!=0;}
    unsigned scan_path()const noexcept{return scan_path_;}
    Route route()const noexcept{return entry_.value?Route::exact_singleton:Route::exact_zero;}
    std::size_t retained_bytes()const noexcept{return entry_.value?sizeof(EntryPayload):0;}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v231 A aliases workspace");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v231 A shape");
        simd=simd&&available(Isa::avx2);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(!matrix218::biased_bound<1048576,2097152>(a.data(),a.size()))
                throw std::range_error("v231 A range");
        }else
#endif
        matrix215::inspect_values(a.data(),a.size(),false);
        Stats next;next.route=route();next.original_a_reads=a.size();
        next.active_b_rows=entry_.value?1:0;next.single_entry=entry_.value!=0;
        next.products=entry_.value?s_.m:0;next.retained_right_payload_bytes=retained_bytes();
        next.validation_avx2=simd;auto& out=w.panel_output;
        const auto total=s_.m*s_.n;
        next.reused_output=out.capacity()>=total;
        if(!entry_.value){out.assign(total,I(0));}
        else if(!next.reused_output){
            // Construct the complete zero vector in one bulk operation.
            // Scatter the m exact products; private construction preserves
            // old workspace on allocation failure. No extra full-size buffer.
            Values fresh(total,I(0));
            for(std::size_t i=0;i<s_.m;++i)
                fresh[i*s_.n+entry_.col]=a[i*s_.k+entry_.row]*I(entry_.value);
            out.swap(fresh);
        }else{
            // Preserve the measured warm V215 clearing/scatter strategy.
            out.assign(total,I(0));
            for(std::size_t i=0;i<s_.m;++i)out[i*s_.n+entry_.col]=a[i*s_.k+entry_.row]*I(entry_.value);
        }
        next.workspace_capacity_bytes=matrix216::PreparedRight::workspace_capacity_bytes(w);
        st=next;
    }
};


} // namespace manti::matrix231flat
