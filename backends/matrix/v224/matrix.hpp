#pragma once
#include "../v223/matrix.hpp"
namespace manti::matrix224 {
using matrix223::I;using matrix223::Values;using matrix223::Shape;
using matrix223::Stats;using matrix223::Workspace;using matrix223::Route;
using matrix223::Isa;using matrix223::available;using matrix223::TinyPeriodic;
using matrix223::FlatEntry;
// Same admission and arithmetic as V218; directly narrow already proven A
// into SIMD registers instead of writing/reading a temporary stack array.
class NarrowPeriodic {
    Shape s_{};
    std::size_t p_=0;
    std::vector<std::int16_t> b_;
    NarrowPeriodic(Shape s,std::size_t p,const Values& b):s_(s),p_(p),b_(s.k*p){
        for(std::size_t j=0;j<p;++j)
            for(std::size_t k=0;k<s.k;++k)b_[j*s.k+k]=static_cast<std::int16_t>(b[k*s.n+j]);
    }
public:
    static std::optional<NarrowPeriodic> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v224 B shape");
        if(s.m<64||s.k<128||s.n<64||s.n%4||!available(Isa::avx2))return std::nullopt;
        const std::size_t p=s.n%8?4:8;
        for(std::size_t k:{std::size_t(0),s.k-1}){
            const auto* row=b.data()+k*s.n;
            for(std::size_t j=0;j<p;++j)if(row[j]<-127||row[j]>127)return std::nullopt;
            if(!std::equal(row+p,row+s.n,row))return std::nullopt;
        }
        bool four=true;
        for(std::size_t k=0;k<s.k;++k){
            const auto* row=b.data()+k*s.n;
            bool nonzero=false;
            for(std::size_t j=0;j<p;++j){
                if(row[j]<-127||row[j]>127)return std::nullopt;
                nonzero|=row[j]!=0;
            }
            // Full equality, not a sample: every original B value is proven.
            if(!nonzero||!std::equal(row+p,row+s.n,row))return std::nullopt;
            if(p==8)four&=std::equal(row+4,row+8,row);
        }
        return NarrowPeriodic(s,four?4:p,b);
    }
    std::size_t retained_bytes()const noexcept{return b_.capacity()*sizeof(std::int16_t);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v224 A aliases workspace");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v224 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||(request!=Isa::avx2&&request!=Isa::avx512bw)||!available(request)))
            throw std::invalid_argument("v224 unavailable ISA");
        // This proof checks all original signed20 coordinates before any
        // output mutation. +32768 is wide; -32768 is representable.
        const bool narrow=matrix218::validate_narrow(a.data(),a.size(),simd);
        Stats next;
        next.route=Route::periodic_exact;next.active_b_rows=s_.k;next.unique_columns=p_;
        next.original_a_reads=a.size();next.products=std::uint64_t(s_.m)*s_.k*p_;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        next.validation_avx2=simd;
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(request!=Isa::avx2&&available(Isa::avx512bw)){
                if(p_==4)dot512<4>(a,w.panel_output,narrow);
                else dot512<8>(a,w.panel_output,narrow);
                next.isa=narrow?69:59;
            }else{
                if(p_==4)dot256<4>(a,w.panel_output,narrow);
                else dot256<8>(a,w.panel_output,narrow);
                next.isa=narrow?68:58;
            }
            next.panel_avx2=true;st=next;return;
        }
#endif
        for(std::size_t i=0;i<s_.m;++i){
            I acc[8]{};
            for(std::size_t j=0;j<p_;++j)
                for(std::size_t k=0;k<s_.k;++k)acc[j]+=a[i*s_.k+k]*I(b_[j*s_.k+k]);
            for(std::size_t j=0;j<s_.n;j+=p_)std::copy_n(acc,p_,w.panel_output.data()+i*s_.n+j);
        }
        st=next;
    }
private:
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // Full signed16 proof is performed before these conversions.
    // PACKSSDW cannot saturate a proven representable lane.
    __attribute__((target("avx2"))) static inline __m128i low4(const I* p){
        const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(x,_mm256_setr_epi32(0,2,4,6,0,0,0,0)));
    }
    __attribute__((target("avx2"))) static inline __m256i pack16(const I* p){
        const auto lo=_mm_packs_epi32(low4(p),low4(p+4));
        const auto hi=_mm_packs_epi32(low4(p+8),low4(p+12));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(lo),hi,1);
    }
    __attribute__((target("avx512f,avx512bw"))) static inline __m512i pack32(const I* p){
        auto x=_mm512_castsi128_si512(_mm512_cvtepi64_epi16(_mm512_loadu_si512(p)));
        x=_mm512_inserti32x4(x,_mm512_cvtepi64_epi16(_mm512_loadu_si512(p+8)),1);
        x=_mm512_inserti32x4(x,_mm512_cvtepi64_epi16(_mm512_loadu_si512(p+16)),2);
        return _mm512_inserti32x4(x,_mm512_cvtepi64_epi16(_mm512_loadu_si512(p+24)),3);
    }
    // For each A row, pack once and reuse it across four/eight B columns.
    // |B|<=127, |A|<=32768: every partial sum and reduction is bounded
    // by 512*32768*127=2130706432 < INT32_MAX; even two-product MADD
    // cannot overflow. No saturation is used for the arithmetic.
    template<unsigned P> __attribute__((target("avx2"))) void dot256(const Values& a,Values& out,bool narrow)const{
        for(std::size_t i=0;i<s_.m;++i){
            const auto* src=a.data()+i*s_.k;
            alignas(32) I acc[P]{};
            std::size_t k=0;
            if(narrow){
                __m256i sums[P];for(auto& z:sums)z=_mm256_setzero_si256();
                for(;k+16<=s_.k;k+=16){
                    const auto x=pack16(src+k);
                    for(unsigned j=0;j<P;++j){
                        const auto y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_.data()+j*s_.k+k));
                        sums[j]=_mm256_add_epi32(sums[j],_mm256_madd_epi16(x,y));
                    }
                }
                for(unsigned j=0;j<P;++j){
                    alignas(32) std::int32_t lanes[8];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),sums[j]);
                    for(auto x:lanes)acc[j]+=I(x);
                }
            }else{
                __m256i sums[P];for(auto& z:sums)z=_mm256_setzero_si256();
                for(;k+4<=s_.k;k+=4){
                    const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+k));
                    for(unsigned j=0;j<P;++j){
                        const auto y=_mm256_cvtepi16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b_.data()+j*s_.k+k)));
                        sums[j]=_mm256_add_epi64(sums[j],_mm256_mul_epi32(x,y));
                    }
                }
                for(unsigned j=0;j<P;++j){
                    alignas(32) I lanes[4];
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),sums[j]);
                    for(auto x:lanes)acc[j]+=x;
                }
            }
            for(unsigned j=0;j<P;++j)
                for(std::size_t q=k;q<s_.k;++q)acc[j]+=src[q]*I(b_[j*s_.k+q]);
            auto* dst=out.data()+i*s_.n;
            for(std::size_t j=0;j<s_.n;j+=P)
                for(unsigned q=0;q<P;q+=4)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j+q),_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc+q)));
        }
    }
    template<unsigned P> __attribute__((target("avx512f,avx512bw"))) void dot512(const Values& a,Values& out,bool narrow)const{
        for(std::size_t i=0;i<s_.m;++i){
            const auto* src=a.data()+i*s_.k;
            alignas(64) I acc[P]{};
            std::size_t k=0;
            if(narrow){
                __m512i sums[P];for(auto& z:sums)z=_mm512_setzero_si512();
                for(;k+32<=s_.k;k+=32){
                    const auto x=pack32(src+k);
                    for(unsigned j=0;j<P;++j){
                        const auto y=_mm512_loadu_si512(b_.data()+j*s_.k+k);
                        sums[j]=_mm512_add_epi32(sums[j],_mm512_madd_epi16(x,y));
                    }
                }
                for(unsigned j=0;j<P;++j)acc[j]=I(_mm512_reduce_add_epi32(sums[j]));
            }else{
                __m512i sums[P];for(auto& z:sums)z=_mm512_setzero_si512();
                for(;k+8<=s_.k;k+=8){
                    const auto x=_mm512_loadu_si512(src+k);
                    for(unsigned j=0;j<P;++j){
                        const auto y=_mm512_cvtepi16_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_.data()+j*s_.k+k)));
                        sums[j]=_mm512_add_epi64(sums[j],_mm512_mul_epi32(x,y));
                    }
                }
                for(unsigned j=0;j<P;++j)acc[j]=_mm512_reduce_add_epi64(sums[j]);
            }
            for(unsigned j=0;j<P;++j)
                for(std::size_t q=k;q<s_.k;++q)acc[j]+=src[q]*I(b_[j*s_.k+q]);
            auto* dst=out.data()+i*s_.n;
            if constexpr(P==8){
                const auto v=_mm512_loadu_si512(acc);
                for(std::size_t j=0;j<s_.n;j+=8)_mm512_storeu_si512(dst+j,v);
            }else{
                const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc));
                const auto doubled=_mm512_broadcast_i64x4(v);
                std::size_t j=0;
                for(;j+8<=s_.n;j+=8)_mm512_storeu_si512(dst+j,doubled);
                if(j<s_.n)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j),v);
            }
        }
    }
#endif
};

class LargeDispatch {
    using Engine=std::variant<matrix215::PreparedRight,matrix220::PrefixPeriodic,
        matrix219::WidePeriodic,NarrowPeriodic,FlatEntry>;
    Engine engine_;
    Shape s_;
    static Engine make(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v224 B shape");
        // Every V216–V220 special admission requires all dimensions >=64.
        // Directly invoke the exact same original fallback below that bound.
        if(s.m<64||s.k<64||s.n<64)
            return Engine(std::in_place_index<0>,s,b);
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
    LargeDispatch(Shape s,const Values& b):engine_(make(s,b)),s_(s){}
    Shape shape()const noexcept{return s_;}
    // Diagnostic only, selected before A or benchmark results are known.
    unsigned engine_index()const noexcept{return unsigned(engine_.index());}
    Route route()const noexcept{
        switch(engine_.index()){
        case 0:return std::get<0>(engine_).route();
        case 4:return std::get<4>(engine_).route();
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
        default:throw std::logic_error("v224 invalid engine");
        }
        // Match the V218/V220 outer wrapper's receipt finalization.
        st.workspace_capacity_bytes=workspace_capacity_bytes(w);
    }
    Values multiply(const Values& a,Stats& st,bool simd=true)const{
        if(engine_.index()==0)return std::get<0>(engine_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};

class PreparedRight{
    using Engine=std::variant<TinyPeriodic,LargeDispatch>;
    Engine engine_;
    Shape s_;
    static Engine make(Shape s,const Values& b){
        if(auto p=TinyPeriodic::admit(s,b))return Engine(std::in_place_index<0>,std::move(*p));
        return Engine(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):engine_(make(s,b)),s_(s){}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return engine_.index()==0?Route::tiny_exact:std::get<1>(engine_).route();}
    std::size_t right_payload_bytes()const noexcept{return engine_.index()==0?std::get<0>(engine_).retained_bytes():std::get<1>(engine_).right_payload_bytes();}
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{return LargeDispatch::workspace_capacity_bytes(w);}
    const Values& output(const Workspace& w)const noexcept{return engine_.index()==0?w.panel_output:std::get<1>(engine_).output(w);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true)const{
        if(engine_.index()==0)std::get<0>(engine_).multiply_into(a,w,st,simd);
        else std::get<1>(engine_).multiply_into(a,w,st,simd);
    }
    Values multiply(const Values& a,Stats& st,bool simd=true)const{
        if(engine_.index()==1)return std::get<1>(engine_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};


} // namespace manti::matrix224
