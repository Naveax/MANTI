#pragma once
#include "../v226/matrix.hpp"
namespace manti::matrix227 {
using matrix226::I;using matrix226::Values;using matrix226::Shape;
using matrix226::Stats;using matrix226::Workspace;using matrix226::Route;
using matrix226::Isa;using matrix226::available;using matrix226::TinyPeriodic;
using matrix226::NarrowPeriodic;using matrix226::FlatEntry;using matrix226::TinyEntry;
// Wide period4: signed32 pairs, exact signed64 accumulation.
class WidePeriodic {
    Shape s_{};
    std::vector<std::int32_t> b_;
    WidePeriodic(Shape s,const Values& b):s_(s),b_(4*s.k){
        for(std::size_t j=0;j<4;++j)
            for(std::size_t k=0;k<s.k;++k)b_[j*s.k+k]=static_cast<std::int32_t>(b[k*s.n+j]);
    }
public:
    static std::optional<WidePeriodic> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v227 B shape");
        if(s.m<64||s.k<128||s.n<64||s.n%4||!available(Isa::avx2))return std::nullopt;
        // This sample only selects the experiment; it cannot authorize
        // a cast or omit any coordinate. All nonselected B use V218.
        bool wide=false;
        for(std::size_t k:{std::size_t(0),s.k-1}){
            const auto* row=b.data()+k*s.n;
            for(unsigned j=0;j<4;++j)wide|=row[j]<-127||row[j]>127;
        }
        if(!wide)return std::nullopt;
        for(std::size_t k:{std::size_t(0),s.k-1}){
            const auto* row=b.data()+k*s.n;
            if(!std::equal(row+4,row+s.n,row))return std::nullopt;
        }
        for(std::size_t k=0;k<s.k;++k){
            const auto* row=b.data()+k*s.n;
            // Prefix validation plus equality proves every original B
            // value. Sparse and nonperiodic cases retain V218 fallback.
            if(!matrix215::inspect_values(row,4,true)||!std::equal(row+4,row+s.n,row))
                return std::nullopt;
        }
        return WidePeriodic(s,b);
    }
    std::size_t retained_bytes()const noexcept{return b_.capacity()*sizeof(std::int32_t);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v227 A aliases workspace");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v227 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||(request!=Isa::avx2&&request!=Isa::avx512bw)||!available(request)))
            throw std::invalid_argument("v227 unavailable ISA");
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(!matrix218::biased_bound<1048576,2097152>(a.data(),a.size()))
                throw std::range_error("v227 signed20 A range");
        }else
#endif
        matrix215::inspect_values(a.data(),a.size(),false);
        Stats next;next.route=Route::periodic_exact;next.active_b_rows=s_.k;next.unique_columns=4;
        next.original_a_reads=a.size();next.products=std::uint64_t(s_.m)*s_.k*4;
        next.retained_right_payload_bytes=retained_bytes();next.validation_avx2=simd;
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(request!=Isa::avx2&&available(Isa::avx512bw)){
                std::size_t i=0;
                for(;i+4<=s_.m;i+=4)tile512<4>(a,w.panel_output,i);
                for(;i+2<=s_.m;i+=2)tile512<2>(a,w.panel_output,i);
                for(;i<s_.m;++i)tile512<1>(a,w.panel_output,i);
                next.isa=71;
            }else{
                std::size_t i=0;
                if(s_.k>=256){
                    for(;i+2<=s_.m;i+=2)tile256packed<2>(a,w.panel_output,i);
                    for(;i<s_.m;++i)tile256packed<1>(a,w.panel_output,i);
                    next.isa=70;
                }else{
                    for(;i+2<=s_.m;i+=2)tile256<2>(a,w.panel_output,i);
                    for(;i<s_.m;++i)tile256<1>(a,w.panel_output,i);
                    next.isa=60;
                }
            }
            next.panel_avx2=true;
            next.workspace_capacity_bytes=matrix218::PreparedRight::workspace_capacity_bytes(w);
            st=next;return;
        }
#endif
        for(std::size_t i=0;i<s_.m;++i){
            I acc[4]{};
            for(unsigned j=0;j<4;++j)
                for(std::size_t k=0;k<s_.k;++k)acc[j]+=a[i*s_.k+k]*I(b_[j*s_.k+k]);
            for(std::size_t j=0;j<s_.n;j+=4)std::copy_n(acc,4,w.panel_output.data()+i*s_.n+j);
        }
        next.workspace_capacity_bytes=matrix218::PreparedRight::workspace_capacity_bytes(w);st=next;
    }
private:
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // Every partial sum (including tails and horizontal reductions) is
    // bounded in absolute value by 512*2^40 = 2^49. Signed32 operands
    // are exact after the original signed20 proofs.
    template<unsigned R> __attribute__((target("avx2"))) void tile256(const Values& a,Values& out,std::size_t i)const{
        __m256i sums[R][4];
        for(auto& row:sums)for(auto& z:row)z=_mm256_setzero_si256();
        std::size_t k=0;
        for(;k+4<=s_.k;k+=4){
            __m256i x[R];
            for(unsigned r=0;r<R;++r)x[r]=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.data()+(i+r)*s_.k+k));
            for(unsigned j=0;j<4;++j){
                const auto y=_mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_.data()+j*s_.k+k)));
                for(unsigned r=0;r<R;++r)sums[r][j]=_mm256_add_epi64(sums[r][j],_mm256_mul_epi32(x[r],y));
            }
        }
        for(unsigned r=0;r<R;++r){
            alignas(32) I acc[4]{};
            for(unsigned j=0;j<4;++j){
                alignas(32) I lanes[4];
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),sums[r][j]);
                for(I v:lanes)acc[j]+=v;
                for(std::size_t q=k;q<s_.k;++q)acc[j]+=a[(i+r)*s_.k+q]*I(b_[j*s_.k+q]);
            }
            auto* dst=out.data()+(i+r)*s_.n;
            const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc));
            for(std::size_t j=0;j<s_.n;j+=4)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j),v);
        }
    }
    // Every A and B operand is proved signed20 before any conversion.
    // Even/odd signed32 products sum exactly in signed64; total <=2^49.
    __attribute__((target("avx2"))) static inline __m128i low4(const I* p){
        return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)),
            _mm256_setr_epi32(0,2,4,6,0,0,0,0)));
    }
    template<unsigned R> __attribute__((target("avx2"))) void tile256packed(const Values& a,Values& out,std::size_t i)const{
        __m256i sums[R][4];
        for(auto& row:sums)for(auto& z:row)z=_mm256_setzero_si256();
        std::size_t k=0;
        for(;k+8<=s_.k;k+=8){
            __m256i x[R],odd[R];
            for(unsigned r=0;r<R;++r){
                const auto* p=a.data()+(i+r)*s_.k+k;
                x[r]=_mm256_inserti128_si256(_mm256_castsi128_si256(low4(p)),low4(p+4),1);
                odd[r]=_mm256_srli_epi64(x[r],32);
            }
            for(unsigned j=0;j<4;++j){
                const auto y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_.data()+j*s_.k+k));
                const auto yo=_mm256_srli_epi64(y,32);
                for(unsigned r=0;r<R;++r)sums[r][j]=_mm256_add_epi64(sums[r][j],
                    _mm256_add_epi64(_mm256_mul_epi32(x[r],y),_mm256_mul_epi32(odd[r],yo)));
            }
        }
        for(unsigned r=0;r<R;++r){
            alignas(32) I acc[4]{};
            for(unsigned j=0;j<4;++j){
                alignas(32) I lanes[4];
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),sums[r][j]);
                for(I v:lanes)acc[j]+=v;
                for(std::size_t q=k;q<s_.k;++q)acc[j]+=a[(i+r)*s_.k+q]*I(b_[j*s_.k+q]);
            }
            auto* dst=out.data()+(i+r)*s_.n;
            const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc));
            for(std::size_t j=0;j<s_.n;j+=4)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j),v);
        }
    }
    template<unsigned R> __attribute__((target("avx512f,avx512bw"))) void tile512(const Values& a,Values& out,std::size_t i)const{
        __m512i sums[R][4];
        for(auto& row:sums)for(auto& z:row)z=_mm512_setzero_si512();
        std::size_t k=0;
        for(;k+16<=s_.k;k+=16){
            __m512i x[R],odd[R];
            for(unsigned r=0;r<R;++r){
                const auto* p=a.data()+(i+r)*s_.k+k;
                x[r]=_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_maskz_cvtepi64_epi32(0xff,_mm512_loadu_si512(p))),
                    _mm512_maskz_cvtepi64_epi32(0xff,_mm512_loadu_si512(p+8)),1);
                odd[r]=_mm512_srli_epi64(x[r],32);
            }
            for(unsigned j=0;j<4;++j){
                const auto y=_mm512_loadu_si512(b_.data()+j*s_.k+k);
                const auto yo=_mm512_srli_epi64(y,32);
                for(unsigned r=0;r<R;++r)sums[r][j]=_mm512_add_epi64(sums[r][j],
                    _mm512_add_epi64(_mm512_mul_epi32(x[r],y),_mm512_mul_epi32(odd[r],yo)));
            }
        }
        for(unsigned r=0;r<R;++r){
            alignas(32) I acc[4]{};
            for(unsigned j=0;j<4;++j){
                acc[j]=_mm512_reduce_add_epi64(sums[r][j]);
                for(std::size_t q=k;q<s_.k;++q)acc[j]+=a[(i+r)*s_.k+q]*I(b_[j*s_.k+q]);
            }
            auto* dst=out.data()+(i+r)*s_.n;
            const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc));
            const auto doubled=_mm512_broadcast_i64x4(v);
            std::size_t j=0;
            for(;j+8<=s_.n;j+=8)_mm512_storeu_si512(dst+j,doubled);
            if(j<s_.n)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j),v);
        }
    }
#endif
};

class PreparedRight {
    using Engine=std::variant<matrix215::PreparedRight,matrix220::PrefixPeriodic,
        WidePeriodic,NarrowPeriodic,FlatEntry,TinyPeriodic,TinyEntry>;
    Engine engine_;
    Shape s_;
    static Engine make(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v227 B shape");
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
        if(auto p=WidePeriodic::admit(s,b))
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
        default:throw std::logic_error("v227 invalid engine");
        }
        // Match the V218/V220 outer wrapper's receipt finalization.
        st.workspace_capacity_bytes=workspace_capacity_bytes(w);
    }
    Values multiply(const Values& a,Stats& st,bool simd=true)const{
        if(engine_.index()==0)return std::get<0>(engine_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};



} // namespace manti::matrix227
