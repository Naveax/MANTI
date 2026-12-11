#pragma once
#include "../v201/matrix.hpp"
#include <limits>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace manti::matrix202 {
using matrix201::I;
using matrix201::Values;
using matrix201::Shape;

enum class Route : unsigned { exact_fma_panel=0, previous201=1 };
struct Workspace {
    Values panel_output;
    matrix201::Workspace legacy;
};
struct Stats {
    Route route=Route::previous201;
    std::size_t original_a_reads=0;
    std::size_t retained_right_payload_bytes=0;
    std::size_t workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool panel_avx2=false, reused_output=false, exact_panel=false;
};

// Exact binary64 contract: |a|,|b| <= 2^20, k <= 512.
// Every product is an integer <= 2^40 in magnitude; every partial
// signed sum is <= 2^49. Binary64 represents every such integer
// exactly, so FMA is exact in all rounding modes, including negatives.
// The privately packed B uses 16-column panels and double values.
static_assert(std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits==53 &&
              sizeof(double)==8,"V202 requires IEEE binary64");
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
inline bool fma512_available()noexcept{
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("fma");
}
inline bool fma256_available()noexcept{
    return matrix172::avx2_available() &&
           __builtin_cpu_supports("fma");
}
template<unsigned R>
__attribute__((target("avx512f,avx512dq,fma")))
inline void tile512(Shape s,const Values& a,
                    const std::vector<double>& b,Values& out,
                    std::size_t i){
    static_assert(R<=8&&R>0,"V202 AVX512 tile rows");
    std::array<double,R*512> x;
    for(unsigned r=0;r<R;++r)
        for(std::size_t k=0;k<s.k;++k)
            x[r*s.k+k]=double(a[(i+r)*s.k+k]);
    for(std::size_t j=0;j<s.n;j+=16){
        __m512d lo[R],hi[R];
        for(unsigned r=0;r<R;++r)
            lo[r]=hi[r]=_mm512_setzero_pd();
        const double* rhs=b.data()+(j/16)*s.k*16;
        for(std::size_t k=0;k<s.k;++k){
            const auto y0=_mm512_loadu_pd(rhs+16*k);
            const auto y1=_mm512_loadu_pd(rhs+16*k+8);
            for(unsigned r=0;r<R;++r){
                const auto ax=_mm512_set1_pd(x[r*s.k+k]);
                lo[r]=_mm512_fmadd_pd(ax,y0,lo[r]);
                hi[r]=_mm512_fmadd_pd(ax,y1,hi[r]);
            }
        }
        for(unsigned r=0;r<R;++r){
            I* dst=out.data()+(i+r)*s.n+j;
            // Every exact integral lane is in [-2^49,2^49].
            _mm512_storeu_si512(static_cast<void*>(dst),
                                 _mm512_cvtpd_epi64(lo[r]));
            _mm512_storeu_si512(static_cast<void*>(dst+8),
                                 _mm512_cvtpd_epi64(hi[r]));
        }
    }
}
__attribute__((target("avx512f,avx512dq,fma")))
inline void kernel512(Shape s,const Values& a,
                      const std::vector<double>& b,Values& out){
    std::size_t i=0;
    for(;i+8<=s.m;i+=8)tile512<8>(s,a,b,out,i);
    for(;i+4<=s.m;i+=4)tile512<4>(s,a,b,out,i);
    for(;i+2<=s.m;i+=2)tile512<2>(s,a,b,out,i);
    for(;i<s.m;++i)tile512<1>(s,a,b,out,i);
}
// AVX2 has no packed binary64-to-i64 conversion. For an integral
// x in [-2^49,2^49], x+1.5*2^52 is exactly representable, lies in the
// single exponent-52 binade, and its IEEE mantissa encodes x plus
// a fixed bias. Subtract the bias bit pattern in the integer lanes.
__attribute__((target("avx2,fma")))
inline __m256i exact_i64(__m256d x){
    const auto biased=_mm256_add_pd(x,_mm256_set1_pd(6755399441055744.0));
    return _mm256_sub_epi64(_mm256_castpd_si256(biased),
                           _mm256_set1_epi64x(0x4338000000000000LL));
}
template<unsigned R>
__attribute__((target("avx2,fma")))
inline void tile256(Shape s,const Values& a,
                    const std::vector<double>& b,Values& out,
                    std::size_t i){
    std::array<double,R*512> x;
    for(unsigned r=0;r<R;++r)
        for(std::size_t k=0;k<s.k;++k)
            x[r*s.k+k]=double(a[(i+r)*s.k+k]);
    for(std::size_t j=0;j<s.n;j+=8){
        __m256d lo[R],hi[R];
        for(unsigned r=0;r<R;++r)
            lo[r]=hi[r]=_mm256_setzero_pd();
        const double* rhs=b.data()+(j/16)*s.k*16+j%16;
        for(std::size_t k=0;k<s.k;++k){
            const auto y0=_mm256_loadu_pd(rhs+16*k);
            const auto y1=_mm256_loadu_pd(rhs+16*k+4);
            for(unsigned r=0;r<R;++r){
                const auto ax=_mm256_set1_pd(x[r*s.k+k]);
                lo[r]=_mm256_fmadd_pd(ax,y0,lo[r]);
                hi[r]=_mm256_fmadd_pd(ax,y1,hi[r]);
            }
        }
        for(unsigned r=0;r<R;++r){
            I* dst=out.data()+(i+r)*s.n+j;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),
                                 exact_i64(lo[r]));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+4),
                                 exact_i64(hi[r]));
        }
    }
}
__attribute__((target("avx2,fma")))
inline void kernel256(Shape s,const Values& a,
                      const std::vector<double>& b,Values& out){
    std::size_t i=0;
    for(;i+4<=s.m;i+=4)tile256<4>(s,a,b,out,i);
    for(;i+2<=s.m;i+=2)tile256<2>(s,a,b,out,i);
    for(;i<s.m;++i)tile256<1>(s,a,b,out,i);
}
#else
inline bool fma512_available()noexcept{return false;}
inline bool fma256_available()noexcept{return false;}
#endif

class FmaPanelRight {
    Shape s_{};
    std::vector<double> packed_b_;
    void validate_a(const Values& a)const{
        if(a.size()!=s_.m*s_.k)
            throw std::invalid_argument("v202 A dimensions");
        for(const I x:a)
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v202 A signed20");
    }
public:
    FmaPanelRight(Shape s,const Values& b):s_(s){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           s.n%16!=0||b.size()!=s.k*s.n)
            throw std::invalid_argument("v202 B dimensions");
        packed_b_.resize(s.k*s.n);
        const std::size_t ps=s.k*16;
        // Panel-major preparation: privately copy every B element once,
        // range checking before truncating to binary64.
        for(std::size_t panel=0;panel<s.n/16;++panel)
            for(std::size_t k=0;k<s.k;++k)
                for(std::size_t lane=0;lane<16;++lane){
                    const I x=b[k*s.n+16*panel+lane];
                    if(x<-(I(1)<<20)||x>(I(1)<<20))
                        throw std::range_error("v202 B signed20");
                    packed_b_[panel*ps+16*k+lane]=
                        double(x);
                }
    }
    std::size_t retained_bytes()const noexcept{
        return packed_b_.capacity()*sizeof(double);
    }
    void multiply_into(const Values& a,Values& out,Stats& stats,
                       bool allow_avx2=true)const{
        if(&a==&out)
            throw std::invalid_argument("v202 A aliases output");
        validate_a(a);
        Stats next;
        next.route=Route::exact_fma_panel;
        next.exact_panel=true;
        next.original_a_reads=a.size();
        next.products=std::uint64_t(s_.m)*s_.k*s_.n;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=out.capacity()>=s_.m*s_.n;
        out.resize(s_.m*s_.n);
        bool accelerated=false;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(allow_avx2&&fma512_available()){
            kernel512(s_,a,packed_b_,out);
            next.panel_avx2=true; // historical field means SIMD executed
            next.isa=42;
            accelerated=true;
        }else if(allow_avx2&&fma256_available()){
            kernel256(s_,a,packed_b_,out);
            next.panel_avx2=true;
            next.isa=43;
            accelerated=true;
        }
#endif
        if(!accelerated){
            for(std::size_t i=0;i<s_.m;++i)
                for(std::size_t panel=0;panel<s_.n/16;++panel){
                    I acc[16]{};
                    const std::int32_t* rhs=
                        packed_b_.data()+panel*s_.k*16;
                    for(std::size_t k=0;k<s_.k;++k){
                        const I x=a[i*s_.k+k];
                        for(unsigned lane=0;lane<16;++lane)
                            acc[lane]+=x*I(rhs[k*16+lane]);
                    }
                    I* dst=out.data()+i*s_.n+panel*16;
                    std::copy_n(acc,16,dst);
                }
        }
        stats=next;
    }
};

class PreparedRight {
    using Engines=std::variant<FmaPanelRight,matrix201::PreparedRight>;
    Shape s_{};
    Route route_=Route::previous201;
    Engines engine_;

    static Route classify(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v202 B shape");
        // Fixed, low-cost PERFORMANCE hint only. Full input range and
        // exact multiplication are proven by the selected engine.
        if(s.m<128||s.k<128||s.n<128||s.n%16)
            return Route::previous201;
        const std::array<std::size_t,4> sampled_rows{
            0,s.k/3,2*s.k/3,s.k-1
        };
        std::array<std::uint64_t,512> signatures{};
        std::fill_n(signatures.begin(),s.n,14695981039346656037ull);
        bool wide=false;
        for(const std::size_t k:sampled_rows){
            for(std::size_t j=0;j<s.n;++j){
                const I x=b[k*s.n+j];
                if(x==0)return Route::previous201;
                wide|=x<-(I(32767))||x>I(32767);
                signatures[j]^=std::uint64_t(x);
                signatures[j]*=1099511628211ull;
            }
        }
        if(!wide)return Route::previous201;
        std::sort(signatures.begin(),signatures.begin()+s.n);
        const auto distinct=std::unique(
            signatures.begin(),signatures.begin()+s.n)-
            signatures.begin();
        return std::size_t(distinct)==s.n?
            Route::exact_fma_panel:Route::previous201;
    }
    static Engines make(Shape s,const Values& b,Route selected){
        if(selected==Route::exact_fma_panel)
            return Engines(std::in_place_index<0>,s,b);
        return Engines(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):
        s_(s),route_(classify(s,b)),
        engine_(make(s,b,route_)){}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return route_;}
    std::size_t right_payload_bytes()const noexcept{
        if(route_==Route::exact_fma_panel)
            return std::get<0>(engine_).retained_bytes();
        return std::get<1>(engine_).right_payload_bytes();
    }
    static std::size_t workspace_capacity_bytes(
        const Workspace& w)noexcept{
        return w.panel_output.capacity()*sizeof(I)+
               matrix201::PreparedRight::workspace_capacity_bytes(
                   w.legacy);
    }
    const Values& output(const Workspace& w)const noexcept{
        if(route_==Route::exact_fma_panel)return w.panel_output;
        return std::get<1>(engine_).output(w.legacy);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2=true)const{
        // When delegating, V201 validates every alias within its own
        // workspace before changing anything. Do not perform its costly
        // nested alias scan twice on every hot multiply.
        if(&a==&w.panel_output||
           (route_==Route::exact_fma_panel&&
            (&a==&w.legacy.panel_output||
             ( &a==&w.legacy.panel_output ||
              &a==&w.legacy.legacy.output ||
              matrix200::alias_199(a,w.legacy.legacy.legacy)))))
            throw std::invalid_argument("v202 A aliases workspace");
        Stats next;
        next.route=route_;
        next.retained_right_payload_bytes=right_payload_bytes();
        if(route_==Route::exact_fma_panel){
            std::get<0>(engine_).multiply_into(
                a,w.panel_output,next,allow_avx2);
        }else{
            matrix201::Stats prev;
            std::get<1>(engine_).multiply_into(
                a,w.legacy,prev,allow_avx2);
            next.original_a_reads=prev.original_a_reads;
            next.products=prev.products;
            next.reused_output=prev.reused_output;
            next.panel_avx2=prev.panel_avx2;
            next.isa=prev.isa;
        }
        next.workspace_capacity_bytes=
            workspace_capacity_bytes(w);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,
                    bool allow_avx2=true)const{
        Workspace w;
        multiply_into(a,w,st,allow_avx2);
        if(route_==Route::exact_fma_panel)
            return std::move(w.panel_output);
        return std::get<1>(engine_).output(w.legacy);
    }
};
} // namespace manti::matrix202
