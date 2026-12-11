#pragma once
#include "../v193/matrix.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace manti::matrix194 {
using matrix193::I;
using matrix193::Values;
using matrix193::Shape;

enum class Route : unsigned { exact_reduction=0, narrow_cached=1, wide32_cached=2 };
struct Classification {
    Route chosen=Route::narrow_cached;
    std::size_t active_b_rows=0;
    std::size_t sampled_nonzero_rows=0;
    std::size_t sampled_signature_classes=0;
    I max_b=0;
};
struct Workspace {
    matrix190::Workspace reduced;
    matrix191::Workspace narrow;
    Values wide_output;
};
struct Stats {
    Route route=Route::narrow_cached;
    std::size_t original_a_reads=0;
    std::size_t retained_right_payload_bytes=0;
    std::size_t output_workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool wide_avx2=false, output_reused=false, exact_reduction=false;
};

// A signed20 scalar broadcast is multiplied with eight signed32 B lanes.
// Signed64 accumulators are exact: every output has <= 512 products of
// magnitude <= 2^40, so the sum has magnitude <= 2^49.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
template<unsigned R>
__attribute__((target("avx2")))
inline void wide32_tile(Shape s,const Values& a,
                        const std::vector<std::int32_t>& b,
                        Values& out,std::size_t i){
    static_assert(R>=1 && R<=4,"wide tile rows");
    std::size_t j=0;
    for(;j+8<=s.n;j+=8){
        __m256i even[R],odd[R];
        for(unsigned row=0;row<R;++row){
            even[row]=_mm256_setzero_si256();
            odd[row]=_mm256_setzero_si256();
        }
        for(std::size_t k=0;k<s.k;++k){
            // One B memory load serves R independent A rows.
            const auto y=_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(
                    b.data()+k*s.n+j));
            const auto y_odd=_mm256_srli_epi64(y,32);
            for(unsigned row=0;row<R;++row){
                const auto x=_mm256_set1_epi32(
                    static_cast<std::int32_t>(
                        a[(i+row)*s.k+k]));
                even[row]=_mm256_add_epi64(even[row],
                    _mm256_mul_epi32(x,y));
                odd[row]=_mm256_add_epi64(odd[row],
                    _mm256_mul_epi32(_mm256_srli_epi64(x,32),
                                     y_odd));
            }
        }
        for(unsigned row=0;row<R;++row){
            const auto lo=_mm256_unpacklo_epi64(even[row],odd[row]);
            const auto hi=_mm256_unpackhi_epi64(even[row],odd[row]);
            const auto first=_mm256_permute2x128_si256(lo,hi,0x20);
            const auto second=_mm256_permute2x128_si256(lo,hi,0x31);
            I* dst=out.data()+(i+row)*s.n+j;
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst),first);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst+4),second);
        }
    }
    for(;j<s.n;++j)
        for(unsigned row=0;row<R;++row){
            I sum=0;
            for(std::size_t k=0;k<s.k;++k)
                sum+=a[(i+row)*s.k+k]*I(b[k*s.n+j]);
            out[(i+row)*s.n+j]=sum;
        }
}
__attribute__((target("avx2")))
inline void wide32_avx2(Shape s,const Values& a,
                       const std::vector<std::int32_t>& b,Values& out){
    std::size_t i=0;
    for(;i+4<=s.m;i+=4)
        wide32_tile<4>(s,a,b,out,i);
    for(;i+2<=s.m;i+=2)
        wide32_tile<2>(s,a,b,out,i);
    for(;i<s.m;++i)
        wide32_tile<1>(s,a,b,out,i);
}
#endif

class Wide32Prepared {
    Shape s_{};
    std::vector<std::int32_t> packed_b_;
    std::size_t active_rows_=0, singleton_k_=0;
    static void validate_a(Shape s,const Values& a){
        if(a.size()!=s.m*s.k)
            throw std::invalid_argument("v194 A shape");
        for(I x:a)
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v194 A magnitude");
    }
public:
    explicit Wide32Prepared(Shape s,const Values& b):s_(s){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v194 B shape");
        packed_b_.reserve(b.size());
        for(std::size_t k=0;k<s.k;++k){
            bool active=false;
            for(std::size_t j=0;j<s.n;++j){
                const I x=b[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))
                    throw std::range_error("v194 B magnitude");
                packed_b_.push_back(static_cast<std::int32_t>(x));
                active|=(x!=0);
            }
            if(active){++active_rows_;singleton_k_=k;}
        }
    }
    std::size_t retained_bytes()const noexcept {
        return packed_b_.capacity()*sizeof(std::int32_t);
    }
    void multiply_into(const Values& a,Values& out,Stats& st,
                       bool allow_avx2=true)const {
        if(&a==&out)
            throw std::invalid_argument("v194 input aliases output");
        validate_a(s_,a);
        Stats next=st;
        next.original_a_reads=a.size();
        next.products=std::uint64_t(s_.m)*s_.k*s_.n;
        next.output_reused=out.capacity()>=s_.m*s_.n;
        out.resize(s_.m*s_.n);
        if(active_rows_==0){
            std::fill(out.begin(),out.end(),I{0});
            next.products=0;
        }else if(active_rows_==1){
            next.products=std::uint64_t(s_.m)*s_.n;
            for(std::size_t i=0;i<s_.m;++i){
                const I x=a[i*s_.k+singleton_k_];
                for(std::size_t j=0;j<s_.n;++j)
                    out[i*s_.n+j]=x*I(packed_b_[singleton_k_*s_.n+j]);
            }
        }else{
            bool simd=false;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
            if(allow_avx2&&s_.n>=8&&
               std::uint64_t(s_.m)*s_.k*s_.n>=32768&&
               matrix172::avx2_available()){
                wide32_avx2(s_,a,packed_b_,out);
                next.wide_avx2=true;
                next.isa=32;
                simd=true;
            }
#endif
            if(!simd){
                std::fill(out.begin(),out.end(),I{0});
                const I* lhs=a.data();
                const std::int32_t* rhs=packed_b_.data();
                I* dst=out.data();
                for(std::size_t i=0;i<s_.m;++i)
                    for(std::size_t k=0;k<s_.k;++k){
                        const I x=lhs[i*s_.k+k];
                        for(std::size_t j=0;j<s_.n;++j)
                            dst[i*s_.n+j]+=x*I(rhs[k*s_.n+j]);
                    }
                next.isa=31;
            }
        }
        st=next;
    }
};

class PreparedRight {
    using Engines=std::variant<matrix190::PreparedRight,
                               matrix191::PreparedRight,Wide32Prepared>;
    Shape s_{};
    Classification classification_{};
    Engines engine_;
    static Classification classify(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v194 B shape");
        Classification c;
        std::array<std::size_t,4> cols{0,s.n/3,(2*s.n)/3,s.n-1};
        std::array<std::size_t,4> rows{0,s.k/3,(2*s.k)/3,s.k-1};
        std::array<std::uint64_t,512> hashes{};
        std::fill_n(hashes.begin(),s.n,14695981039346656037ull);
        for(std::size_t k=0;k<s.k;++k){
            bool active=false,observed=false;
            for(std::size_t j=0;j<s.n;++j){
                const I x=b[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))
                    throw std::range_error("v194 B magnitude");
                c.max_b=std::max(c.max_b,x<0?-x:x);
                active|=(x!=0);
                for(auto col:cols)
                    if(col==j)observed|=(x!=0);
                for(auto row:rows)if(row==k){
                    hashes[j]^=std::uint64_t(x);
                    hashes[j]*=1099511628211ull;
                }
            }
            c.active_b_rows+=std::size_t(active);
            c.sampled_nonzero_rows+=std::size_t(observed);
        }
        std::sort(hashes.begin(),hashes.begin()+s.n);
        c.sampled_signature_classes=std::size_t(
            std::unique(hashes.begin(),hashes.begin()+s.n)-
            hashes.begin());
        const bool strong_support=
            std::uint64_t(c.sampled_nonzero_rows)*4<=s.k;
        const bool strong_columns=
            std::uint64_t(c.sampled_signature_classes)*4<=s.n;
        const bool both=
            std::uint64_t(c.sampled_nonzero_rows)*2<=s.k &&
            std::uint64_t(c.sampled_signature_classes)*2<=s.n;
        // A hash collision may only route to V190: V190 verifies the
        // entire B exactly, and never trusts these signatures as proof.
        if(c.active_b_rows>1 &&
           (strong_support||strong_columns||both))
            c.chosen=Route::exact_reduction;
        // Wide32 SIMD has a fixed setup cost. For tiny matrices the
        // proven V191/V176 scalar/packed fallback is preferable to a
        // dense-wide int32 cache that can never enter the SIMD kernel.
        else if(c.active_b_rows>1 && c.max_b>32767 &&
                s.n>=8 && std::uint64_t(s.m)*s.k*s.n>=32768)
            c.chosen=Route::wide32_cached;
        else
            c.chosen=Route::narrow_cached;
        return c;
    }
    static Engines build(Shape s,const Values& b,Route route){
        switch(route){
        case Route::exact_reduction:
            return Engines(std::in_place_index<0>,s,b);
        case Route::wide32_cached:
            return Engines(std::in_place_index<2>,s,b);
        case Route::narrow_cached:
            return Engines(std::in_place_index<1>,s,b);
        }
        throw std::logic_error("v194 unknown route");
    }
public:
    explicit PreparedRight(Shape s,const Values& b):
        s_(s),classification_(classify(s,b)),
        engine_(build(s,b,classification_.chosen)) {}
    Route route()const noexcept{return classification_.chosen;}
    Classification classification()const noexcept{return classification_;}
    Shape shape()const noexcept{return s_;}
    std::size_t right_payload_bytes()const noexcept{
        switch(route()){
        case Route::exact_reduction:
            return std::get<0>(engine_).stored_elements()*sizeof(I);
        case Route::narrow_cached:
            return s_.k*s_.n*sizeof(I)+
                   std::get<1>(engine_).packed_right_elements()*
                   sizeof(std::int16_t);
        case Route::wide32_cached:
            return std::get<2>(engine_).retained_bytes();
        }
        return 0;
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{
        return (w.reduced.compact.capacity()+w.reduced.output.capacity()+
                w.narrow.output.capacity()+w.wide_output.capacity())*
                    sizeof(I)+
                w.narrow.packed_a.capacity()*sizeof(std::int32_t);
    }
    const Values& output(const Workspace& w)const noexcept{
        switch(route()){
        case Route::exact_reduction: return w.reduced.output;
        case Route::narrow_cached: return w.narrow.output;
        case Route::wide32_cached: return w.wide_output;
        }
        return w.wide_output;
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2=true)const{
        if(&a==&w.reduced.output||&a==&w.reduced.compact||
           &a==&w.narrow.output||&a==&w.wide_output)
            throw std::invalid_argument("v194 input aliases workspace");
        Stats next;
        next.route=route();
        next.retained_right_payload_bytes=right_payload_bytes();
        switch(route()){
        case Route::exact_reduction:{
            matrix190::Stats s;
            std::get<0>(engine_).multiply_auto_into(
                a,w.reduced,s,allow_avx2);
            next.original_a_reads=s.a_reads;
            next.products=s.products;
            next.isa=s.isa;
            next.output_reused=s.reused_output;
            next.exact_reduction=true;
            break;
        }
        case Route::narrow_cached:{
            matrix191::Stats s;
            std::get<1>(engine_).multiply_into(
                a,w.narrow,s,allow_avx2);
            next.original_a_reads=s.input_reads;
            next.products=s.products;
            next.isa=s.isa;
            next.output_reused=s.output_reused;
            break;
        }
        case Route::wide32_cached:
            std::get<2>(engine_).multiply_into(
                a,w.wide_output,next,allow_avx2);
            break;
        }
        next.output_workspace_capacity_bytes=
            workspace_capacity_bytes(w);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,
                    bool allow_avx2=true)const {
        Workspace work;
        multiply_into(a,work,st,allow_avx2);
        return output(work);
    }
};
} // namespace manti::matrix194
