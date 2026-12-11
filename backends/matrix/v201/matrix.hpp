#pragma once
#include "../v200/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace manti::matrix201 {
using matrix200::I;
using matrix200::Values;
using matrix200::Shape;

enum class Route : unsigned { wide_panel6row=0, previous200=1 };
struct Workspace {
    Values panel_output;
    matrix200::Workspace legacy;
};
struct Stats {
    Route route=Route::previous200;
    std::size_t original_a_reads=0;
    std::size_t retained_right_payload_bytes=0;
    std::size_t workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool panel_avx2=false, reused_output=false, exact_panel=false;
};

// 8 output columns per packed B panel, then k contiguous signed32 B
// vectors. Original B is read and range-checked exactly once at prep,
// and the private packed representation is immutable thereafter.
//
// Each AVX2 product is signed32*signed32->signed64. Every accumulation
// is in signed64, with |C| <= k*2^40 <= 2^49 for k<=512.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
template<unsigned R>
__attribute__((target("avx2")))
inline void panel_tile(Shape s,const Values& a,
                       const std::vector<std::int32_t>& packed_b,
                       Values& out,std::size_t row_start){
    static_assert(R>=1&&R<=6,"V201 panel row tile");
    const std::size_t panel_size=s.k*8;
    for(std::size_t panel=0;panel<s.n/8;++panel){
        __m256i even[R],odd[R];
        for(unsigned row=0;row<R;++row){
            even[row]=_mm256_setzero_si256();
            odd[row]=_mm256_setzero_si256();
        }
        const std::int32_t* right=packed_b.data()+panel*panel_size;
        for(std::size_t k=0;k<s.k;++k){
            const __m256i y=_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(right+8*k));
            const __m256i yo=_mm256_srli_epi64(y,32);
            for(unsigned row=0;row<R;++row){
                const auto x=_mm256_set1_epi32(static_cast<std::int32_t>(
                    a[(row_start+row)*s.k+k]));
                even[row]=_mm256_add_epi64(even[row],
                    _mm256_mul_epi32(x,y));
                odd[row]=_mm256_add_epi64(odd[row],
                    _mm256_mul_epi32(_mm256_srli_epi64(x,32),yo));
            }
        }
        for(unsigned row=0;row<R;++row){
            const auto lo=_mm256_unpacklo_epi64(even[row],odd[row]);
            const auto hi=_mm256_unpackhi_epi64(even[row],odd[row]);
            const auto first=_mm256_permute2x128_si256(lo,hi,0x20);
            const auto second=_mm256_permute2x128_si256(lo,hi,0x31);
            I* dst=out.data()+(row_start+row)*s.n+panel*8;
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst),first);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst+4),second);
        }
    }
}
__attribute__((target("avx2")))
inline void panel_avx2(Shape s,const Values& a,
                      const std::vector<std::int32_t>& b,Values& out){
    std::size_t i=0;
    for(;i+6<=s.m;i+=6)
        panel_tile<6>(s,a,b,out,i);
    for(;i+4<=s.m;i+=4)
        panel_tile<4>(s,a,b,out,i);
    for(;i+2<=s.m;i+=2)
        panel_tile<2>(s,a,b,out,i);
    for(;i<s.m;++i)
        panel_tile<1>(s,a,b,out,i);
}
#endif

class Panel6RowRight {
    Shape s_{};
    std::vector<std::int32_t> packed_b_;
    void validate_a(const Values& a)const{
        if(a.size()!=s_.m*s_.k)
            throw std::invalid_argument("v201 A dimensions");
        for(const I x:a)
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v201 A signed20");
    }
public:
    Panel6RowRight(Shape s,const Values& b):s_(s){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           s.n%8!=0||b.size()!=s.k*s.n)
            throw std::invalid_argument("v201 B dimensions");
        packed_b_.resize(s.k*s.n);
        const std::size_t ps=s.k*8;
        // Panel-major preparation: privately copy every B element once,
        // range checking before truncating to signed32.
        for(std::size_t panel=0;panel<s.n/8;++panel)
            for(std::size_t k=0;k<s.k;++k)
                for(std::size_t lane=0;lane<8;++lane){
                    const I x=b[k*s.n+8*panel+lane];
                    if(x<-(I(1)<<20)||x>(I(1)<<20))
                        throw std::range_error("v201 B signed20");
                    packed_b_[panel*ps+8*k+lane]=
                        static_cast<std::int32_t>(x);
                }
    }
    std::size_t retained_bytes()const noexcept{
        return packed_b_.capacity()*sizeof(std::int32_t);
    }
    void multiply_into(const Values& a,Values& out,Stats& stats,
                       bool allow_avx2=true)const{
        if(&a==&out)
            throw std::invalid_argument("v201 A aliases output");
        validate_a(a);
        Stats next;
        next.route=Route::wide_panel6row;
        next.exact_panel=true;
        next.original_a_reads=a.size();
        next.products=std::uint64_t(s_.m)*s_.k*s_.n;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=out.capacity()>=s_.m*s_.n;
        out.resize(s_.m*s_.n);
        bool accelerated=false;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(allow_avx2&&s_.n>=8&&
           std::uint64_t(s_.m)*s_.k*s_.n>=32768&&
           matrix172::avx2_available()){
            panel_avx2(s_,a,packed_b_,out);
            next.panel_avx2=true;
            next.isa=41;
            accelerated=true;
        }
#endif
        if(!accelerated){
            for(std::size_t i=0;i<s_.m;++i)
                for(std::size_t panel=0;panel<s_.n/8;++panel){
                    I acc[8]{};
                    const std::int32_t* rhs=
                        packed_b_.data()+panel*s_.k*8;
                    for(std::size_t k=0;k<s_.k;++k){
                        const I x=a[i*s_.k+k];
                        for(unsigned lane=0;lane<8;++lane)
                            acc[lane]+=x*I(rhs[k*8+lane]);
                    }
                    I* dst=out.data()+i*s_.n+panel*8;
                    std::copy_n(acc,8,dst);
                }
        }
        stats=next;
    }
};

class PreparedRight {
    using Engines=std::variant<Panel6RowRight,matrix200::PreparedRight>;
    Shape s_{};
    Route route_=Route::previous200;
    Engines engine_;

    static Route classify(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v201 B shape");
        // Fixed, low-cost PERFORMANCE hint only. Full input range and
        // exact multiplication are proven by the selected engine.
        if(s.m<128||s.k<128||s.n<128||s.n%8)
            return Route::previous200;
        const std::array<std::size_t,4> sampled_rows{
            0,s.k/3,2*s.k/3,s.k-1
        };
        std::array<std::uint64_t,512> signatures{};
        std::fill_n(signatures.begin(),s.n,14695981039346656037ull);
        bool wide=false;
        for(const std::size_t k:sampled_rows){
            for(std::size_t j=0;j<s.n;++j){
                const I x=b[k*s.n+j];
                if(x==0)return Route::previous200;
                wide|=x<-(I(32767))||x>I(32767);
                signatures[j]^=std::uint64_t(x);
                signatures[j]*=1099511628211ull;
            }
        }
        if(!wide)return Route::previous200;
        std::sort(signatures.begin(),signatures.begin()+s.n);
        const auto distinct=std::unique(
            signatures.begin(),signatures.begin()+s.n)-
            signatures.begin();
        return std::size_t(distinct)==s.n?
            Route::wide_panel6row:Route::previous200;
    }
    static Engines make(Shape s,const Values& b,Route selected){
        if(selected==Route::wide_panel6row)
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
        if(route_==Route::wide_panel6row)
            return std::get<0>(engine_).retained_bytes();
        return std::get<1>(engine_).right_payload_bytes();
    }
    static std::size_t workspace_capacity_bytes(
        const Workspace& w)noexcept{
        return w.panel_output.capacity()*sizeof(I)+
               matrix200::PreparedRight::workspace_capacity_bytes(
                   w.legacy);
    }
    const Values& output(const Workspace& w)const noexcept{
        if(route_==Route::wide_panel6row)return w.panel_output;
        return std::get<1>(engine_).output(w.legacy);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2=true)const{
        // When delegating, V200 validates every alias within its own
        // workspace before changing anything. Do not perform its costly
        // nested alias scan twice on every hot multiply.
        if(&a==&w.panel_output||
           (route_==Route::wide_panel6row&&
            (&a==&w.legacy.output||
             matrix200::alias_199(a,w.legacy.legacy))))
            throw std::invalid_argument("v201 A aliases workspace");
        Stats next;
        next.route=route_;
        next.retained_right_payload_bytes=right_payload_bytes();
        if(route_==Route::wide_panel6row){
            std::get<0>(engine_).multiply_into(
                a,w.panel_output,next,allow_avx2);
        }else{
            matrix200::Stats prev;
            std::get<1>(engine_).multiply_into(
                a,w.legacy,prev,allow_avx2);
            next.original_a_reads=prev.original_a_reads;
            next.products=prev.products;
            next.reused_output=prev.reused_output;
            next.panel_avx2=prev.simd;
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
        if(route_==Route::wide_panel6row)
            return std::move(w.panel_output);
        return std::get<1>(engine_).output(w.legacy);
    }
};
} // namespace manti::matrix201
