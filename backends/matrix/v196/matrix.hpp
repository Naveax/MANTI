#pragma once
#include "../v195/matrix.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace manti::matrix196 {
using matrix195::I;
using matrix195::Values;
using matrix195::Shape;

enum class Route : unsigned { periodic4_direct=0, previous195=1 };
struct Workspace {
    Values output;
    matrix195::Workspace legacy;
};
struct Stats {
    Route route=Route::previous195;
    std::size_t original_a_reads=0;
    std::size_t active_b_rows=0;
    std::size_t exact_columns=0;
    std::size_t right_payload_bytes=0;
    std::size_t workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool simd=false,output_reused=false,periodic_proven=false;
};

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
// Exact periodic 4-column B with full signed20 A/B. One broadcast of
// four signed32 B coordinates serves R A rows. 64-bit accumulation is
// bounded by 512*(2^20)^2 = 2^49, with no signed32 accumulation.
template<unsigned R>
__attribute__((target("avx2")))
inline void periodic4_tile(Shape s,const Values& a,
                           const std::vector<std::int32_t>& packed_b,
                           const std::array<std::uint16_t,512>& inner,
                           std::size_t active,Values& output,std::size_t i){
    static_assert(R>=1&&R<=4,"periodic4 row tile");
    __m256i even[R],odd[R];
    for(unsigned row=0;row<R;++row){
        even[row]=_mm256_setzero_si256();
        odd[row]=_mm256_setzero_si256();
    }
    for(std::size_t t=0;t<active;++t){
        const auto four=_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(packed_b.data()+4*t));
        const auto b=_mm256_broadcastsi128_si256(four);
        const auto b_odd=_mm256_srli_epi64(b,32);
        const auto k=inner[t];
        for(unsigned row=0;row<R;++row){
            const auto x=_mm256_set1_epi32(
                static_cast<std::int32_t>(a[(i+row)*s.k+k]));
            even[row]=_mm256_add_epi64(even[row],
                _mm256_mul_epi32(x,b));
            odd[row]=_mm256_add_epi64(odd[row],
                _mm256_mul_epi32(_mm256_srli_epi64(x,32),b_odd));
        }
    }
    for(unsigned row=0;row<R;++row){
        const auto lo=_mm256_unpacklo_epi64(even[row],odd[row]);
        const auto hi=_mm256_unpackhi_epi64(even[row],odd[row]);
        const auto packed=_mm256_permute2x128_si256(lo,hi,0x20);
        I* dst=output.data()+(i+row)*s.n;
        std::size_t j=0;
        for(;j+4<=s.n;j+=4)
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst+j),packed);
        if(j<s.n){
            alignas(32) I tail[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tail),packed);
            for(std::size_t rem=0;j<s.n;++j,++rem)
                dst[j]=tail[rem];
        }
    }
}
__attribute__((target("avx2")))
inline void periodic4_kernel(Shape s,const Values& a,
                            const std::vector<std::int32_t>& packed_b,
                            const std::array<std::uint16_t,512>& inner,
                            std::size_t active,Values& output){
    std::size_t i=0;
    for(;i+4<=s.m;i+=4)
        periodic4_tile<4>(s,a,packed_b,inner,active,output,i);
    for(;i+2<=s.m;i+=2)
        periodic4_tile<2>(s,a,packed_b,inner,active,output,i);
    for(;i<s.m;++i)
        periodic4_tile<1>(s,a,packed_b,inner,active,output,i);
}
#endif

class Periodic4Right {
    Shape s_{};
    std::array<std::uint16_t,512> active_index_{};
    std::size_t active_=0;
    std::vector<std::int32_t> packed_;
    static void validate_a(Shape s,const Values& a){
        if(a.size()!=s.m*s.k)
            throw std::invalid_argument("v196 A shape");
        for(const I v:a)
            if(v<-(I(1)<<20)||v>(I(1)<<20))
                throw std::range_error("v196 A value");
    }
public:
    // Candidate only. No hash or sampling can prove equality.
    static bool exact_candidate(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v196 B shape");
        if(s.n<8||s.k<2)return false;
        // O(k) hint rejection on dense and zero/singleton inputs.
        const std::array<std::size_t,4> rows{
            0,s.k/3,2*s.k/3,s.k-1
        };
        std::size_t sampled_active=0;
        for(std::size_t ix=0;ix<rows.size();++ix){
            if(ix&&rows[ix]==rows[ix-1])continue;
            const auto k=rows[ix];
            bool nonzero=false;
            for(std::size_t j=0;j<4;++j){
                nonzero|=b[k*s.n+j]!=0;
                if(b[k*s.n+j]!=b[k*s.n+j+4])
                    return false;
            }
            sampled_active+=std::size_t(nonzero);
        }
        if(sampled_active<2){
            // Four geometric samples may miss a short nonzero B prefix.
            // Confirm actual support from the first four columns before
            // rejecting, without ever assuming unsampled zeros.
            std::size_t confirmed=0;
            for(std::size_t k=0;k<s.k&&confirmed<2;++k){
                bool active=false;
                for(std::size_t j=0;j<4;++j)
                    active|=(b[k*s.n+j]!=0);
                confirmed+=std::size_t(active);
            }
            if(confirmed<2)return false;
        }
        // The complete test is mandatory and checks every B coordinate.
        // Columns 0..3 must be pairwise DISTINCT across all k.
        std::array<bool,6> different{};
        for(std::size_t k=0;k<s.k;++k){
            for(std::size_t j=4;j<s.n;++j)
                if(b[k*s.n+j]!=b[k*s.n+(j%4)])
                    return false;
            std::size_t pair=0;
            for(std::size_t p=0;p<4;++p)
                for(std::size_t q=p+1;q<4;++q,++pair)
                    different[pair]|=b[k*s.n+p]!=b[k*s.n+q];
        }
        return std::all_of(different.begin(),different.end(),
                           [](bool v){return v;});
    }
    explicit Periodic4Right(Shape s,const Values& b):s_(s){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n||s.n<8)
            throw std::invalid_argument("v196 periodic B shape");
        packed_.reserve(4*s.k);
        for(std::size_t k=0;k<s.k;++k){
            bool nonzero=false;
            for(std::size_t j=0;j<s.n;++j){
                const I v=b[k*s.n+j];
                if(v<-(I(1)<<20)||v>(I(1)<<20))
                    throw std::range_error("v196 B range");
                if(v!=b[k*s.n+(j%4)])
                    throw std::invalid_argument("v196 nonperiodic B");
                nonzero|=(v!=0);
            }
            if(nonzero){
                active_index_[active_++]=std::uint16_t(k);
                for(std::size_t j=0;j<4;++j)
                    packed_.push_back(static_cast<std::int32_t>(
                        b[k*s.n+j]));
            }
        }
        if(active_<2)
            throw std::invalid_argument("v196 insufficient B support");
    }
    std::size_t active_rows()const noexcept{return active_;}
    std::size_t right_payload_bytes()const noexcept{
        return packed_.capacity()*sizeof(std::int32_t);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2)const{
        if(&a==&w.output||&a==&w.legacy.compact||
           &a==&w.legacy.output||&a==&w.legacy.packed_a||
           &a==&w.legacy.legacy.reduced.compact||
           &a==&w.legacy.legacy.reduced.output||
           &a==&w.legacy.legacy.narrow.output||
           &a==&w.legacy.legacy.wide_output)
            throw std::invalid_argument("v196 A aliases output");
        validate_a(s_,a);
        Stats next;
        next.route=Route::periodic4_direct;
        next.original_a_reads=a.size();
        next.active_b_rows=active_;
        next.exact_columns=4;
        next.right_payload_bytes=right_payload_bytes();
        next.products=std::uint64_t(s_.m)*active_*4;
        next.periodic_proven=true;
        next.output_reused=w.output.capacity()>=s_.m*s_.n;
        w.output.resize(s_.m*s_.n);
        bool simd=false;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(allow_avx2&&s_.m*active_*4>=512&&
           matrix172::avx2_available()){
            periodic4_kernel(s_,a,packed_,active_index_,active_,w.output);
            next.simd=true;
            next.isa=36;
            simd=true;
        }
#endif
        if(!simd){
            for(std::size_t i=0;i<s_.m;++i){
                I lanes[4]{};
                for(std::size_t t=0;t<active_;++t){
                    const I x=a[i*s_.k+active_index_[t]];
                    for(std::size_t j=0;j<4;++j)
                        lanes[j]+=x*I(packed_[t*4+j]);
                }
                for(std::size_t j=0;j<s_.n;++j)
                    w.output[i*s_.n+j]=lanes[j%4];
            }
        }
        next.workspace_capacity_bytes=
            (w.output.capacity()+w.legacy.compact.capacity()+
             w.legacy.output.capacity()+w.legacy.packed_a.capacity())*
                sizeof(I)+
            matrix194::PreparedRight::workspace_capacity_bytes(
                w.legacy.legacy);
        st=next;
    }
};

class PreparedRight {
    using Engines=std::variant<Periodic4Right,matrix195::PreparedRight>;
    Shape s_{};
    Route route_=Route::previous195;
    Engines engine_;
    static Route classify(Shape s,const Values& b){
        return Periodic4Right::exact_candidate(s,b)?
            Route::periodic4_direct:Route::previous195;
    }
    static Engines build(Shape s,const Values& b,Route route){
        if(route==Route::periodic4_direct)
            return Engines(std::in_place_index<0>,s,b);
        return Engines(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):
        s_(s),route_(classify(s,b)),engine_(build(s,b,route_)){}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return route_;}
    std::size_t right_payload_bytes()const noexcept{
        if(route_==Route::periodic4_direct)
            return std::get<0>(engine_).right_payload_bytes();
        return std::get<1>(engine_).right_payload_bytes();
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{
        return w.output.capacity()*sizeof(I)+
               matrix195::PreparedRight::workspace_capacity_bytes(w.legacy);
    }
    const Values& output(const Workspace& w)const noexcept{
        if(route_==Route::periodic4_direct)return w.output;
        return std::get<1>(engine_).output(w.legacy);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2=true)const{
        if(&a==&w.output||&a==&w.legacy.compact||
           &a==&w.legacy.output||&a==&w.legacy.packed_a||
           &a==&w.legacy.legacy.reduced.compact||
           &a==&w.legacy.legacy.reduced.output||
           &a==&w.legacy.legacy.narrow.output||
           &a==&w.legacy.legacy.wide_output)
            throw std::invalid_argument("v196 input/workspace alias");
        Stats next;
        next.route=route_;
        next.right_payload_bytes=right_payload_bytes();
        if(route_==Route::periodic4_direct){
            std::get<0>(engine_).multiply_into(a,w,next,allow_avx2);
        }else{
            matrix195::Stats inner;
            std::get<1>(engine_).multiply_into(a,w.legacy,inner,allow_avx2);
            next.original_a_reads=inner.original_a_reads;
            next.active_b_rows=inner.active_b_rows;
            next.exact_columns=inner.exact_unique_columns;
            next.products=inner.products;
            next.isa=inner.isa;
            next.simd=inner.compact_simd||inner.wide_avx2;
            next.output_reused=inner.output_reused;
        }
        next.workspace_capacity_bytes=workspace_capacity_bytes(w);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,bool allow_avx2=true)const{
        Workspace w;
        multiply_into(a,w,st,allow_avx2);
        if(route_==Route::periodic4_direct)
            return std::move(w.output);
        return std::get<1>(engine_).output(w.legacy);
    }
};
} // namespace manti::matrix196
