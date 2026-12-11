#pragma once
#include "../v196/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace manti::matrix197 {
using matrix196::I;
using matrix196::Values;
using matrix196::Shape;

enum class Route : unsigned { zero_b=0, singleton_b=1, sparse_stream=2, previous196=3 };
struct Classification {
    Route selected=Route::previous196;
    std::array<std::uint16_t,512> support{};
    std::size_t active_b_rows=0;
    I max_b=0;
};
struct Workspace {
    Values output;
    matrix196::Workspace legacy;
};
struct Stats {
    Route route=Route::previous196;
    std::size_t original_a_reads=0;
    std::size_t active_b_rows=0;
    std::size_t retained_right_payload_bytes=0;
    std::size_t workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool sparse_avx2=false, reused_output=false, exact_support=false;
};

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
template<unsigned R>
__attribute__((target("avx2")))
inline void sparse_tile(Shape s,const Values& a,
                        const std::vector<std::int32_t>& b,
                        const std::array<std::uint16_t,512>& support,
                        std::size_t active,Values& output,std::size_t i){
    static_assert(R>=1&&R<=4,"support row tile");
    std::size_t j=0;
    for(;j+8<=s.n;j+=8){
        __m256i even[R],odd[R];
        for(unsigned row=0;row<R;++row){
            even[row]=_mm256_setzero_si256();
            odd[row]=_mm256_setzero_si256();
        }
        for(std::size_t t=0;t<active;++t){
            // One compact B load serves up to four different A rows.
            // Original A is indexed directly, never copied or packed.
            const auto y=_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(b.data()+t*s.n+j));
            const auto y_odd=_mm256_srli_epi64(y,32);
            const std::size_t k=support[t];
            for(unsigned row=0;row<R;++row){
                const auto x=_mm256_set1_epi32(
                    static_cast<std::int32_t>(a[(i+row)*s.k+k]));
                even[row]=_mm256_add_epi64(even[row],
                    _mm256_mul_epi32(x,y));
                odd[row]=_mm256_add_epi64(odd[row],
                    _mm256_mul_epi32(_mm256_srli_epi64(x,32),y_odd));
            }
        }
        for(unsigned row=0;row<R;++row){
            const auto lo=_mm256_unpacklo_epi64(even[row],odd[row]);
            const auto hi=_mm256_unpackhi_epi64(even[row],odd[row]);
            const auto first=_mm256_permute2x128_si256(lo,hi,0x20);
            const auto second=_mm256_permute2x128_si256(lo,hi,0x31);
            I* dst=output.data()+(i+row)*s.n+j;
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst),first);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst+4),second);
        }
    }
    for(;j<s.n;++j){
        for(unsigned row=0;row<R;++row){
            I sum=0;
            for(std::size_t t=0;t<active;++t)
                sum+=a[(i+row)*s.k+support[t]]*I(b[t*s.n+j]);
            output[(i+row)*s.n+j]=sum;
        }
    }
}
__attribute__((target("avx2")))
inline void sparse_avx2(Shape s,const Values& a,
                        const std::vector<std::int32_t>& b,
                        const std::array<std::uint16_t,512>& support,
                        std::size_t active,Values& output){
    std::size_t i=0;
    for(;i+4<=s.m;i+=4)
        sparse_tile<4>(s,a,b,support,active,output,i);
    for(;i+2<=s.m;i+=2)
        sparse_tile<2>(s,a,b,support,active,output,i);
    for(;i<s.m;++i)
        sparse_tile<1>(s,a,b,support,active,output,i);
}
#endif

class SupportRight {
    Shape s_{};
    Classification cls_{};
    std::vector<std::int32_t> packed_b_;
    static void validate_a(Shape s,const Values& a){
        if(a.size()!=s.m*s.k)
            throw std::invalid_argument("v197 A shape");
        for(I x:a)
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v197 A magnitude");
    }
public:
    SupportRight(Shape s,const Values& b,const Classification& cls):
        s_(s),cls_(cls){
        if(cls_.selected==Route::previous196)
            throw std::logic_error("v197 invalid support route");
        packed_b_.reserve(cls_.active_b_rows*s.n);
        for(std::size_t t=0;t<cls_.active_b_rows;++t){
            const std::size_t k=cls_.support[t];
            for(std::size_t j=0;j<s.n;++j)
                packed_b_.push_back(static_cast<std::int32_t>(
                    b[k*s.n+j]));
        }
    }
    std::size_t right_payload_bytes()const noexcept{
        return packed_b_.capacity()*sizeof(std::int32_t);
    }
    Route route()const noexcept{return cls_.selected;}
    std::size_t active()const noexcept{return cls_.active_b_rows;}
    void multiply_into(const Values& a,Values& out,Stats& st,
                       bool allow_avx2=true)const {
        if(&a==&out)
            throw std::invalid_argument("v197 A/output alias");
        validate_a(s_,a);
        Stats next;
        next.route=cls_.selected;
        next.exact_support=true;
        next.original_a_reads=a.size();
        next.active_b_rows=cls_.active_b_rows;
        next.retained_right_payload_bytes=right_payload_bytes();
        next.products=std::uint64_t(s_.m)*cls_.active_b_rows*s_.n;
        next.reused_output=out.capacity()>=s_.m*s_.n;
        out.resize(s_.m*s_.n);
        if(cls_.selected==Route::zero_b){
            std::fill(out.begin(),out.end(),I{0});
        }else if(cls_.selected==Route::singleton_b){
            const std::size_t k=cls_.support[0];
            for(std::size_t i=0;i<s_.m;++i){
                const I x=a[i*s_.k+k];
                I* dst=out.data()+i*s_.n;
                for(std::size_t j=0;j<s_.n;++j)
                    dst[j]=x*I(packed_b_[j]);
            }
        }else{
            bool used=false;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
            if(allow_avx2&&s_.n>=8&&
               std::uint64_t(s_.m)*cls_.active_b_rows*s_.n>=8192&&
               matrix172::avx2_available()){
                sparse_avx2(s_,a,packed_b_,cls_.support,
                            cls_.active_b_rows,out);
                next.sparse_avx2=true;
                next.isa=37;
                used=true;
            }
#endif
            if(!used){
                for(std::size_t i=0;i<s_.m;++i){
                    I* dst=out.data()+i*s_.n;
                    std::fill_n(dst,s_.n,I{0});
                    for(std::size_t t=0;t<cls_.active_b_rows;++t){
                        const I x=a[i*s_.k+cls_.support[t]];
                        const std::int32_t* rhs=
                            packed_b_.data()+t*s_.n;
                        for(std::size_t j=0;j<s_.n;++j)
                            dst[j]+=x*I(rhs[j]);
                    }
                }
            }
        }
        st=next;
    }
};

class PreparedRight {
    using Engines=std::variant<SupportRight,matrix196::PreparedRight>;
    Shape s_{};
    Classification cls_{};
    Engines engine_;
    static Classification classify(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||
           s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v197 B shape");
        Classification c;
        // One exact full-B pass. It performs the complete magnitude check
        // and *proves* support rows: no sample or hash decides zero/sparse.
        for(std::size_t k=0;k<s.k;++k){
            bool nonzero=false;
            for(std::size_t j=0;j<s.n;++j){
                const I x=b[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))
                    throw std::range_error("v197 B magnitude");
                c.max_b=std::max(c.max_b,x<0?-x:x);
                nonzero|=(x!=0);
            }
            if(nonzero)
                c.support[c.active_b_rows++]=std::uint16_t(k);
        }
        if(c.active_b_rows==0)
            c.selected=Route::zero_b;
        else if(c.active_b_rows==1)
            c.selected=Route::singleton_b;
        else if(c.active_b_rows*4<=s.k&&s.k>=8&&
                s.n>=32&&s.m>=32&&
                std::uint64_t(s.m)*s.n>=2048&&
                std::uint64_t(s.m)*s.n<=4096){
            // Workload eligibility is fixed from B support + shape only.
            // The output vector fits 32 KiB. Larger support/dimensions
            // keep the proven V196 dense/reduction route.
            // Do NOT replace V196's stronger exact-periodic SIMD path.
            // A periodic hint is not proof; the full V196 check is.
            if(!matrix196::Periodic4Right::exact_candidate(s,b))
                c.selected=Route::sparse_stream;
        }
        return c;
    }
    static Engines build(Shape s,const Values& b,
                         const Classification& c){
        if(c.selected==Route::previous196)
            return Engines(std::in_place_index<1>,s,b);
        return Engines(std::in_place_index<0>,s,b,c);
    }
public:
    PreparedRight(Shape s,const Values& b):
        s_(s),cls_(classify(s,b)),
        engine_(build(s,b,cls_)){}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return cls_.selected;}
    std::size_t right_payload_bytes()const noexcept{
        if(route()==Route::previous196)
            return std::get<1>(engine_).right_payload_bytes();
        return std::get<0>(engine_).right_payload_bytes();
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{
        return w.output.capacity()*sizeof(I)+
               matrix196::PreparedRight::workspace_capacity_bytes(w.legacy);
    }
    const Values& output(const Workspace& w)const noexcept{
        if(route()==Route::previous196)
            return std::get<1>(engine_).output(w.legacy);
        return w.output;
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2=true)const{
        if(&a==&w.output||
           &a==&w.legacy.output||
           &a==&w.legacy.legacy.compact||
           &a==&w.legacy.legacy.output||
           &a==&w.legacy.legacy.packed_a||
           &a==&w.legacy.legacy.legacy.reduced.compact||
           &a==&w.legacy.legacy.legacy.reduced.output||
           &a==&w.legacy.legacy.legacy.narrow.output||
           &a==&w.legacy.legacy.legacy.wide_output)
            throw std::invalid_argument("v197 A/workspace alias");
        Stats next;
        if(route()==Route::previous196){
            matrix196::Stats old;
            std::get<1>(engine_).multiply_into(a,w.legacy,old,allow_avx2);
            next.original_a_reads=old.original_a_reads;
            next.active_b_rows=old.active_b_rows;
            next.products=old.products;
            next.isa=old.isa;
            next.reused_output=old.output_reused;
        }else{
            std::get<0>(engine_).multiply_into(a,w.output,next,allow_avx2);
        }
        next.route=route();
        next.retained_right_payload_bytes=right_payload_bytes();
        next.workspace_capacity_bytes=workspace_capacity_bytes(w);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,bool allow_avx2=true)const{
        Workspace w;
        multiply_into(a,w,st,allow_avx2);
        if(route()==Route::previous196)
            return std::get<1>(engine_).output(w.legacy);
        return std::move(w.output);
    }
};
} // namespace manti::matrix197
