#pragma once
#include "../v194/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace manti::matrix195 {
using matrix194::I;
using matrix194::Values;
using matrix194::Shape;

enum class Route : unsigned { exact_compact_columns=0, previous194=1 };
struct Classification {
    Route chosen=Route::previous194;
    std::size_t sampled_nonzero_rows=0;
    std::size_t sampled_column_signatures=0;
};
struct Workspace {
    Values compact;
    Values output;
    Values packed_a; // allocated only for compressed inner B support
    matrix194::Workspace legacy;
};
struct Stats {
    Route route=Route::previous194;
    std::size_t original_a_reads=0;
    std::size_t active_b_rows=0;
    std::size_t exact_unique_columns=0;
    std::size_t retained_right_bytes=0;
    std::size_t workspace_capacity_bytes=0;
    std::uint64_t products=0;
    unsigned isa=0;
    bool output_reused=false, columns_reconstructed=false;
    bool wide_avx2=false, compact_optimized=false, compact_simd=false;
};

// Four exact unique B columns fit one AVX2 128-bit B load. Process four
// A rows against that one load, with all accumulators signed64. This
// optimization is separate from (and never replaces) V178 equality proof.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
template<unsigned R>
__attribute__((target("avx2")))
inline void compact4_tile(Shape s,const Values& a,
                          const std::vector<std::int32_t>& b,
                          Values& out,std::size_t i){
    static_assert(R>=1&&R<=4,"compact4 row tile");
    __m256i even[R],odd[R];
    for(unsigned row=0;row<R;++row){
        even[row]=_mm256_setzero_si256();
        odd[row]=_mm256_setzero_si256();
    }
    for(std::size_t k=0;k<s.k;++k){
        const auto four=_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(b.data()+4*k));
        const auto y=_mm256_broadcastsi128_si256(four);
        const auto yodd=_mm256_srli_epi64(y,32);
        for(unsigned row=0;row<R;++row){
            const auto x=_mm256_set1_epi32(
                static_cast<std::int32_t>(a[(i+row)*s.k+k]));
            even[row]=_mm256_add_epi64(even[row],
                _mm256_mul_epi32(x,y));
            odd[row]=_mm256_add_epi64(odd[row],
                _mm256_mul_epi32(_mm256_srli_epi64(x,32),yodd));
        }
    }
    for(unsigned row=0;row<R;++row){
        const auto lo=_mm256_unpacklo_epi64(even[row],odd[row]);
        const auto hi=_mm256_unpackhi_epi64(even[row],odd[row]);
        const auto exact=_mm256_permute2x128_si256(lo,hi,0x20);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(out.data()+(i+row)*4),exact);
    }
}
__attribute__((target("avx2")))
inline void compact4_avx2(Shape s,const Values& a,
                         const std::vector<std::int32_t>& b,
                         Values& out){
    std::size_t i=0;
    for(;i+4<=s.m;i+=4)
        compact4_tile<4>(s,a,b,out,i);
    for(;i+2<=s.m;i+=2)
        compact4_tile<2>(s,a,b,out,i);
    for(;i<s.m;++i)
        compact4_tile<1>(s,a,b,out,i);
}
#endif

// Retain only exact nonzero B rows and exact distinct columns.
// Full equality is proven by V178 refined_axis; hash collisions and
// budget exhaustion are conservative and cannot merge unlike columns.
class CompactColumns {
    Shape s_{};
    std::array<std::uint16_t,512> inner_{};
    std::array<std::uint16_t,512> column_ids_{};
    std::size_t active_=0,cols_=0;
    std::vector<std::int32_t> packed_;
    static void validate_a(Shape s,const Values& a){
        if(a.size()!=s.m*s.k)
            throw std::invalid_argument("v195 A shape");
        for(I x:a)
            if(x<-(I(1)<<20)||x>(I(1)<<20))
                throw std::range_error("v195 A range");
    }
public:
    CompactColumns(Shape s,const Values& b):s_(s){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v195 B shape");
        for(std::size_t k=0;k<s.k;++k){
            bool nonzero=false;
            for(std::size_t j=0;j<s.n;++j){
                const I x=b[k*s.n+j];
                if(x<-(I(1)<<20)||x>(I(1)<<20))
                    throw std::range_error("v195 B range");
                nonzero|=(x!=0);
            }
            if(nonzero)inner_[active_++]=std::uint16_t(k);
        }
        if(!active_){
            // No B products; all original A values must still be valid.
            cols_=1;
            std::fill_n(column_ids_.begin(),s.n,std::uint16_t{0});
            return;
        }
        auto axis=matrix178::refined_axis(
            s.n,active_,
            [&](std::size_t j,std::size_t t){
                return b[std::size_t(inner_[t])*s.n+j];
            });
        cols_=axis.size;
        std::copy_n(axis.ids.begin(),s.n,column_ids_.begin());
        packed_.resize(active_*cols_);
        for(std::size_t t=0;t<active_;++t)
            for(std::size_t j=0;j<cols_;++j)
                packed_[t*cols_+j]=static_cast<std::int32_t>(
                    b[std::size_t(inner_[t])*s.n+axis.reps[j]]);
    }
    std::size_t active_rows()const noexcept{return active_;}
    std::size_t unique_columns()const noexcept{return cols_;}
    std::size_t retained_bytes()const noexcept{
        return packed_.capacity()*sizeof(std::int32_t);
    }
    void multiply_into(const Values& a,Values& compact,Values& output,
                       Values& packed_a,Stats& stats,
                       bool allow_avx2)const{
        if(&a==&compact||&a==&output||&a==&packed_a||
           &compact==&output||&compact==&packed_a||
           &output==&packed_a)
            throw std::invalid_argument("v195 A/workspace alias");
        validate_a(s_,a);
        Stats next=stats;
        next.original_a_reads=a.size();
        next.active_b_rows=active_;
        next.exact_unique_columns=cols_;
        next.products=std::uint64_t(s_.m)*active_*cols_;
        bool simd=false;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        simd=allow_avx2&&active_>1&&
             ((cols_>=8&&
               std::uint64_t(s_.m)*active_*cols_>=32768)||
              (cols_==4&&
               std::uint64_t(s_.m)*active_*cols_>=8192))&&
             matrix172::avx2_available();
#endif
        next.output_reused=output.capacity()>=s_.m*s_.n &&
            (cols_==s_.n||cols_==1||
             compact.capacity()>=s_.m*cols_) &&
            (!simd||active_==s_.k||
             packed_a.capacity()>=s_.m*active_);
        next.columns_reconstructed=cols_<s_.n;
        next.compact_optimized=true;
        output.resize(s_.m*s_.n);
        if(!active_){
            std::fill(output.begin(),output.end(),I{0});
        }else if(cols_==1){
            // Reconstruct one scalar per row without a temporary vector.
            for(std::size_t i=0;i<s_.m;++i){
                I sum=0;
                for(std::size_t t=0;t<active_;++t)
                    sum+=a[i*s_.k+inner_[t]]*I(packed_[t]);
                std::fill_n(output.data()+i*s_.n,s_.n,sum);
            }
        }else{
            auto& tmp=cols_==s_.n?output:compact;
            tmp.resize(s_.m*cols_);
            if(simd){
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
                // No A packing when every original B inner row is active.
                const Values* left=&a;
                if(active_!=s_.k){
                    packed_a.resize(s_.m*active_);
                    for(std::size_t i=0;i<s_.m;++i)
                        for(std::size_t t=0;t<active_;++t)
                            packed_a[i*active_+t]=
                                a[i*s_.k+inner_[t]];
                    left=&packed_a;
                }
                if(cols_==4)
                    compact4_avx2({s_.m,active_,4},*left,packed_,tmp);
                else
                    matrix194::wide32_avx2(
                        {s_.m,active_,cols_},*left,packed_,tmp);
                next.compact_simd=true;
                next.isa=32;
#endif
            }else{
                std::fill(tmp.begin(),tmp.end(),I{0});
                for(std::size_t i=0;i<s_.m;++i){
                    I* dst=tmp.data()+i*cols_;
                    for(std::size_t t=0;t<active_;++t){
                        const I x=a[i*s_.k+inner_[t]];
                        const auto* rhs=packed_.data()+t*cols_;
                        for(std::size_t j=0;j<cols_;++j)
                            dst[j]+=x*I(rhs[j]);
                    }
                }
            }
            if(cols_<s_.n)
                for(std::size_t i=0;i<s_.m;++i)
                    for(std::size_t j=0;j<s_.n;++j)
                        output[i*s_.n+j]=
                            tmp[i*cols_+column_ids_[j]];
        }
        stats=next;
    }
};

// An O(k+n) sample only picks between a new exact-column path and
// the V194 proven structural, narrow B and tiled signed20-wide paths.
// The selected engine subsequently validates the ENTIRE original B.
class PreparedRight {
    using Engines=std::variant<CompactColumns,matrix194::PreparedRight>;
    Shape s_{};
    Classification cls_{};
    Engines engine_;

    static Classification classify(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||
           b.size()!=s.k*s.n)
            throw std::invalid_argument("v195 B shape");
        Classification result;
        if(s.n<8)return result;
        std::array<std::size_t,4> sample_rows{
            0,s.k/3,(2*s.k)/3,s.k-1
        };
        std::array<std::size_t,4> sample_columns{
            0,s.n/3,(2*s.n)/3,s.n-1
        };
        for(std::size_t k=0;k<s.k;++k){
            bool active=false;
            for(auto j:sample_columns)
                active|=b[k*s.n+j]!=0;
            result.sampled_nonzero_rows+=std::size_t(active);
        }
        std::array<std::uint64_t,512> signatures{};
        std::fill_n(signatures.begin(),s.n,14695981039346656037ull);
        for(auto k:sample_rows)
            for(std::size_t j=0;j<s.n;++j){
                signatures[j]^=std::uint64_t(b[k*s.n+j]);
                signatures[j]*=1099511628211ull;
            }
        std::sort(signatures.begin(),signatures.begin()+s.n);
        result.sampled_column_signatures=std::size_t(
            std::unique(signatures.begin(),signatures.begin()+s.n)-
            signatures.begin());
        if(result.sampled_nonzero_rows>1 &&
           std::uint64_t(result.sampled_column_signatures)*4<=s.n)
            result.chosen=Route::exact_compact_columns;
        return result;
    }
    static Engines construct(Shape s,const Values& b,Route route){
        if(route==Route::exact_compact_columns)
            return Engines(std::in_place_index<0>,s,b);
        return Engines(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):
        s_(s),cls_(classify(s,b)),
        engine_(construct(s,b,cls_.chosen)) {}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return cls_.chosen;}
    Classification classification()const noexcept{return cls_;}
    std::size_t right_payload_bytes()const noexcept{
        if(route()==Route::exact_compact_columns)
            return std::get<0>(engine_).retained_bytes();
        return std::get<1>(engine_).right_payload_bytes();
    }
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{
        return (w.compact.capacity()+w.output.capacity()+
                w.packed_a.capacity())*sizeof(I)+
               matrix194::PreparedRight::workspace_capacity_bytes(w.legacy);
    }
    const Values& output(const Workspace& w)const noexcept{
        return route()==Route::exact_compact_columns?
            w.output:std::get<1>(engine_).output(w.legacy);
    }
    void multiply_into(const Values& a,Workspace& w,Stats& st,
                       bool allow_avx2=true)const{
        if(&a==&w.compact||&a==&w.output||&a==&w.packed_a||
           &a==&w.legacy.reduced.compact||
           &a==&w.legacy.reduced.output||
           &a==&w.legacy.narrow.output||
           &a==&w.legacy.wide_output)
            throw std::invalid_argument("v195 A aliases workspace");
        Stats next;
        next.route=route();
        next.retained_right_bytes=right_payload_bytes();
        if(route()==Route::exact_compact_columns){
            std::get<0>(engine_).multiply_into(
                a,w.compact,w.output,w.packed_a,next,allow_avx2);
        }else{
            matrix194::Stats inner;
            std::get<1>(engine_).multiply_into(a,w.legacy,inner,allow_avx2);
            next.original_a_reads=inner.original_a_reads;
            next.products=inner.products;
            next.output_reused=inner.output_reused;
            next.wide_avx2=inner.wide_avx2;
            next.isa=inner.isa;
        }
        next.workspace_capacity_bytes=workspace_capacity_bytes(w);
        st=next;
    }
    Values multiply(const Values& a,Stats& st,bool allow_avx2=true)const{
        Workspace w;
        multiply_into(a,w,st,allow_avx2);
        return output(w);
    }
};
} // namespace manti::matrix195
