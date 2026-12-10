#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include <utility>
#include <cstring>
#include <array>
#include <limits>
#include "../v166/matrix.hpp"
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MANTI_MATRIX172_AVX2 1
#else
#define MANTI_MATRIX172_AVX2 0
#endif
namespace manti::matrix172 {
using I=std::int64_t;
using Values=std::vector<I>;
constexpr std::size_t max_dim=512;
constexpr I limit=I(1)<<20;
struct Shape{
    std::size_t m,k,n;
    bool operator==(const Shape& b)const noexcept{return m==b.m&&k==b.k&&n==b.n;}
};
inline void validate(Shape s,const Values& a,const Values& b){
    if(!s.m||!s.k||!s.n||s.m>max_dim||s.k>max_dim||s.n>max_dim||a.size()!=s.m*s.k||b.size()!=s.k*s.n)
        throw std::invalid_argument("matrix shape");
    for(const auto* v:{&a,&b})for(auto x:*v)if(x< -limit||x>limit)throw std::range_error("matrix value");
}
// All accepted inputs have magnitude <= 2^20 and k <= 512.
// Full dot <= 2^49; delta <= 2^21; sequential delta intermediates
// bounded by |AB| + 2*k*2^41 <= 5*2^49 < 2^63.
inline Values full_unchecked(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k){
        const I x=a[i*s.k+k];
        for(std::size_t j=0;j<s.n;++j)c[i*s.n+j]+=x*b[k*s.n+j];
    }
    return c;
}
inline Values full(Shape s,const Values& a,const Values& b){
    validate(s,a,b);return full_unchecked(s,a,b);
}
inline Values transposed(Shape s,const Values& a,const Values& b){
    validate(s,a,b);Values bt(s.k*s.n),c(s.m*s.n);
    for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)bt[j*s.k+k]=b[k*s.n+j];
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        I x=0;for(std::size_t k=0;k<s.k;++k)x+=a[i*s.k+k]*bt[j*s.k+k];c[i*s.n+j]=x;
    }
    return c;
}
// Additional full control: tiled row-major exact multiplication.
inline Values blocked(Shape s,const Values& a,const Values& b){
    validate(s,a,b);Values c(s.m*s.n);
    constexpr std::size_t tile=32;
    for(std::size_t ii=0;ii<s.m;ii+=tile)
        for(std::size_t kk=0;kk<s.k;kk+=tile)
            for(std::size_t jj=0;jj<s.n;jj+=tile)
                for(std::size_t i=ii;i<std::min(ii+tile,s.m);++i)
                    for(std::size_t k=kk;k<std::min(kk+tile,s.k);++k){
                        const I x=a[i*s.k+k];
                        for(std::size_t j=jj;j<std::min(jj+tile,s.n);++j)c[i*s.n+j]+=x*b[k*s.n+j];
                    }
    return c;
}
// Pack validated signed20-magnitude inputs without information loss.
// Each 64-bit product fits 2^40, each dot <= 2^49. Both even and odd
// 32-bit lanes are multiplied as signed values and accumulated in i64.
inline bool avx2_available() noexcept{
#if MANTI_MATRIX172_AVX2
    static const bool available=__builtin_cpu_supports("avx2");
    return available;
#else
    return false;
#endif
}
using Packed=std::vector<std::int32_t>;
inline void scalar_dots(Shape s,const Packed& a,const Packed& bt,Values& c){
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        I sum=0;
        for(std::size_t k=0;k<s.k;++k)sum+=I(a[i*s.k+k])*I(bt[j*s.k+k]);
        c[i*s.n+j]=sum;
    }
}
#if MANTI_MATRIX172_AVX2
__attribute__((target("avx2"))) inline void avx2_dots(Shape s,const Packed& a,const Packed& bt,Values& c){
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        const auto* x=a.data()+i*s.k;
        const auto* y=bt.data()+j*s.k;
        auto even=_mm256_setzero_si256(),odd=_mm256_setzero_si256();
        std::size_t k=0;
        for(;k+8<=s.k;k+=8){
            const auto u=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+k));
            const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y+k));
            even=_mm256_add_epi64(even,_mm256_mul_epi32(u,v));
            odd=_mm256_add_epi64(odd,_mm256_mul_epi32(_mm256_srli_epi64(u,32),_mm256_srli_epi64(v,32)));
        }
        alignas(32) I lanes[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes),_mm256_add_epi64(even,odd));
        I sum=lanes[0]+lanes[1]+lanes[2]+lanes[3];
        for(;k<s.k;++k)sum+=I(x[k])*I(y[k]);
        c[i*s.n+j]=sum;
    }
}
#endif
inline Values packed_unchecked(Shape s,const Values& a,const Values& b,bool allow_avx2,unsigned& isa){
    Packed pa(a.size()),bt(b.size());
    for(std::size_t i=0;i<a.size();++i)pa[i]=static_cast<std::int32_t>(a[i]);
    for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)bt[j*s.k+k]=static_cast<std::int32_t>(b[k*s.n+j]);
    Values c(s.m*s.n);
#if MANTI_MATRIX172_AVX2
    if(allow_avx2&&s.k>=8&&avx2_available()){
        avx2_dots(s,pa,bt,c);isa=2;return c;
    }
#else
    (void)allow_avx2;
#endif
    scalar_dots(s,pa,bt,c);isa=1;return c;
}
inline Values packed(Shape s,const Values& a,const Values& b,bool allow_avx2,unsigned& isa){
    validate(s,a,b);return packed_unchecked(s,a,b,allow_avx2,isa);
}
// Called only for validated matrices. Exclude -32768 deliberately so
// even the individual signed16 pair multiply-add cannot wrap signed32.
// k*max|A|*max|B| bounds every partial sum, including each SIMD lane.
inline bool narrow_eligible(Shape s,const Values& a,const Values& b,bool lane=false)noexcept{
    I ma=0,mb=0;
    for(auto x:a){const I v=x<0?-x:x;if(v>32767)return false;ma=std::max(ma,v);}
    for(auto x:b){const I v=x<0?-x:x;if(v>32767)return false;mb=std::max(mb,v);}
    // A VPMADDWD lane receives exactly two products per full vector.
    // Scalar remainder and horizontal reduction already use int64.
    // Only use this weaker bound for the AVX2 kernel, never i32 scalar.
    const I terms=lane?I(2*(s.k/16)):I(s.k);
    return terms*ma*mb<=std::numeric_limits<std::int32_t>::max();
}
using Narrow=std::vector<std::int16_t>;
inline void narrow_scalar(Shape s,const Narrow& a,const Narrow& bt,Values& c){
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        std::int32_t sum=0;
        for(std::size_t k=0;k<s.k;++k)sum+=std::int32_t(a[i*s.k+k])*std::int32_t(bt[j*s.k+k]);
        c[i*s.n+j]=sum;
    }
}
#if MANTI_MATRIX172_AVX2
__attribute__((target("avx2"))) inline void narrow_avx2(Shape s,const Narrow& a,const Narrow& bt,Values& c){
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        const auto* x=a.data()+i*s.k;
        const auto* y=bt.data()+j*s.k;
        auto sum=_mm256_setzero_si256();
        std::size_t k=0;
        for(;k+16<=s.k;k+=16){
            const auto u=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+k));
            const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y+k));
            sum=_mm256_add_epi32(sum,_mm256_madd_epi16(u,v));
        }
        alignas(32) std::int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes),sum);
        I total=0;for(auto v:lanes)total+=v;
        for(;k<s.k;++k)total+=I(x[k])*I(y[k]);
        c[i*s.n+j]=total;
    }
}
// A 2x2 tile shares two A rows and two transposed B rows. All
// lanes obey the same global signed32 magnitude proof as V167.
template<unsigned R,unsigned C>
__attribute__((target("avx2"))) inline void narrow_tile(Shape s,const Narrow& a,const Narrow& bt,Values& out,std::size_t i,std::size_t j){
    __m256i acc[R][C];
    for(unsigned x=0;x<R;++x)for(unsigned y=0;y<C;++y)acc[x][y]=_mm256_setzero_si256();
    std::size_t k=0;
    for(;k+16<=s.k;k+=16){
        __m256i u[R],v[C];
        for(unsigned x=0;x<R;++x)u[x]=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.data()+(i+x)*s.k+k));
        for(unsigned y=0;y<C;++y)v[y]=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bt.data()+(j+y)*s.k+k));
        for(unsigned x=0;x<R;++x)for(unsigned y=0;y<C;++y)
            acc[x][y]=_mm256_add_epi32(acc[x][y],_mm256_madd_epi16(u[x],v[y]));
    }
    for(unsigned x=0;x<R;++x)for(unsigned y=0;y<C;++y){
        alignas(32) std::int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes),acc[x][y]);
        I total=0;for(auto v:lanes)total+=v;
        for(std::size_t t=k;t<s.k;++t)total+=I(a[(i+x)*s.k+t])*I(bt[(j+y)*s.k+t]);
        out[(i+x)*s.n+j+y]=total;
    }
}
__attribute__((target("avx2"))) inline void narrow_tiled(Shape s,const Narrow& a,const Narrow& bt,Values& c){
    std::size_t i=0;
    for(;i+1<s.m;i+=2){
        std::size_t j=0;for(;j+1<s.n;j+=2)narrow_tile<2,2>(s,a,bt,c,i,j);
        if(j<s.n)narrow_tile<2,1>(s,a,bt,c,i,j);
    }
    if(i<s.m){
        std::size_t j=0;for(;j+1<s.n;j+=2)narrow_tile<1,2>(s,a,bt,c,i,j);
        if(j<s.n)narrow_tile<1,1>(s,a,bt,c,i,j);
    }
}
#endif
inline Values narrow_unchecked(Shape s,const Values& a,const Values& b,bool allow_avx2,unsigned& isa,bool unified=false,bool tile=false,bool lane=false){
    const bool lane_active=lane&&allow_avx2&&s.k>=16&&avx2_available();
    if(!narrow_eligible(s,a,b,lane_active)){
        if(unified)return manti::matrix166::outer_unchecked({s.m,s.k,s.n},a,b,allow_avx2,isa);
        return packed_unchecked(s,a,b,allow_avx2,isa);
    }
    Narrow pa(a.size()),bt(b.size());
    for(std::size_t i=0;i<a.size();++i)pa[i]=static_cast<std::int16_t>(a[i]);
    for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)bt[j*s.k+k]=static_cast<std::int16_t>(b[k*s.n+j]);
    Values c(s.m*s.n);
#if MANTI_MATRIX172_AVX2
    if(allow_avx2&&s.k>=16&&avx2_available()){
        if(tile){narrow_tiled(s,pa,bt,c);isa=6;return c;}
        narrow_avx2(s,pa,bt,c);isa=lane_active?7u:5u;return c;
    }
#else
    (void)allow_avx2;(void)tile;
#endif
    narrow_scalar(s,pa,bt,c);isa=4;return c;
}
inline Values narrow(Shape s,const Values& a,const Values& b,bool allow_avx2,unsigned& isa){
    validate(s,a,b);return narrow_unchecked(s,a,b,allow_avx2,isa);
}
inline Values unified(Shape s,const Values& a,const Values& b,bool tile,unsigned& isa){
    validate(s,a,b);return narrow_unchecked(s,a,b,true,isa,true,tile);
}
inline Values lane_dot(Shape s,const Values& a,const Values& b,bool lane,unsigned& isa){
    validate(s,a,b);return narrow_unchecked(s,a,b,true,isa,true,false,lane);
}
// At most floor(INT32_MAX/(2*ma*mb)) complete vectors per chunk.
// Widen signed lanes before adding the next chunk. Each wide lane
// sums a disjoint subset of at most k products, bounded by 2^49.
#if MANTI_MATRIX172_AVX2
__attribute__((target("avx2"))) inline void chunk_avx2(Shape s,const Narrow& a,const Narrow& bt,Values& c,std::size_t budget){
    const std::size_t blocks=s.k/16;
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        const auto* x=a.data()+i*s.k;const auto* y=bt.data()+j*s.k;
        auto wide=_mm256_setzero_si256();
        for(std::size_t block=0;block<blocks;){
            const auto end=std::min(block+budget,blocks);
            auto narrow_sum=_mm256_setzero_si256();
            for(;block<end;++block){
                const auto u=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+16*block));
                const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y+16*block));
                narrow_sum=_mm256_add_epi32(narrow_sum,_mm256_madd_epi16(u,v));
            }
            const auto lo=_mm256_cvtepi32_epi64(_mm256_castsi256_si128(narrow_sum));
            const auto hi=_mm256_cvtepi32_epi64(_mm256_extracti128_si256(narrow_sum,1));
            wide=_mm256_add_epi64(wide,_mm256_add_epi64(lo,hi));
        }
        alignas(32) I lanes[4];_mm256_store_si256(reinterpret_cast<__m256i*>(lanes),wide);
        I total=lanes[0]+lanes[1]+lanes[2]+lanes[3];
        for(std::size_t k=blocks*16;k<s.k;++k)total+=I(x[k])*I(y[k]);
        c[i*s.n+j]=total;
    }
}
#endif
inline Values chunk_unchecked(Shape s,const Values& a,const Values& b,bool allow_avx2,unsigned& isa){
#if MANTI_MATRIX172_AVX2
    if(allow_avx2&&s.k>=16&&avx2_available()){
        I ma=0,mb=0;
        for(auto x:a){const I v=x<0?-x:x;if(v>32767)return manti::matrix166::outer_unchecked({s.m,s.k,s.n},a,b,true,isa);ma=std::max(ma,v);}
        for(auto x:b){const I v=x<0?-x:x;if(v>32767)return manti::matrix166::outer_unchecked({s.m,s.k,s.n},a,b,true,isa);mb=std::max(mb,v);}
        const I pair=2*ma*mb;const auto blocks=s.k/16;
        const auto budget=pair==0?blocks:std::min(blocks,static_cast<std::size_t>(INT32_MAX/pair));
        // Excluding -32768 ensures pair <= 2*32767^2 < INT32_MAX.
        if(!budget)throw std::logic_error("invalid chunk bound");
        Narrow pa(a.size()),bt(b.size());
        for(std::size_t i=0;i<a.size();++i)pa[i]=static_cast<std::int16_t>(a[i]);
        for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)bt[j*s.k+k]=static_cast<std::int16_t>(b[k*s.n+j]);
        Values c(s.m*s.n);
        if(budget==blocks){narrow_avx2(s,pa,bt,c);isa=7;}
        else{chunk_avx2(s,pa,bt,c,budget);isa=8;}
        return c;
    }
#endif
    return narrow_unchecked(s,a,b,allow_avx2,isa,true,false,true);
}
inline Values chunk(Shape s,const Values& a,const Values& b,bool allow_avx2,unsigned& isa){
    validate(s,a,b);return chunk_unchecked(s,a,b,allow_avx2,isa);
}
// Each lane owns one output column. Pack consecutive inner-index pairs
// for each B column, and broadcast the identical pair from A.
// For each chunk, 2*budget*maxA*maxB <= INT32_MAX.
// Unlike the dot route, there is no horizontal reduction.
#if MANTI_MATRIX172_AVX2
__attribute__((target("avx2"))) inline void column_pairs_avx2(Shape s,const Narrow& a,const Narrow& bp,Values& c,std::size_t stride,std::size_t budget){
    const std::size_t pairs=s.k/2;
    for(std::size_t i=0;i<s.m;++i){
        std::size_t j=0;
        for(;j+8<=s.n;j+=8){
            auto wide0=_mm256_setzero_si256(),wide1=_mm256_setzero_si256();
            for(std::size_t p=0;p<pairs;){
                const auto end=std::min(p+budget,pairs);
                auto acc=_mm256_setzero_si256();
                for(;p<end;++p){
                    // Build the bit pattern without signed shifts or an
                    // out-of-range unsigned-to-signed conversion.
                    const std::int32_t x=std::int32_t(a[i*s.k+2*p+1])*65536+
                        std::uint16_t(a[i*s.k+2*p]);
                    const auto u=_mm256_set1_epi32(x);
                    const auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp.data()+p*stride+2*j));
                    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(u,v));
                }
                wide0=_mm256_add_epi64(wide0,_mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc)));
                wide1=_mm256_add_epi64(wide1,_mm256_cvtepi32_epi64(_mm256_extracti128_si256(acc,1)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c.data()+i*s.n+j),wide0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c.data()+i*s.n+j+4),wide1);
            if(s.k%2)for(std::size_t q=j;q<j+8;++q)c[i*s.n+q]+=I(a[i*s.k+s.k-1])*I(bp[pairs*stride+2*q]);
        }
        for(;j<s.n;++j){
            I total=0;
            for(std::size_t p=0;p<pairs;++p){
                total+=I(a[i*s.k+2*p])*I(bp[p*stride+2*j]);
                total+=I(a[i*s.k+2*p+1])*I(bp[p*stride+2*j+1]);
            }
            if(s.k%2)total+=I(a[i*s.k+s.k-1])*I(bp[pairs*stride+2*j]);
            c[i*s.n+j]=total;
        }
    }
}
#endif
inline Values columns_unchecked(Shape s,const Values& a,const Values& b,bool allow_avx2,unsigned& isa){
#if MANTI_MATRIX172_AVX2
    if(allow_avx2&&s.k>=2&&s.n>=8&&avx2_available()){
        I ma=0,mb=0;
        for(auto x:a){const I v=x<0?-x:x;if(v>32767)return manti::matrix166::outer_unchecked({s.m,s.k,s.n},a,b,true,isa);ma=std::max(ma,v);}
        for(auto x:b){const I v=x<0?-x:x;if(v>32767)return manti::matrix166::outer_unchecked({s.m,s.k,s.n},a,b,true,isa);mb=std::max(mb,v);}
        const auto pairs=s.k/2;const I pair=2*ma*mb;
        const auto budget=pair==0?pairs:std::min(pairs,static_cast<std::size_t>(INT32_MAX/pair));
        if(!budget)throw std::logic_error("invalid pair bound");
        const std::size_t stride=2*s.n;
        Narrow pa(a.size()),bp(((s.k+1)/2)*stride);
        for(std::size_t i=0;i<a.size();++i)pa[i]=static_cast<std::int16_t>(a[i]);
        for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)bp[(k/2)*stride+2*j+k%2]=static_cast<std::int16_t>(b[k*s.n+j]);
        Values c(s.m*s.n);
        column_pairs_avx2(s,pa,bp,c,stride,budget);isa=9;return c;
    }
#endif
    return chunk_unchecked(s,a,b,allow_avx2,isa);
}
inline Values columns(Shape s,const Values& a,const Values& b,bool allow_avx2,unsigned& isa){
    validate(s,a,b);return columns_unchecked(s,a,b,allow_avx2,isa);
}
// Prepack each A pair once. A 2x8 output tile reuses each B vector
// for both rows. The R=1 control uses identical layout and chunk policy.
using PairWords=std::vector<std::int32_t>;
#if MANTI_MATRIX172_AVX2
template<unsigned R,bool Single>
__attribute__((target("avx2"))) inline void paired_rows(Shape s,const Values& a,const Values& b,const PairWords& ap,const Narrow& bp,Values& c,std::size_t i,std::size_t budget){
    const std::size_t pairs=s.k/2,stride=2*s.n;
    std::size_t j=0;
    for(;j+8<=s.n;j+=8){
        __m256i lo[R],hi[R];
        for(unsigned row=0;row<R;++row){lo[row]=_mm256_setzero_si256();hi[row]=_mm256_setzero_si256();}
        for(std::size_t p=0;p<pairs;){
            const auto end=Single?pairs:std::min(p+budget,pairs);
            __m256i acc[R];
            for(unsigned row=0;row<R;++row)acc[row]=_mm256_setzero_si256();
            for(;p<end;++p){
                const auto y=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp.data()+p*stride+2*j));
                for(unsigned row=0;row<R;++row){
                    const auto x=_mm256_set1_epi32(ap[(i+row)*pairs+p]);
                    acc[row]=_mm256_add_epi32(acc[row],_mm256_madd_epi16(x,y));
                }
            }
            for(unsigned row=0;row<R;++row){
                const auto l=_mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc[row]));
                const auto h=_mm256_cvtepi32_epi64(_mm256_extracti128_si256(acc[row],1));
                if constexpr(Single){lo[row]=l;hi[row]=h;}
                else{lo[row]=_mm256_add_epi64(lo[row],l);hi[row]=_mm256_add_epi64(hi[row],h);}
            }
        }
        for(unsigned row=0;row<R;++row){
            auto* dst=c.data()+(i+row)*s.n+j;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),lo[row]);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+4),hi[row]);
            if(s.k%2)for(std::size_t q=0;q<8;++q)dst[q]+=a[(i+row)*s.k+s.k-1]*b[(s.k-1)*s.n+j+q];
        }
    }
    for(;j<s.n;++j)for(unsigned row=0;row<R;++row){
        I total=0;
        for(std::size_t k=0;k<s.k;++k)total+=a[(i+row)*s.k+k]*b[k*s.n+j];
        c[(i+row)*s.n+j]=total;
    }
}
template<bool Pair,bool Single>
__attribute__((target("avx2"))) inline void paired_kernel(Shape s,const Values& a,const Values& b,const PairWords& ap,const Narrow& bp,Values& c,std::size_t budget){
    std::size_t i=0;
    if constexpr(Pair)for(;i+1<s.m;i+=2)paired_rows<2,Single>(s,a,b,ap,bp,c,i,budget);
    for(;i<s.m;++i)paired_rows<1,Single>(s,a,b,ap,bp,c,i,budget);
}
#endif
inline Values paired_unchecked(Shape s,const Values& a,const Values& b,bool allow_avx2,bool pair_rows,unsigned& isa){
#if MANTI_MATRIX172_AVX2
    if(allow_avx2&&s.k>=2&&s.n>=8&&avx2_available()){
        I ma=0,mb=0;
        for(auto x:a){const I v=x<0?-x:x;if(v>32767)return manti::matrix166::outer_unchecked({s.m,s.k,s.n},a,b,true,isa);ma=std::max(ma,v);}
        for(auto x:b){const I v=x<0?-x:x;if(v>32767)return manti::matrix166::outer_unchecked({s.m,s.k,s.n},a,b,true,isa);mb=std::max(mb,v);}
        const std::size_t pairs=s.k/2,stride=2*s.n;
        const I bound=2*ma*mb;
        const auto budget=bound==0?pairs:std::min(pairs,static_cast<std::size_t>(INT32_MAX/bound));
        if(!budget)throw std::logic_error("invalid paired bound");
        PairWords ap(s.m*pairs);
        Narrow bp(pairs*stride);
        for(std::size_t i=0;i<s.m;++i)for(std::size_t p=0;p<pairs;++p)
            ap[i*pairs+p]=std::int32_t(a[i*s.k+2*p+1])*65536+std::uint16_t(a[i*s.k+2*p]);
        for(std::size_t p=0;p<pairs;++p)for(std::size_t j=0;j<s.n;++j){
            bp[p*stride+2*j]=static_cast<std::int16_t>(b[(2*p)*s.n+j]);
            bp[p*stride+2*j+1]=static_cast<std::int16_t>(b[(2*p+1)*s.n+j]);
        }
        Values c(s.m*s.n);
        if(pair_rows){
            if(budget==pairs)paired_kernel<true,true>(s,a,b,ap,bp,c,budget);
            else paired_kernel<true,false>(s,a,b,ap,bp,c,budget);
        }else{
            if(budget==pairs)paired_kernel<false,true>(s,a,b,ap,bp,c,budget);
            else paired_kernel<false,false>(s,a,b,ap,bp,c,budget);
        }
        isa=pair_rows?11u:10u;return c;
    }
#else
    (void)pair_rows;
#endif
    return columns_unchecked(s,a,b,allow_avx2,isa);
}
inline Values paired(Shape s,const Values& a,const Values& b,bool allow_avx2,bool pair_rows,unsigned& isa){
    validate(s,a,b);return paired_unchecked(s,a,b,allow_avx2,pair_rows,isa);
}
enum class Mode{rebuild,affected,delta,adaptive,structured,hybrid,screened,packed_scalar_screened,packed_auto_screened,narrow_scalar_screened,narrow_auto_screened,unified_dot_screened,unified_tile_screened,lane_dot_screened,chunk_screened,columns_screened,paired_single_screened,paired_dual_screened};
struct Stats{
    std::uint64_t changes_a=0,changes_b=0,products=0;
    Mode route=Mode::rebuild;
    std::uint64_t sum_terms=0;
    bool structured=false;
    std::uint64_t residual_a=0,residual_b=0;
    bool hybrid=false;
    bool sparse_screen=false,direct_rebuild=false;
    std::uint64_t input_writes=0;
    unsigned packed_isa=0;
};
struct Result{Values values;Stats stats;};
struct Change{std::size_t index;I delta;};
class Session{
    Shape shape_{0,0,0};Values a_,b_,c_;
public:
    Result update(Shape s,const Values& a,const Values& b,Mode mode=Mode::adaptive){
        validate(s,a,b);
        if(mode!=Mode::rebuild&&mode!=Mode::affected&&mode!=Mode::delta&&mode!=Mode::adaptive&&mode!=Mode::structured&&mode!=Mode::hybrid&&mode!=Mode::screened&&mode!=Mode::packed_scalar_screened&&mode!=Mode::packed_auto_screened&&mode!=Mode::narrow_scalar_screened&&mode!=Mode::narrow_auto_screened&&mode!=Mode::unified_dot_screened&&mode!=Mode::unified_tile_screened&&mode!=Mode::lane_dot_screened&&mode!=Mode::chunk_screened&&mode!=Mode::columns_screened&&mode!=Mode::paired_single_screened&&mode!=Mode::paired_dual_screened)
            throw std::invalid_argument("matrix mode");
        Result out;
        const bool packed_route=mode==Mode::packed_scalar_screened||mode==Mode::packed_auto_screened;
        const bool packed_auto=mode==Mode::packed_auto_screened;
        const bool narrow_route=mode==Mode::narrow_scalar_screened||mode==Mode::narrow_auto_screened;
        const bool narrow_auto=mode==Mode::narrow_auto_screened;
        const bool unified_route=mode==Mode::unified_dot_screened||mode==Mode::unified_tile_screened||mode==Mode::lane_dot_screened||mode==Mode::chunk_screened||mode==Mode::columns_screened||mode==Mode::paired_single_screened||mode==Mode::paired_dual_screened;
        const bool tile_route=mode==Mode::unified_tile_screened;
        const bool lane_route=mode==Mode::lane_dot_screened;
        const bool chunk_route=mode==Mode::chunk_screened;
        const bool columns_route=mode==Mode::columns_screened;
        const bool paired_route=mode==Mode::paired_single_screened||mode==Mode::paired_dual_screened;
        const bool dual_route=mode==Mode::paired_dual_screened;
        auto rebuild=[&](){
            if(paired_route)return paired_unchecked(s,a,b,true,dual_route,out.stats.packed_isa);
            if(columns_route)return columns_unchecked(s,a,b,true,out.stats.packed_isa);
            if(chunk_route)return chunk_unchecked(s,a,b,true,out.stats.packed_isa);
            if(unified_route)return narrow_unchecked(s,a,b,true,out.stats.packed_isa,true,tile_route,lane_route);
            if(narrow_route)return narrow_unchecked(s,a,b,narrow_auto,out.stats.packed_isa);
            return packed_route?packed_unchecked(s,a,b,packed_auto,out.stats.packed_isa):full_unchecked(s,a,b);
        };
        const auto dense=std::uint64_t(s.m)*s.k*s.n;
        if(!(shape_==s)||mode==Mode::rebuild){
            out.values=rebuild();out.stats.products=dense;
        }else{
            const bool screened=mode==Mode::screened||packed_route||narrow_route||unified_route;
            if(screened){
                // Fixed bounded scratch, no heap allocation for sparse
                // changes. int64_t has exactly 64 bits and no padding.
                constexpr std::size_t capacity=32;
                std::array<Change,capacity> da{},db{};
                std::size_t na=0,nb=0;
                auto scan=[&](const Values& now,const Values& old,std::size_t width,auto& changes,std::size_t& used){
                    for(std::size_t off=0;off<now.size();off+=width){
                        if(std::memcmp(now.data()+off,old.data()+off,width*sizeof(I))==0)continue;
                        for(std::size_t i=off;i<off+width;++i)if(now[i]!=old[i]){
                            if(na+nb==capacity)return false;
                            changes[used++]={i,now[i]-old[i]};
                        }
                    }
                    return true;
                };
                if(scan(a,a_,s.k,da,na)&&scan(b,b_,s.n,db,nb)){
                    out.values=c_;
                    out.stats.route=Mode::screened;out.stats.sparse_screen=true;
                    out.stats.changes_a=na;out.stats.changes_b=nb;
                    out.stats.products=std::uint64_t(na)*s.n+std::uint64_t(nb)*s.m;
                    if(!na&&!nb)return out;
                    for(std::size_t x=0;x<na;++x){
                        auto d=da[x];auto i=d.index/s.k,k=d.index%s.k;
                        for(std::size_t j=0;j<s.n;++j)out.values[i*s.n+j]+=d.delta*b_[k*s.n+j];
                    }
                    for(std::size_t x=0;x<nb;++x){
                        auto d=db[x];auto k=d.index/s.n,j=d.index%s.n;
                        for(std::size_t i=0;i<s.m;++i)out.values[i*s.n+j]+=a[i*s.k+k]*d.delta;
                    }
                    // All potentially throwing work completed. Retain the
                    // dense result, but write only modified input entries.
                    for(std::size_t x=0;x<na;++x)a_[da[x].index]=a[da[x].index];
                    for(std::size_t x=0;x<nb;++x)b_[db[x].index]=b[db[x].index];
                    std::copy(out.values.begin(),out.values.end(),c_.begin());
                    out.stats.input_writes=na+nb;
                    return out;
                }
                mode=Mode::hybrid;
            }
            if(mode==Mode::hybrid){
                // Candidate baseline from three deterministic samples.
                // This is a cost heuristic only; every residual is exact.
                auto median=[](I x,I y,I z){
                    if(x>y)std::swap(x,y);
                    if(y>z)std::swap(y,z);
                    if(x>y)std::swap(x,y);
                    return y;
                };
                Values alpha(s.m),beta(s.n);
                std::vector<Change> ra,rb;
                std::size_t nr=0,nc=0;
                std::uint64_t ca=0,cb=0,work=0;
                // Bound allocations and avoid a full residual list on
                // random dense inputs. Cost guard never affects correctness.
                const auto budget=dense/2;
                bool ok=true;
                for(std::size_t i=0;i<s.m&&ok;++i){
                    const auto base=i*s.k;
                    auto d=[&](std::size_t k){return a[base+k]-a_[base+k];};
                    alpha[i]=median(d(0),d(s.k/2),d(s.k-1));
                    if(alpha[i]){++nr;work+=s.n;}
                    if(work>budget){ok=false;break;}
                    for(std::size_t k=0;k<s.k;++k){
                        const I delta=d(k),e=delta-alpha[i];ca+=delta!=0;
                        if(e){
                            work+=s.n;
                            if(work>budget){ok=false;break;}
                            ra.push_back({base+k,e});
                        }
                    }
                }
                if(ok)for(std::size_t j=0;j<s.n;++j){
                    auto d=[&](std::size_t k){return b[k*s.n+j]-b_[k*s.n+j];};
                    beta[j]=median(d(0),d(s.k/2),d(s.k-1));
                    if(beta[j]){++nc;work+=s.m;}
                    if(work>budget){ok=false;break;}
                }
                if(ok)for(std::size_t k=0;k<s.k&&ok;++k)for(std::size_t j=0;j<s.n;++j){
                    const auto i=k*s.n+j;
                    const I delta=b[i]-b_[i],e=delta-beta[j];cb+=delta!=0;
                    if(e){
                        work+=2*s.m;
                        if(work>budget){ok=false;break;}
                        rb.push_back({i,e});
                    }
                }
                if(ok){
                    // A'=A+alpha*1^T+E, B'=B+1*beta^T+F.
                    // C'=C+alpha*colsum(B)+E*B+rowsum(A')*beta+A'*F.
                    // |E|,|F| <= 2^22. Absolute intermediate bound:
                    // |C| + 2*(2^21*2^29 + k*2^22*2^20)
                    // <= 13*2^49, safely within signed64.
                    out.values=c_;
                    out.stats.route=Mode::hybrid;out.stats.hybrid=true;
                    out.stats.structured=true;
                    out.stats.changes_a=ca;out.stats.changes_b=cb;
                    out.stats.residual_a=ra.size();out.stats.residual_b=rb.size();
                    if(!ca&&!cb)return out;
                    if(nr){
                        Values sum(s.n);
                        for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)sum[j]+=b_[k*s.n+j];
                        out.stats.sum_terms+=s.k*s.n;
                        for(std::size_t i=0;i<s.m;++i)if(alpha[i])
                            for(std::size_t j=0;j<s.n;++j)out.values[i*s.n+j]+=alpha[i]*sum[j];
                    }
                    for(auto e:ra){
                        auto i=e.index/s.k,k=e.index%s.k;
                        for(std::size_t j=0;j<s.n;++j)out.values[i*s.n+j]+=e.delta*b_[k*s.n+j];
                    }
                    if(nc){
                        Values sum(s.m);
                        for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k)sum[i]+=a[i*s.k+k];
                        out.stats.sum_terms+=s.m*s.k;
                        for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j)if(beta[j])out.values[i*s.n+j]+=sum[i]*beta[j];
                    }
                    for(auto e:rb){
                        auto k=e.index/s.n,j=e.index%s.n;
                        for(std::size_t i=0;i<s.m;++i)out.values[i*s.n+j]+=a[i*s.k+k]*e.delta;
                    }
                    out.stats.products=(std::uint64_t(nr)+ra.size())*s.n+(std::uint64_t(nc)+rb.size())*s.m;
                    // Shape unchanged. No allocations after result creation:
                    // overwrite retained POD snapshots without temporary
                    // full A/B/C copies, preserving independent result.
                    std::copy(a.begin(),a.end(),a_.begin());
                    std::copy(b.begin(),b.end(),b_.begin());
                    std::copy(out.values.begin(),out.values.end(),c_.begin());
                    return out;
                }
                if(screened){
                    // The hybrid budget has already rejected this pattern.
                    // No second dense change-list allocation/scan. Exact full
                    // reconstruction from validated inputs, same-shape commit.
                    out.values=rebuild();
                    out.stats.route=Mode::rebuild;out.stats.products=dense;
                    out.stats.direct_rebuild=true;
                    std::copy(a.begin(),a.end(),a_.begin());
                    std::copy(b.begin(),b.end(),b_.begin());
                    std::copy(out.values.begin(),out.values.end(),c_.begin());
                    out.stats.input_writes=a.size()+b.size();
                    return out;
                }
                mode=Mode::adaptive;
            }
            if(mode==Mode::structured){
                // Detect exactly: delta A[i,k]=alpha[i], delta B[k,j]=beta[j].
                // Fail closed on the first mismatch; the unchanged adaptive
                // route handles all arbitrary input patterns.
                Values alpha(s.m),beta(s.n);
                bool ok=true;
                for(std::size_t i=0;i<s.m&&ok;++i){
                    alpha[i]=a[i*s.k]-a_[i*s.k];
                    for(std::size_t k=1;k<s.k;++k)if(a[i*s.k+k]-a_[i*s.k+k]!=alpha[i]){ok=false;break;}
                }
                if(ok)for(std::size_t j=0;j<s.n;++j)beta[j]=b[j]-b_[j];
                if(ok)for(std::size_t k=1;k<s.k&&ok;++k)for(std::size_t j=0;j<s.n;++j)
                    if(b[k*s.n+j]-b_[k*s.n+j]!=beta[j]){ok=false;break;}
                if(ok){
                    const auto nr=std::count_if(alpha.begin(),alpha.end(),[](I x){return x!=0;});
                    const auto nc=std::count_if(beta.begin(),beta.end(),[](I x){return x!=0;});
                    out.stats.changes_a=std::uint64_t(nr)*s.k;
                    out.stats.changes_b=std::uint64_t(nc)*s.k;
                    out.stats.route=Mode::structured;out.stats.structured=true;
                    out.values=c_;
                    if(!nr&&!nc)return out;
                    Values sum_b(s.n),sum_a(s.m);
                    // C' = C + alpha * colsum(B_old) + rowsum(A_new) * beta.
                    // |sum| <= 2^29, |shift| <= 2^21, |C' intermediate|
                    // <= 2^49 + 2*2^50 < 2^63.
                    if(nr){
                        for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)sum_b[j]+=b_[k*s.n+j];
                        out.stats.sum_terms+=s.k*s.n;
                        for(std::size_t i=0;i<s.m;++i)if(alpha[i])
                            for(std::size_t j=0;j<s.n;++j)out.values[i*s.n+j]+=alpha[i]*sum_b[j];
                    }
                    if(nc){
                        for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k)sum_a[i]+=a[i*s.k+k];
                        out.stats.sum_terms+=s.m*s.k;
                        for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j)if(beta[j])
                            out.values[i*s.n+j]+=sum_a[i]*beta[j];
                    }
                    out.stats.products=std::uint64_t(nr)*s.n+std::uint64_t(nc)*s.m;
                    Values na=a,nb=b,nc_values=out.values;
                    a_.swap(na);b_.swap(nb);c_.swap(nc_values);shape_=s;
                    return out;
                }
                mode=Mode::adaptive;
            }
            std::vector<Change> da,db;
            std::vector<unsigned char> rows(s.m),cols(s.n);
            std::size_t nr=0,nc=0;
            for(std::size_t i=0;i<a.size();++i)if(a[i]!=a_[i]){
                da.push_back({i,a[i]-a_[i]});auto row=i/s.k;
                if(!rows[row]){rows[row]=1;++nr;}
            }
            for(std::size_t i=0;i<b.size();++i)if(b[i]!=b_[i]){
                db.push_back({i,b[i]-b_[i]});auto col=i%s.n;
                if(!cols[col]){cols[col]=1;++nc;}
            }
            out.stats.changes_a=da.size();out.stats.changes_b=db.size();
            const auto dcost=std::uint64_t(da.size())*s.n+std::uint64_t(db.size())*s.m;
            const auto acost=(std::uint64_t(nr)*s.n+std::uint64_t(s.m-nr)*nc)*s.k;
            if(mode==Mode::adaptive){
                // Conservative uncalibrated cost guard: strided B updates
                // can be costlier, so weight them twice. No correctness effect.
                const auto weight=std::uint64_t(da.size())*s.n+2*std::uint64_t(db.size())*s.m;
                mode=weight<dense/2&&weight<=acost?Mode::delta:acost<dense/2?Mode::affected:Mode::rebuild;
            }
            out.stats.route=mode;
            if(mode==Mode::rebuild){out.values=full_unchecked(s,a,b);out.stats.products=dense;}
            else{
                out.values=c_;
                if(da.empty()&&db.empty())return out;
                if(mode==Mode::affected){
                    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j)if(rows[i]||cols[j]){
                        I x=0;for(std::size_t k=0;k<s.k;++k)x+=a[i*s.k+k]*b[k*s.n+j];
                        out.values[i*s.n+j]=x;
                    }
                    out.stats.products=acost;
                }else{
                    // A'B' = AB + (A'-A)B + A'(B'-B).
                    // Old B in first pass, NEW A in second includes
                    // cross term exactly once. No approximate update.
                    for(auto d:da){
                        auto i=d.index/s.k,k=d.index%s.k;
                        for(std::size_t j=0;j<s.n;++j)out.values[i*s.n+j]+=d.delta*b_[k*s.n+j];
                    }
                    for(auto d:db){
                        auto k=d.index/s.n,j=d.index%s.n;
                        for(std::size_t i=0;i<s.m;++i)out.values[i*s.n+j]+=a[i*s.k+k]*d.delta;
                    }
                    out.stats.products=dcost;
                }
            }
        }
        // All allocations before publication; outputs own independent storage.
        Values na=a,nb=b,nc=out.values;
        a_.swap(na);b_.swap(nb);c_.swap(nc);shape_=s;
        return out;
    }
};
}

#undef MANTI_MATRIX172_AVX2
