#pragma once
#include "../v222/matrix.hpp"
namespace manti::matrix239tiny {
using matrix222::I;using matrix222::Values;using matrix222::Shape;
using matrix222::Stats;using matrix222::Workspace;using matrix222::Route;
using matrix222::Isa;using matrix222::available;
class TinyPeriodic {
    Shape s_{};
    std::size_t p_=0,count_=0;
    std::array<std::uint8_t,32> active_{};
    std::vector<std::int32_t> b_;
    std::vector<I> wide_;
    TinyPeriodic(Shape s,std::size_t p,std::size_t count,const std::array<std::uint8_t,32>& active,const std::array<std::int32_t,256>& data):
        s_(s),p_(p),count_(count),active_(active){
        // Dense period8 is the only admitted new path. A dense proof
        // implies active_[k]==k; no sampled coordinate authorizes it.
        // Store one payload representation, not both.
        if(p==8&&count==s.k&&available(Isa::avx512bw))
            wide_.assign(data.begin(),data.begin()+count*p);
        else b_.assign(data.begin(),data.begin()+count*p);
    }
public:
    static std::optional<TinyPeriodic> admit(Shape s,const Values& b,bool dense_only=false){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v239 B shape");
        if(s.m<8||s.k<8||s.n<8||s.m>32||s.k>32||s.n>32||s.n%4||!available(Isa::avx2))return std::nullopt;
        // Reject-only fast gates. A sampled match cannot authorize the
        // wide route. A missed opportunity still uses the original engine.
        if(dense_only){
            if(!available(Isa::avx512bw)||s.n<=8||s.n%8)return std::nullopt;
            if(std::equal(b.data()+4,b.data()+8,b.data()))return std::nullopt;
            const auto* last=b.data()+(s.k-1)*s.n;
            if(std::all_of(last,last+8,[](I x){return x==0;}))return std::nullopt;
        }
        // Try the two relevant periods in fixed order. No sample is
        // sufficient for acceptance: all original coordinates proved.
        for(std::size_t p:{4u,8u}){
            if(p>=s.n||s.n%p||(dense_only&&p!=8))continue;
            if(!std::equal(b.data()+p,b.data()+s.n,b.data()))continue;
            std::array<std::uint8_t,32> active{};
            std::array<std::int32_t,256> data;
            std::size_t count=0;bool valid=true;
            for(std::size_t k=0;k<s.k;++k){
                const auto* row=b.data()+k*s.n;
                if(!std::equal(row+p,row+s.n,row)){valid=false;break;}
                bool nonzero=false;
                for(std::size_t j=0;j<p;++j){
                    I x=row[j];
                    if(x<-(I(1)<<20)||x>(I(1)<<20))throw std::range_error("v239 B range");
                    nonzero|=x!=0;data[count*p+j]=static_cast<std::int32_t>(x);
                }
                if(nonzero)active[count++]=static_cast<std::uint8_t>(k);
                else if(dense_only){valid=false;break;}
            }
            if(valid&&count>=2&&(!dense_only||count==s.k))return TinyPeriodic(s,p,count,active,data);
        }
        return std::nullopt;
    }
    std::size_t retained_bytes()const noexcept{return b_.capacity()*sizeof(std::int32_t)+wide_.capacity()*sizeof(I)+sizeof(active_);}
    bool wide_layout()const noexcept{return !wide_.empty();}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v239 A aliases workspace");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v239 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||(request!=Isa::avx2&&(request!=Isa::avx512bw||!wide_layout()||!available(Isa::avx512bw)))))
            throw std::invalid_argument("v239 unsupported ISA");
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(!matrix218::biased_bound<1048576,2097152>(a.data(),a.size()))
                throw std::range_error("v239 A range");
        }else
#endif
        matrix215::inspect_values(a.data(),a.size(),false);
        Stats next;next.route=Route::tiny_exact;next.active_b_rows=count_;next.unique_columns=p_;
        next.original_a_reads=a.size();next.products=std::uint64_t(s_.m)*count_*p_;
        next.retained_right_payload_bytes=retained_bytes();next.validation_avx2=simd;
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(wide_layout()&&request!=Isa::avx2&&available(Isa::avx512bw)){
                run512(a,w.panel_output);next.isa=97;
            }else if(wide_layout()){
                run<8,true>(a,w.panel_output);next.isa=67;
            }else{
                if(p_==4)run<4,false>(a,w.panel_output);else run<8,false>(a,w.panel_output);
                next.isa=p_==4?66:67;
            }
            next.panel_avx2=true;
            next.workspace_capacity_bytes=matrix221::PreparedRight::workspace_capacity_bytes(w);st=next;return;
        }
#endif
        for(std::size_t i=0;i<s_.m;++i){
            I acc[8]{};
            for(std::size_t k=0;k<count_;++k)
                for(std::size_t j=0;j<p_;++j)acc[j]+=a[i*s_.k+active_[k]]*(wide_layout()?wide_[k*p_+j]:I(b_[k*p_+j]));
            for(std::size_t j=0;j<s_.n;j+=p_)std::copy_n(acc,p_,w.panel_output.data()+i*s_.n+j);
        }
        next.workspace_capacity_bytes=matrix221::PreparedRight::workspace_capacity_bytes(w);st=next;
    }
private:
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // At most 32 terms of magnitude 2^40, exact signed64 sums.
    template<unsigned P,unsigned R,bool Wide> __attribute__((target("avx2"))) void tile(const Values& a,Values& out,std::size_t i)const{
        __m256i sums[R][P/4];
        for(auto& row:sums)for(auto& v:row)v=_mm256_setzero_si256();
        for(std::size_t k=0;k<count_;++k){
            __m256i y[P/4];
            for(unsigned j=0;j<P/4;++j){
                if constexpr(Wide)y[j]=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wide_.data()+k*P+j*4));
                else y[j]=_mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_.data()+k*P+j*4)));
            }
            const auto q=std::size_t(active_[k]);
            for(unsigned r=0;r<R;++r){
                const auto x=_mm256_set1_epi64x(a[(i+r)*s_.k+q]);
                for(unsigned j=0;j<P/4;++j)sums[r][j]=_mm256_add_epi64(sums[r][j],_mm256_mul_epi32(x,y[j]));
            }
        }
        for(unsigned r=0;r<R;++r){
            auto* dst=out.data()+(i+r)*s_.n;
            for(std::size_t j=0;j<s_.n;j+=P)
                for(unsigned q=0;q<P/4;++q)_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+j+4*q),sums[r][q]);
        }
    }
    template<unsigned P,bool Wide> __attribute__((target("avx2"))) void run(const Values& a,Values& out)const{
        std::size_t i=0;
        for(;i+4<=s_.m;i+=4)tile<P,4,Wide>(a,out,i);
        for(;i+2<=s_.m;i+=2)tile<P,2,Wide>(a,out,i);
        for(;i<s_.m;++i)tile<P,1,Wide>(a,out,i);
    }
    // Dense B is pre-expanded into signed64 lanes once. VPMULDQ
    // multiplies the low signed32 of each lane: both signed20 inputs
    // fit exactly; 32 terms of 2^40 fit signed64. No extra reduction.
    template<unsigned R> __attribute__((target("avx512f"))) void tile512(const Values& a,Values& out,std::size_t i)const{
        __m512i acc[R];for(auto& v:acc)v=_mm512_setzero_si512();
        const I* rows[R];for(unsigned r=0;r<R;++r)rows[r]=a.data()+(i+r)*s_.k;
        for(std::size_t k=0;k<count_;++k){
            const auto y=_mm512_loadu_si512(wide_.data()+k*8);
            for(unsigned r=0;r<R;++r)
                acc[r]=_mm512_add_epi64(acc[r],_mm512_mul_epi32(_mm512_set1_epi64(rows[r][k]),y));
        }
        for(unsigned r=0;r<R;++r){
            auto* dst=out.data()+(i+r)*s_.n;
            for(std::size_t j=0;j<s_.n;j+=8)_mm512_storeu_si512(dst+j,acc[r]);
        }
    }
    __attribute__((target("avx512f"))) void run512(const Values& a,Values& out)const{
        std::size_t i=0;
        for(;i+4<=s_.m;i+=4)tile512<4>(a,out,i);
        for(;i+2<=s_.m;i+=2)tile512<2>(a,out,i);
        for(;i<s_.m;++i)tile512<1>(a,out,i);
    }
#endif
};
}
