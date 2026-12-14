#pragma once
#include "../v234/matrix.hpp"
namespace manti::matrix235sparse {
using matrix234::I;using matrix234::Values;using matrix234::Shape;
using matrix234::Workspace;using matrix234::Stats;using matrix234::Route;
using matrix234::Isa;using matrix234::available;
class SparsePanel {
    Shape s_;
    std::vector<std::uint16_t> indices_;
    std::vector<std::int32_t> b_;
    std::size_t pairs_;
    SparsePanel(Shape s,const Values& b,std::vector<std::uint16_t> indices):
        s_(s),indices_(std::move(indices)),b_(((indices_.size()+1)/2)*s.n),pairs_((indices_.size()+1)/2){
        for(std::size_t j=0;j<s.n;j+=16)for(std::size_t p=0;p<pairs_;++p)
            for(unsigned l=0;l<16;++l){
                const I lo=b[std::size_t(indices_[2*p])*s.n+j+l];
                const I hi=2*p+1<indices_.size()?b[std::size_t(indices_[2*p+1])*s.n+j+l]:0;
                b_[j*pairs_+p*16+l]=matrix215::word(lo,hi);
            }
    }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2"),noinline)) static unsigned prefix_row(const I* p,std::size_t n){
        const auto bias=_mm256_set1_epi64x(std::numeric_limits<I>::min()+127),limit=_mm256_set1_epi64x(std::numeric_limits<I>::min()+254);
        __m256i bad[4],bits[4];for(unsigned j=0;j<4;++j)bad[j]=bits[j]=_mm256_setzero_si256();std::size_t i=0;
        for(;i+16<=n;i+=16)for(unsigned j=0;j<4;++j){auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i+j*4));bits[j]=_mm256_or_si256(bits[j],x);bad[j]=_mm256_or_si256(bad[j],_mm256_cmpgt_epi64(_mm256_add_epi64(x,bias),limit));}
        for(unsigned j=1;j<4;++j){bits[0]=_mm256_or_si256(bits[0],bits[j]);bad[0]=_mm256_or_si256(bad[0],bad[j]);}
        for(;i+4<=n;i+=4){auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p+i));bits[0]=_mm256_or_si256(bits[0],x);bad[0]=_mm256_or_si256(bad[0],_mm256_cmpgt_epi64(_mm256_add_epi64(x,bias),limit));}
        if(!_mm256_testz_si256(bad[0],bad[0]))return 2;
        bool nonzero=!_mm256_testz_si256(bits[0],bits[0]);
        for(;i<n;++i){if(p[i]<-127||p[i]>127)return 2;nonzero|=p[i]!=0;}return nonzero?1:0;
    }

#endif
public:
    static std::optional<SparsePanel> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v235 B shape");
        if(s.m<64||s.k<64||s.n<64||s.n%16||!available(Isa::avx2))return std::nullopt;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        // Rejection-only gate avoids a second complete scan of most dense B.
        // A missed sparse opportunity uses the fully checked V234 fallback.
        bool candidate=false;
        for(std::size_t k:{std::size_t(0),s.k/4,s.k/2,3*s.k/4,s.k-1}){
            const I* row=b.data()+k*s.n;
            if(row[0]==0&&std::all_of(row,row+s.n,[](I x){return x==0;})){candidate=true;break;}
        }
        if(!candidate)return std::nullopt;
        std::vector<std::uint16_t> idx;
        idx.reserve(s.k/2);
        for(std::size_t k=0;k<s.k;++k){
            const auto p=prefix_row(b.data()+k*s.n,s.n);
            if(p==2)return std::nullopt;
            if(p==1){if(idx.size()==s.k/2)return std::nullopt;idx.push_back(static_cast<std::uint16_t>(k));}
        }
        // Every original B coordinate has been proved within [-127,127].
        // Every omitted row is exactly zero. Keep existing prefix route.
        if(idx.size()<8||idx.back()+1==idx.size())return std::nullopt;
        return SparsePanel(s,b,std::move(idx));
#else
        return std::nullopt;
#endif
    }
    std::size_t active_rows()const noexcept{return indices_.size();}
    std::size_t retained_bytes()const noexcept{return b_.capacity()*sizeof(std::int32_t)+indices_.capacity()*sizeof(std::uint16_t);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v235 alias");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v235 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||(request!=Isa::avx2&&request!=Isa::avx512bw&&request!=Isa::avx512vnni)||!available(request)))
            throw std::invalid_argument("v235 unavailable ISA");
        // Full original A range proof before mutating ANY caller state.
        const bool narrow=matrix218::validate_narrow(a.data(),a.size(),simd);
        Stats next;next.route=Route::integer_panel;next.exact_panel=true;
        next.active_b_rows=indices_.size();next.original_a_reads=a.size();
        next.products=std::uint64_t(s_.m)*indices_.size()*s_.n;
        next.retained_right_payload_bytes=retained_bytes();
        next.reused_output=w.panel_output.capacity()>=s_.m*s_.n;
        next.validation_avx2=simd;
        w.panel_output.resize(s_.m*s_.n);
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd&&narrow){
            w.packed_a.resize(s_.m*pairs_);
            for(std::size_t i=0;i<s_.m;++i){
                auto* dst=w.packed_a.data()+i*pairs_;const I* src=a.data()+i*s_.k;
                std::size_t p=0;
                for(;2*p+1<indices_.size();++p)dst[p]=matrix215::word(src[indices_[2*p]],src[indices_[2*p+1]]);
                if(2*p<indices_.size())dst[p]=matrix215::word(src[indices_[2*p]],0);
            }
            // <=256 active rows: every signed32 partial sum is bounded by
            // 256*32768*127 = 1065353216, strictly below INT32_MAX.
            const auto isa=request==Isa::automatic?matrix215::preferred():request;
            next.pair_budget_used=pairs_;
#define MANTI235_SPARSE(TILE) do { \
    std::size_t i=0; \
    for(;i+4<=s_.m;i+=4)matrix215::TILE<4>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
    for(;i+2<=s_.m;i+=2)matrix215::TILE<2>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
    for(;i<s_.m;++i)matrix215::TILE<1>(s_,w.packed_a,b_,w.panel_output,pairs_,pairs_,i); \
} while(false)
            if(isa==Isa::avx512vnni){MANTI235_SPARSE(tilevnni);next.isa=78;}
            else if(isa==Isa::avx512bw){MANTI235_SPARSE(tile512);next.isa=77;}
            else{MANTI235_SPARSE(tile256);next.isa=76;}
#undef MANTI235_SPARSE
            next.panel_avx2=true;
            next.workspace_capacity_bytes=matrix215::PreparedRight::workspace_capacity_bytes(w);st=next;return;
        }
#endif
        // Wide or forced scalar: no narrowing of A and no omitted nonzero B.
        for(std::size_t i=0;i<s_.m;++i)for(std::size_t j=0;j<s_.n;j+=16){
            I acc[16]{};const auto* rhs=b_.data()+j*pairs_;
            for(std::size_t p=0;p<pairs_;++p){
                const I x=a[i*s_.k+indices_[2*p]],y=2*p+1<indices_.size()?a[i*s_.k+indices_[2*p+1]]:0;
                for(unsigned l=0;l<16;++l){auto word=rhs[p*16+l];acc[l]+=x*matrix215::low(word)+y*matrix215::high(word);}
            }
            std::copy_n(acc,16,w.panel_output.data()+i*s_.n+j);
        }
        next.workspace_capacity_bytes=matrix215::PreparedRight::workspace_capacity_bytes(w);st=next;
    }
};
}
