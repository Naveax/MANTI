#pragma once
#include "../v221/matrix.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>
namespace manti::matrix222 {
using matrix221::I;using matrix221::Values;using matrix221::Shape;
using matrix221::Stats;using matrix221::Workspace;using matrix221::Route;
using matrix221::Isa;using matrix221::available;
// Tiny exact periodic B, compact rows and direct full-output stores.
// Admission is based solely on shape and immutable original B.
class TinyPeriodic {
    Shape s_{};
    std::size_t p_=0,count_=0;
    std::array<std::uint8_t,32> active_{};
    std::vector<std::int32_t> b_;
    TinyPeriodic(Shape s,std::size_t p,std::size_t count,const std::array<std::uint8_t,32>& active,const std::array<std::int32_t,256>& data):
        s_(s),p_(p),count_(count),active_(active),b_(data.begin(),data.begin()+count*p){}
public:
    static std::optional<TinyPeriodic> admit(Shape s,const Values& b){
        if(!s.m||!s.k||!s.n||s.m>512||s.k>512||s.n>512||b.size()!=s.k*s.n)
            throw std::invalid_argument("v222 B shape");
        if(s.m<8||s.k<8||s.n<8||s.m>32||s.k>32||s.n>32||s.n%4||!available(Isa::avx2))return std::nullopt;
        // Try the two relevant periods in fixed order. No sample is
        // sufficient for acceptance: all original coordinates proved.
        for(std::size_t p:{4u,8u}){
            if(p>=s.n||s.n%p)continue;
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
                    if(x<-(I(1)<<20)||x>(I(1)<<20))throw std::range_error("v222 B range");
                    nonzero|=x!=0;data[count*p+j]=static_cast<std::int32_t>(x);
                }
                if(nonzero)active[count++]=static_cast<std::uint8_t>(k);
            }
            if(valid&&count>=2)return TinyPeriodic(s,p,count,active,data);
        }
        return std::nullopt;
    }
    std::size_t retained_bytes()const noexcept{return b_.capacity()*sizeof(std::int32_t)+sizeof(active_);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true,Isa request=Isa::automatic)const{
        if(&a==&w.panel_output||&a==&w.compact_a||&a==&w.tiny_output||
           &a==&w.legacy.panel_output||&a==&w.legacy.legacy.panel_output||
           &a==&w.legacy.legacy.legacy.output||matrix200::alias_199(a,w.legacy.legacy.legacy.legacy))
            throw std::invalid_argument("v222 A aliases workspace");
        if(a.size()!=s_.m*s_.k)throw std::invalid_argument("v222 A shape");
        simd=simd&&available(Isa::avx2);
        if(request!=Isa::automatic&&(!simd||request!=Isa::avx2))
            throw std::invalid_argument("v222 unsupported ISA");
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if(simd){
            if(!matrix218::biased_bound<1048576,2097152>(a.data(),a.size()))
                throw std::range_error("v222 A range");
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
            if(p_==4)run<4>(a,w.panel_output);else run<8>(a,w.panel_output);
            next.isa=p_==4?66:67;next.panel_avx2=true;
            next.workspace_capacity_bytes=matrix221::PreparedRight::workspace_capacity_bytes(w);st=next;return;
        }
#endif
        for(std::size_t i=0;i<s_.m;++i){
            I acc[8]{};
            for(std::size_t k=0;k<count_;++k)
                for(std::size_t j=0;j<p_;++j)acc[j]+=a[i*s_.k+active_[k]]*I(b_[k*p_+j]);
            for(std::size_t j=0;j<s_.n;j+=p_)std::copy_n(acc,p_,w.panel_output.data()+i*s_.n+j);
        }
        next.workspace_capacity_bytes=matrix221::PreparedRight::workspace_capacity_bytes(w);st=next;
    }
private:
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    // At most 32 terms of magnitude 2^40, exact signed64 sums.
    template<unsigned P,unsigned R> __attribute__((target("avx2"))) void tile(const Values& a,Values& out,std::size_t i)const{
        __m256i sums[R][P/4];
        for(auto& row:sums)for(auto& v:row)v=_mm256_setzero_si256();
        for(std::size_t k=0;k<count_;++k){
            __m256i y[P/4];
            for(unsigned j=0;j<P/4;++j)y[j]=_mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_.data()+k*P+j*4)));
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
    template<unsigned P> __attribute__((target("avx2"))) void run(const Values& a,Values& out)const{
        std::size_t i=0;
        for(;i+4<=s_.m;i+=4)tile<P,4>(a,out,i);
        for(;i+2<=s_.m;i+=2)tile<P,2>(a,out,i);
        for(;i<s_.m;++i)tile<P,1>(a,out,i);
    }
#endif
};
class PreparedRight{
    using Engine=std::variant<TinyPeriodic,matrix221::PreparedRight>;
    Engine engine_;
    Shape s_;
    static Engine make(Shape s,const Values& b){
        if(auto p=TinyPeriodic::admit(s,b))return Engine(std::in_place_index<0>,std::move(*p));
        return Engine(std::in_place_index<1>,s,b);
    }
public:
    PreparedRight(Shape s,const Values& b):engine_(make(s,b)),s_(s){}
    Shape shape()const noexcept{return s_;}
    Route route()const noexcept{return engine_.index()==0?Route::tiny_exact:std::get<1>(engine_).route();}
    std::size_t right_payload_bytes()const noexcept{return engine_.index()==0?std::get<0>(engine_).retained_bytes():std::get<1>(engine_).right_payload_bytes();}
    static std::size_t workspace_capacity_bytes(const Workspace& w)noexcept{return matrix221::PreparedRight::workspace_capacity_bytes(w);}
    const Values& output(const Workspace& w)const noexcept{return engine_.index()==0?w.panel_output:std::get<1>(engine_).output(w);}
    void multiply_into(const Values& a,Workspace& w,Stats& st,bool simd=true)const{
        if(engine_.index()==0)std::get<0>(engine_).multiply_into(a,w,st,simd);
        else std::get<1>(engine_).multiply_into(a,w,st,simd);
    }
    Values multiply(const Values& a,Stats& st,bool simd=true)const{
        if(engine_.index()==1)return std::get<1>(engine_).multiply(a,st,simd);
        Workspace w;multiply_into(a,w,st,simd);return std::move(w.panel_output);
    }
};
} // namespace manti::matrix222
