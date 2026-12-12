#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
#include <limits>
using namespace manti::matrix219;
static void require(bool x,const char* s){if(!x)throw std::runtime_error(s);}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){
        mpz_class z=0;
        for(std::size_t k=0;k<s.k;++k)z+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));
        c[i*s.n+j]=std::stoll(z.get_str());
    }
    return c;
}
int main(){
    std::mt19937_64 rng(219901);
    std::size_t cases=0,forced256=0,forced512=0,hardware=0,rejects=0,request_rejects=0,fallbacks=0;
    for(std::size_t k:{128u,129u,512u})
    for(std::size_t m:{64u,65u,67u})
    for(bool mixed:{false,true}){
        Shape s{m,k, mixed?68u:64u};Values a(s.m*k),b(k*s.n);
        const I bound=I(1)<<20;
        for(std::size_t q=0;q<k;++q)for(std::size_t j=0;j<s.n;++j)
            b[q*s.n+j]=(j%4==0?bound:j%4==1?-bound:j%4==2?bound-1:-bound+1)*(mixed&&q%2?-1:1);
        for(auto& x:a)x=mixed?I(rng()%(2*bound+1))-bound:bound;
        if(mixed)a.back()=-bound;
        const auto expected=oracle(s,a,b);
        PreparedRight p(s,b);Workspace w;Stats st;
        p.multiply_into(a,w,st);
        require(p.output(w)==expected,"V219 automatic GMP");
        if(available(Isa::avx2)){
            require(st.isa==(available(Isa::avx512bw)?61u:60u)&&st.products==s.m*k*4&&p.right_payload_bytes()==4*k*sizeof(std::int32_t)&&st.retained_right_payload_bytes==p.right_payload_bytes(),"V219 exact payload and ISA");
            auto direct=WidePeriodic::admit(s,b);require(bool(direct),"V219 direct admit");
            direct->multiply_into(a,w,st,true,Isa::avx2);
            require(w.panel_output==expected&&st.isa==60,"V219 forced AVX2 GMP");++forced256;
            if(available(Isa::avx512bw)){
                direct->multiply_into(a,w,st,true,Isa::avx512bw);
                require(w.panel_output==expected&&st.isa==61,"V219 forced AVX512 GMP");++forced512;
            }
            const auto saved=w.panel_output;const auto* ptr=w.panel_output.data();const auto cap=w.panel_output.capacity();const auto receipt=st;
            const auto unchanged=[&]{return w.panel_output==saved&&w.panel_output.data()==ptr&&w.panel_output.capacity()==cap&&st.isa==receipt.isa&&st.products==receipt.products&&st.retained_right_payload_bytes==receipt.retained_right_payload_bytes;};
            if(!available(Isa::avx512bw)){
                bool rejected=false;try{direct->multiply_into(a,w,st,true,Isa::avx512bw);}catch(const std::invalid_argument&){rejected=true;}
                require(rejected&&unchanged(),"V219 unavailable hardware unchanged");++hardware;
            }
            for(auto req:{Isa::scalar,Isa::avx512vnni}){
                bool rejected=false;try{direct->multiply_into(a,w,st,true,req);}catch(const std::invalid_argument&){rejected=true;}
                require(rejected&&unchanged(),"V219 unsupported request unchanged");++request_rejects;
            }
            bool rejected=false;try{direct->multiply_into(a,w,st,false,Isa::avx2);}catch(const std::invalid_argument&){rejected=true;}
            require(rejected&&unchanged(),"V219 disabled request unchanged");++request_rejects;
        }
        p.multiply_into(a,w,st,false);require(p.output(w)==expected&&st.isa==0,"V219 scalar parity");
        auto saved=p.output(w);const auto* ptr=p.output(w).data();auto old=st;
        auto bad=a;bad.back()=(I(1)<<32)+1;bool rejected=false;
        try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&p.output(w)==saved&&p.output(w).data()==ptr&&st.products==old.products,"V219 high-dword invalid A unchanged");++rejects;
        bad=b;bad.back()=(I(1)<<32)+1;rejected=false;
        try{PreparedRight invalid(s,bad);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V219 invalid B outside prefix");++rejects;
        // Change a repeated coordinate or eliminate an entire row;
        // both must reject this route, not silently omit work.
        if(k==129){
            auto broken=b;broken.back()=0;
            require(!WidePeriodic::admit(s,broken),"V219 broken period not admitted");
            PreparedRight q(s,broken);q.multiply_into(a,w,st);require(q.output(w)==oracle(s,a,broken),"V219 broken period fallback GMP");++fallbacks;
            broken=b;std::fill_n(broken.begin()+s.n,s.n,I(0));
            require(!WidePeriodic::admit(s,broken),"V219 sparse not admitted");
            PreparedRight z(s,broken);z.multiply_into(a,w,st);require(z.output(w)==oracle(s,a,broken),"V219 sparse fallback GMP");++fallbacks;
        }
        std::fill(b.begin(),b.end(),I(0));require(p.multiply(a,st)==expected,"V219 immutable B owning GMP");
        ++cases;
    }
    require(cases==18&&rejects==36&&fallbacks==12,"V219 fixture domain");
    require(forced256==(available(Isa::avx2)?18u:0u)&&request_rejects==(available(Isa::avx2)?54u:0u),"V219 AVX2 coverage");
    require(forced512==(available(Isa::avx2)&&available(Isa::avx512bw)?18u:0u),"V219 AVX512 coverage");
    require(hardware==(available(Isa::avx2)&&!available(Isa::avx512bw)?18u:0u),"V219 hardware coverage");
    std::cout<<"V219 GMP cases="<<cases<<" forced256="<<forced256<<" forced512="<<forced512<<" rejects="<<rejects<<" request_rejects="<<request_rejects<<" hardware_rejects="<<hardware<<" fallbacks="<<fallbacks<<"\n";
}
