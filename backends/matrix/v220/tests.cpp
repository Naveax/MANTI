#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
#include <limits>
using namespace manti::matrix220;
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
    std::mt19937_64 rng(220901);
    std::size_t cases=0,forced256=0,forced512=0,hardware=0,rejects=0,fallbacks=0,request_rejects=0;
    for(std::size_t active:{31u,64u,129u})
    for(bool tail:{false,true})
    for(bool wide:{false,true}){
        Shape s{tail?65u:64u,130,tail?68u:64u};Values a(s.m*s.k),b(s.k*s.n,0);
        for(std::size_t q=0;q<active;++q)for(std::size_t j=0;j<s.n;++j)
            b[q*s.n+j]=(j%4==0?-127:I(j%4))*(q%2?-1:1);
        for(auto& x:a)x=wide?I(rng()%2097153)-1048576:I(rng()%65536)-32768;
        a.back()=wide?1048576:-32768;
        auto expected=oracle(s,a,b);
        PreparedRight p(s,b);Workspace w;Stats st;
        p.multiply_into(a,w,st);require(p.output(w)==expected,"V220 automatic GMP");
        if(available(Isa::avx2)){
            require(st.isa==(available(Isa::avx512bw)?(wide?65u:63u):(wide?64u:62u))&&st.active_b_rows==active&&st.original_a_reads==a.size()&&st.products==s.m*active*4&&p.right_payload_bytes()==active*4*sizeof(std::int16_t),"V220 prefix payload and receipt");
            auto d=PrefixPeriodic::admit(s,b);require(bool(d),"V220 prefix direct");
            d->multiply_into(a,w,st,true,Isa::avx2);
            require(w.panel_output==expected&&st.isa==(wide?64u:62u),"V220 forced AVX2 GMP");++forced256;
            if(available(Isa::avx512bw)){
                d->multiply_into(a,w,st,true,Isa::avx512bw);
                require(w.panel_output==expected&&st.isa==(wide?65u:63u),"V220 forced AVX512 GMP");++forced512;
            }
            const auto saved=w.panel_output;const auto* ptr=w.panel_output.data();const auto cap=w.panel_output.capacity();const auto receipt=st;
            auto unchanged=[&]{return w.panel_output==saved&&w.panel_output.data()==ptr&&w.panel_output.capacity()==cap&&st.isa==receipt.isa&&st.products==receipt.products&&st.original_a_reads==receipt.original_a_reads;};
            if(!available(Isa::avx512bw)){
                bool rejected=false;try{d->multiply_into(a,w,st,true,Isa::avx512bw);}catch(const std::invalid_argument&){rejected=true;}
                require(rejected&&unchanged(),"V220 unavailable hardware");++hardware;
            }
            for(auto req:{Isa::scalar,Isa::avx512vnni}){
                bool rejected=false;try{d->multiply_into(a,w,st,true,req);}catch(const std::invalid_argument&){rejected=true;}
                require(rejected&&unchanged(),"V220 invalid ISA");++request_rejects;
            }
            bool rejected=false;try{d->multiply_into(a,w,st,false,Isa::avx2);}catch(const std::invalid_argument&){rejected=true;}
            require(rejected&&unchanged(),"V220 disabled ISA");++request_rejects;
        }
        p.multiply_into(a,w,st,false);require(p.output(w)==expected&&st.isa==0,"V220 scalar GMP");
        auto saved=p.output(w);const auto* ptr=p.output(w).data();auto old=st;
        auto bad=a;bad.back()=(I(1)<<32)+1;bool rejected=false;
        try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&p.output(w)==saved&&p.output(w).data()==ptr&&st.products==old.products,"V220 eliminated A rejected");++rejects;
        bad=b;bad.back()=(I(1)<<32)+1;rejected=false;
        try{PreparedRight invalid(s,bad);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V220 eliminated B rejected");++rejects;
        if(active==64){
            auto other=b;std::fill_n(other.begin()+s.n,s.n,I(0));
            require(!PrefixPeriodic::admit(s,other),"V220 noncontiguous support fallback");
            PreparedRight q(s,other);q.multiply_into(a,w,st);require(q.output(w)==oracle(s,a,other),"V220 gap GMP");++fallbacks;
            other=b;other.back()=1;
            require(!PrefixPeriodic::admit(s,other),"V220 broken suffix fallback");
            PreparedRight z(s,other);z.multiply_into(a,w,st);require(z.output(w)==oracle(s,a,other),"V220 broken suffix GMP");++fallbacks;
        }
        std::fill(b.begin(),b.end(),0);require(p.multiply(a,st)==expected,"V220 immutable prepared B");
        ++cases;
    }
    require(cases==12&&rejects==24&&fallbacks==8,"V220 fixture domain");
    require(forced256==(available(Isa::avx2)?12u:0u)&&request_rejects==(available(Isa::avx2)?36u:0u),"V220 AVX2 coverage");
    require(forced512==(available(Isa::avx2)&&available(Isa::avx512bw)?12u:0u),"V220 AVX512 coverage");
    require(hardware==(available(Isa::avx2)&&!available(Isa::avx512bw)?12u:0u),"V220 hardware coverage");
    std::cout<<"V220 GMP cases="<<cases<<" forced256="<<forced256<<" forced512="<<forced512<<" rejects="<<rejects<<" request_rejects="<<request_rejects<<" hardware_rejects="<<hardware<<" fallbacks="<<fallbacks<<"\n";
}
