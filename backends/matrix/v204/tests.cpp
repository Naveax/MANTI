#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <climits>
#include <cfenv>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace manti::matrix204;
static void require(bool condition,const char* text){
    if(!condition)throw std::runtime_error(text);
}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)
        for(std::size_t j=0;j<s.n;++j){
            mpz_class total=0;
            for(std::size_t k=0;k<s.k;++k)
                total+=mpz_class(long(a[i*s.k+k]))*
                       mpz_class(long(b[k*s.n+j]));
            c[i*s.n+j]=std::stoll(total.get_str());
        }
    return c;
}
int main(){
    std::mt19937_64 rng(203101);
    std::size_t cases=0,panel=0,fallback=0,zero=0,singleton=0;
    for(std::size_t m:{1u,8u,33u,64u})
    for(std::size_t k:{1u,8u,17u,64u})
    for(std::size_t n:{1u,8u,33u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(unsigned profile=0;profile<8;++profile){
        Shape s{m,k,n};
        Values a(m*k),b(k*n);
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        for(I& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==1)std::fill(b.begin(),b.end(),0);
        if(profile==2){
            std::fill(b.begin(),b.end(),0);
            b[(k-1)*n]=mag;
        }
        if(profile==3){
            const std::size_t active=
                std::min(k,std::max(std::size_t(2),k/4));
            for(std::size_t t=active;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        }
        if(profile==4||profile==5){
            const auto unique=std::min(n,std::size_t(4));
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t t=0;t<k;++t)
                    b[t*n+j]=b[t*n+j%unique];
        }
        if(profile==5)
            for(std::size_t t=k/2;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        if(profile==6)
            for(std::size_t t=7;t<k;t+=8)
                std::fill_n(b.begin()+t*n,n,0);
        if(profile==7){
            const auto unique=std::min(n,std::size_t(8));
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t t=0;t<k;++t)
                    b[t*n+j]=b[t*n+j%unique];
        }
        const auto expected=oracle(s,a,b);
        PreparedRight prepared(s,b);
        Workspace w;Stats st,own,scalar;
        prepared.multiply_into(a,w,st,true);
        require(prepared.output(w)==expected,"V204 exact workspace GMP");
        require(prepared.multiply(a,own,true)==expected,
                "V204 exact owning GMP");
        prepared.multiply_into(a,w,scalar,false);
        require(prepared.output(w)==expected,
                "V204 explicit scalar GMP");
        require(st.route==prepared.route()&&
                st.original_a_reads==a.size()&&
                st.products<=std::uint64_t(m)*k*n&&
                st.retained_right_payload_bytes==
                    prepared.right_payload_bytes()&&
                st.workspace_capacity_bytes==
                    PreparedRight::workspace_capacity_bytes(w),
                "V204 statistics");
        if(prepared.route()==Route::integer_panel){
            ++panel;
            require(st.exact_panel&&st.products==
                        std::uint64_t(m)*st.active_b_rows*n,
                    "V204 selected panel work");
        }else ++fallback;
        if(profile==1)++zero;
        if(profile==2)++singleton;
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        const auto changed=oracle(s,a,b);
        prepared.multiply_into(a,w,st);
        require(prepared.output(w)==changed,
                "V204 fresh A original B immutability");
        ++cases;
    }
    require(cases==1536&&fallback>0&&
            zero==192&&singleton==192,
            "V204 GMP coverage");


    // Targeted direct execution, rectangular/odd support, multi-chunk,
    // positive and negative extrema, and the INT16_MIN pair hazard.
    std::array<std::size_t,4> executed{};
    std::size_t unsafe=0,wide=0;
    for(std::size_t m:{1u,5u,9u})
    for(std::size_t k:{2u,17u,65u,512u})
    for(I magnitude:{I(63),I(32767),I(32768),I(1)<<20}){
        Shape s{m,k,32};Values a(m*k),b(k*32);
        for(std::size_t j=0;j<a.size();++j)
            a[j]=magnitude==32768?-32768:(j%2?-magnitude:magnitude);
        for(std::size_t j=0;j<b.size();++j)
            b[j]=magnitude==32768?-32768:((j/32+j)%2?32767:-32767);
        if(magnitude==32768)std::fill(b.begin(),b.end(),I(-32768));
        if(k>2)std::fill_n(b.begin()+32,32,I{0});
        const auto expected=oracle(s,a,b);
        NarrowRight direct(s,b);
        for(auto isa:{Isa::scalar,Isa::avx2,Isa::avx512bw,Isa::avx512vnni}){
            if(!available(isa))continue;
            Workspace w;Stats st;
            direct.multiply_into(a,w,st,isa);
            require(w.panel_output==expected,"V204 forced exact ISA");
            if(magnitude==32768||magnitude==(I(1)<<20)){
                require(st.isa==0&&st.pair_budget_used==0,"V204 unsafe pair must not execute");
                if(magnitude==32768)++unsafe;else ++wide;
            }else{
                require(st.isa==unsigned(isa),"V204 requested ISA not executed");
                ++executed[isa==Isa::scalar?0:unsigned(isa)-45];
            }
            const auto saved=w.panel_output;
            const auto packed=w.packed_a;
            const auto saved_stats=st;
            Values invalid=a;invalid[k>2?1:0]=(I(1)<<20)+1;
            bool rejected=false;
            try{direct.multiply_into(invalid,w,st,isa);}catch(const std::range_error&){rejected=true;}
            require(rejected&&w.panel_output==saved&&w.packed_a==packed&&st.isa==saved_stats.isa&&st.products==saved_stats.products,"V204 invalid omitted A coordinate state");
            rejected=false;
            try{direct.multiply_into(w.panel_output,w,st,isa);}catch(const std::invalid_argument&){rejected=true;}
            require(rejected&&w.panel_output==saved,"V204 alias state");
        }
    }
    require(pair_budget(32768,32768,256)==0&&pair_budget(32767,32767,256)==1&&pair_budget(63,63,256)==256,"V204 exact pair bound");
    for(unsigned i=0;i<4;++i){
        const auto isa=i==0?Isa::scalar:static_cast<Isa>(45+i);
        require(executed[i]==(available(isa)?24u:0u),"V204 target coverage");
        std::cout<<"V204 ISA "<<unsigned(isa)<<" executed="<<executed[i]<<" "<<(available(isa)?"PASS":"UNSUPPORTED")<<"\n";
    }
    std::cout<<"V204 GMP cases="<<cases<<" new_panel="<<panel<<" fallback="<<fallback<<" unsafe_pair_fallback="<<unsafe<<" wide_A_fallback="<<wide<<"\n";
}
