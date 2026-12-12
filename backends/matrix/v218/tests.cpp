#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
#include <limits>
#include <array>
#include <cstring>
using namespace manti::matrix218;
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
static void range_differential(){
    const I low=std::numeric_limits<I>::min(),high=std::numeric_limits<I>::max();
    const std::array<I,18> edges{low,low+1,-(I(1)<<32)-1,-1048577,-1048576,-1048575,-32769,-32768,-32767,-1,0,32767,32768,1048575,1048576,1048577,(I(1)<<32)+1,high};
    std::size_t cases=0,vector_cases=0;
    auto check=[&](const Values& a){
        bool valid=true,narrow=true;
        for(I x:a){valid&=x>=-1048576&&x<=1048576;narrow&=x>=-32768&&x<=32767;}
        for(bool simd:{false,true}){
            bool rejected=false,result=false;
            try{result=validate_narrow(a.data(),a.size(),simd);}catch(const std::range_error&){rejected=true;}
            require(rejected==!valid&&(!valid||result==narrow),"V218 full range differential");
            if(simd&&available(Isa::avx2))++vector_cases;
        }
        ++cases;
    };
    for(std::size_t n=1;n<=65;++n)for(std::size_t i=0;i<n;++i)for(I x:edges){Values a(n,0);a[i]=x;check(a);}
    std::mt19937_64 rng(218903);
    for(std::size_t i=0;i<20000;++i){
        Values a(1+rng()%65);
        for(auto& x:a){std::uint64_t raw=rng();std::memcpy(&x,&raw,sizeof x);
            if(i%3==0)x=I(rng()%65536)-32768;
            else if(i%3==1)x=I(rng()%2097153)-1048576;
        }
        check(a);
    }
    require(cases==58610&&vector_cases==(available(Isa::avx2)?58610u:0u),"V218 range proof coverage");
    std::cout<<"V218 range_cases="<<cases<<" vector_range_cases="<<vector_cases<<"\n";
}
int main(){
    range_differential();
    std::mt19937_64 rng(218901);
    std::size_t cases=0,madd256=0,madd512=0,wide256=0,wide512=0,rejects=0,hardware=0;
    for(std::size_t k:{128u,129u,512u})
    for(std::size_t p:{4u,8u})
    for(I mode:{I(0),I(1),I(2),I(3)}){
        Shape s{64,k,64+p};Values a(s.m*k),b(k*s.n);
        for(std::size_t q=0;q<k;++q)for(std::size_t j=0;j<s.n;++j)
            b[q*s.n+j]=j%p==0?-127:I(j%p);
        for(auto& x:a)x=mode==0?I(rng()%127)-63:mode==1?-32768:mode==2?32768:(I(1)<<20);
        if(mode==3)a.back()=-(I(1)<<20);
        auto expected=oracle(s,a,b);
        PreparedRight prepared(s,b);Workspace w;Stats st;
        prepared.multiply_into(a,w,st);require(prepared.output(w)==expected,"V218 automatic GMP");
        if(available(Isa::avx2)){
            const bool narrow=mode<2;
            require(st.isa==(available(Isa::avx512bw)?(narrow?57u:59u):(narrow?56u:58u)),"V218 automatic ISA");
            require(prepared.right_payload_bytes()==k*p*sizeof(std::int16_t)&&st.products==s.m*k*p,"V218 compact payload proof");
            auto direct=NarrowPeriodic::admit(s,b);require(bool(direct),"V218 narrow admission");
            direct->multiply_into(a,w,st,true,Isa::avx2);
            require(w.panel_output==expected&&st.isa==(narrow?56u:58u),"V218 forced AVX2 GMP");
            if(narrow)++madd256;else ++wide256;
            if(available(Isa::avx512bw)){
                direct->multiply_into(a,w,st,true,Isa::avx512bw);
                require(w.panel_output==expected&&st.isa==(narrow?57u:59u),"V218 forced AVX512 GMP");
                if(narrow)++madd512;else ++wide512;
            }else{
                const auto saved=w.panel_output;const auto ptr=w.panel_output.data();const auto isa=st.isa;
                bool rejected=false;try{direct->multiply_into(a,w,st,true,Isa::avx512bw);}catch(const std::invalid_argument&){rejected=true;}
                require(rejected&&w.panel_output==saved&&w.panel_output.data()==ptr&&st.isa==isa,"V218 unavailable ISA unchanged");
                ++hardware;
            }
            require(prepared.multiply(a,st)==expected,"V218 owning GMP");
        }
        prepared.multiply_into(a,w,st,false);
        require(prepared.output(w)==expected&&st.isa==0,"V218 scalar GMP");
        auto saved=prepared.output(w);const auto* ptr=prepared.output(w).data();const auto isa=st.isa;
        auto bad=a;bad.back()=std::numeric_limits<I>::min();bool rejected=false;
        try{prepared.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&prepared.output(w)==saved&&prepared.output(w).data()==ptr&&st.isa==isa,"V218 invalid A unchanged");++rejects;
        bad=b;bad.back()=(I(1)<<20)+1;rejected=false;
        try{PreparedRight q(s,bad);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V218 invalid B outside prefix");++rejects;
        auto broken=b;broken.back()+=1;
        require(!NarrowPeriodic::admit(s,broken),"V218 broken period not admitted");
        PreparedRight fallback(s,broken);
        fallback.multiply_into(a,w,st);require(fallback.output(w)==oracle(s,a,broken),"V218 broken period exact fallback");
        std::fill(b.begin(),b.end(),0);
        prepared.multiply_into(a,w,st);require(prepared.output(w)==expected,"V218 immutable B");
        ++cases;
    }
    require(cases==24&&rejects==48,"V218 fixture domain");
    require(madd256==(available(Isa::avx2)?12u:0u)&&wide256==madd256,"V218 AVX2 coverage");
    require(madd512==(available(Isa::avx2)&&available(Isa::avx512bw)?12u:0u)&&wide512==madd512,"V218 AVX512 coverage");
    require(hardware==(available(Isa::avx2)&&!available(Isa::avx512bw)?24u:0u),"V218 unavailable hardware coverage");
    std::cout<<"V218 GMP cases="<<cases<<" madd256="<<madd256<<" madd512="<<madd512<<" wide256="<<wide256<<" wide512="<<wide512<<" rejects="<<rejects<<" hardware_rejects="<<hardware<<"\n";
}
