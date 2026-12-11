#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace manti::matrix200;
static void require(bool ok,const char* msg){
    if(!ok)throw std::runtime_error(msg);
}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values out(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)
        for(std::size_t j=0;j<s.n;++j){
            mpz_class sum=0;
            for(std::size_t k=0;k<s.k;++k)
                sum+=mpz_class(long(a[i*s.k+k]))*
                     mpz_class(long(b[k*s.n+j]));
            out[i*s.n+j]=std::stoll(sum.get_str());
        }
    return out;
}
int main(){
    std::mt19937_64 rng(200101);
    std::size_t cases=0,zero=0,singleton=0,tiny=0,legacy=0,tiny_simd=0;
    for(std::size_t m:{1u,8u,33u,64u})
    for(std::size_t k:{1u,8u,17u,64u})
    for(std::size_t n:{1u,8u,33u,64u})
    for(I mag:{I(63),I(32767),I(1)<<20})
    for(unsigned profile=0;profile<8;++profile){
        Shape s{m,k,n};
        Values a(m*k),b(k*n);
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==1)std::fill(b.begin(),b.end(),0);
        if(profile==2){
            std::fill(b.begin(),b.end(),0);
            b[(k-1)*n]=mag;
        }
        if(profile==3){
            const auto active=std::min(k,std::max(std::size_t(2),k/4));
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
        require(prepared.output(w)==expected,"V200 GMP workspace exact");
        require(prepared.multiply(a,own,true)==expected,
                "V200 GMP owned exact");
        prepared.multiply_into(a,w,scalar,false);
        require(prepared.output(w)==expected,
                "V200 GMP explicit scalar exact");
        require(st.original_a_reads==a.size()&&
                st.products<=std::uint64_t(m)*k*n&&
                st.right_payload_bytes==prepared.right_payload_bytes()&&
                st.workspace_capacity_bytes==
                    PreparedRight::workspace_capacity_bytes(w)&&
                st.route==prepared.route(),
                "V200 statistical accounting");
        switch(prepared.route()){
        case Route::exact_zero:
            ++zero;
            require(st.direct&&st.products==0&&
                    prepared.right_payload_bytes()==0,
                    "exact-zero no B allocation");
            break;
        case Route::exact_singleton:
            ++singleton;
            require(st.direct&&st.products==m*n&&
                    prepared.right_payload_bytes()==n*4,
                    "singleton only n packed signed32");
            break;
        case Route::tiny_dense32:
            ++tiny;
            require(st.direct&&st.products==
                    std::uint64_t(m)*k*n,
                    "tiny full exact work");
            if(st.simd)++tiny_simd;
            break;
        case Route::previous199:
            ++legacy;
            require(!st.direct,"single legacy fallback");
            break;
        }
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        const auto changed=oracle(s,a,b);
        prepared.multiply_into(a,w,st,true);
        require(prepared.output(w)==changed,
                "V200 fresh A immutable B");
        ++cases;
    }
    require(cases==1536&&zero>=192&&singleton>=192&&
            tiny>0&&tiny_simd>0&&legacy>0,
            "V200 exact GMP case coverage");

    // Tiny: B snapshot, signed20 extreme inputs, full 64-bit SIMD
    // accumulation and forced-scalar fallbacks (n not multiple of 8).
    Shape small{16,17,9};
    Values ta(small.m*small.k),tb(small.k*small.n);
    for(std::size_t i=0;i<ta.size();++i)
        ta[i]=i%3?I(1)<<20:-(I(1)<<20);
    for(std::size_t k=0;k<small.k;++k)
        for(std::size_t j=0;j<small.n;++j)
            tb[k*small.n+j]=(k%2)?
                -(I(1)<<20)+I(j*317+k*13):
                (I(1)<<20)-I(j*317+k*13);
    PreparedRight tp(small,tb);
    require(tp.route()==Route::tiny_dense32,"tiny signed20 route");
    const auto expected=oracle(small,ta,tb);
    tb.assign(tb.size(),-3);
    Workspace w;Stats st;
    tp.multiply_into(ta,w,st);
    require(tp.output(w)==expected&&
            tp.right_payload_bytes()==small.k*small.n*4,
            "tiny signed20 B snapshot");
    if(manti::matrix172::avx2_available())
        require(st.simd&&st.isa==40,
                "tiny signed20 AVX2 target executed");
    tp.multiply_into(ta,w,st,false);
    require(tp.output(w)==expected&&!st.simd,
            "tiny n9 tail scalar parity");

    // Invalid A shape/magnitude (including B-elided coordinates)
    // and workspace aliases must leave output and stats unchanged.
    const auto before=w.output;
    Stats sentinel;sentinel.products=771;sentinel.original_a_reads=439;
    try{tp.multiply_into({1},w,sentinel);
        throw std::runtime_error("tiny bad A shape accepted");}
    catch(const std::invalid_argument&){}
    auto bad=ta;bad[small.k-1]=INT64_MIN;
    try{tp.multiply_into(bad,w,sentinel);
        throw std::runtime_error("tiny bad A magnitude accepted");}
    catch(const std::range_error&){}
    try{tp.multiply_into(w.output,w,sentinel);
        throw std::runtime_error("tiny output alias accepted");}
    catch(const std::invalid_argument&){}
    try{tp.multiply_into(w.legacy.panel_output,w,sentinel);
        throw std::runtime_error("nested output alias accepted");}
    catch(const std::invalid_argument&){}
    require(before==w.output&&sentinel.products==771&&
            sentinel.original_a_reads==439,
            "rejected A is transactional");

    // A singleton at the LAST inner coordinate is selected without
    // retaining or validating B via V199's nested engine chain.
    Shape sh{65,65,72};
    Values a(sh.m*sh.k,I(1)<<20),b(sh.k*sh.n,I{0});
    for(std::size_t j=0;j<sh.n;++j)
        b[(sh.k-1)*sh.n+j]=j%2?-(I(1)<<20):(I(1)<<20);
    PreparedRight sp(sh,b);
    require(sp.route()==Route::exact_singleton&&
            sp.right_payload_bytes()==sh.n*4,
            "large singleton exact compact B");
    const auto full=oracle(sh,a,b);
    b.assign(b.size(),-17);
    Workspace sw;Stats ss;
    sp.multiply_into(a,sw,ss);
    require(sp.output(sw)==full,"last coordinate signed20 exact");
    auto invalid=a;invalid[0]=INT64_MIN;
    auto prior=sw.output;
    try{sp.multiply_into(invalid,sw,ss);
        throw std::runtime_error("elided A unchecked");}
    catch(const std::range_error&){}
    require(prior==sw.output,"elided invalid A unchanged");

    Shape zeros{65,65,72};
    Values zb(zeros.k*zeros.n,0),za(zeros.m*zeros.k,7);
    PreparedRight zp(zeros,zb);
    require(zp.route()==Route::exact_zero&&
            zp.right_payload_bytes()==0,"zero B no heap payload");
    Workspace zw;Stats zs;
    zp.multiply_into(za,zw,zs);
    require(zp.output(zw)==oracle(zeros,za,zb),
            "zero true full matrix result");

    // The sampled prefix may be all zeros but an interior original B
    // coordinate nonzero. Only a complete scan proves zero/singleton.
    Values hidden(zeros.k*zeros.n,0);
    hidden[7*zeros.n+11]=13;
    hidden[9*zeros.n+3]=-7;
    PreparedRight notzero(zeros,hidden);
    require(notzero.route()==Route::previous199,
            "unsampled interior multi-support cannot prove trivial");
    Workspace hw;Stats hs;
    notzero.multiply_into(za,hw,hs);
    require(notzero.output(hw)==oracle(zeros,za,hidden),
            "hidden nonzero B fallback exact");
    hidden[23*zeros.n+33]=INT64_MIN;
    try{PreparedRight invalidB(zeros,hidden);
        throw std::runtime_error("hidden invalid B accepted");}
    catch(const std::range_error&){}
    try{PreparedRight invalidB(small,{1});
        throw std::runtime_error("bad B shape accepted");}
    catch(const std::invalid_argument&){}
    try{PreparedRight invalidB({513,2,2},Values(4,0));
        throw std::runtime_error("oversized B accepted");}
    catch(const std::invalid_argument&){}

    Shape boundary{2,512,9};
    Values max_a(boundary.m*boundary.k,I(1)<<20),
           max_b(boundary.k*boundary.n,I(1)<<20);
    max_b[0]=-(I(1)<<20);
    PreparedRight big(boundary,max_b);
    Workspace bw;Stats bs;
    big.multiply_into(max_a,bw,bs);
    require(big.output(bw)==oracle(boundary,max_a,max_b),
            "k512 exact signed64 upper bound");

    std::cout<<"GMP_cases="<<cases<<" zero="<<zero
             <<" singleton="<<singleton<<" tiny="<<tiny
             <<" tiny_AVX2="<<tiny_simd<<" fallback="<<legacy
             <<" hidden_B=PASS alias=PASS immutable=PASS"
             <<" k512=PASS ALL_PARITY_PASS\n";
}
