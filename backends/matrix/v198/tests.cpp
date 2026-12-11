#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti::matrix198;
static void req(bool pass,const char* message){
    if(!pass)throw std::runtime_error(message);
}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values c(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)
        for(std::size_t j=0;j<s.n;++j){
            mpz_class sum=0;
            for(std::size_t k=0;k<s.k;++k)
                sum+=mpz_class(long(a[i*s.k+k]))*
                     mpz_class(long(b[k*s.n+j]));
            c[i*s.n+j]=std::stoll(sum.get_str());
        }
    return c;
}
int main(){
    std::mt19937_64 rng(198101);
    std::size_t cases=0,tiny=0,narrow=0,wide=0,reduced=0,legacy=0,periodic_count=0;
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
                    b[t*n+j]=b[t*n+(j%unique)];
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
                    b[t*n+j]=b[t*n+(j%unique)];
        }
        const auto expected=oracle(s,a,b);
        PreparedRight p(s,b);
        Workspace w;Stats st,owned_st,scalar_st;
        p.multiply_into(a,w,st);
        req(p.output(w)==expected,"V198 GMP workspace exact");
        const auto owned=p.multiply(a,owned_st);
        p.multiply_into(a,w,scalar_st,false);
        req(owned==expected&&p.output(w)==expected,
            "V198 GMP owning+ISA-off exact");
        req(st.original_a_reads==a.size()&&
            st.products<=std::uint64_t(m)*k*n&&
            st.retained_right_payload_bytes==p.right_payload_bytes()&&
            st.workspace_capacity_bytes==
                PreparedRight::workspace_capacity_bytes(w)&&
            st.route==p.route(),"V198 accounting");
        switch(p.route()){
        case Route::tiny32_direct:++tiny;break;
        case Route::narrow191_direct:++narrow;break;
        case Route::wide194_direct:++wide;break;
        case Route::reduced190_direct:++reduced;break;
        case Route::previous197:++legacy;break;
        case Route::periodic4_direct:++periodic_count;break;
        }
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        const auto next=oracle(s,a,b);
        p.multiply_into(a,w,st);
        req(p.output(w)==next,"V198 changed original A parity");
        ++cases;
    }
    req(cases==1536&&tiny&&narrow&&wide&&reduced&&legacy&&periodic_count,
        "V198 route GMP fixture coverage");

    // 16x16 signed20 dense, full-B privately retained by direct int32.
    Shape small{16,16,16};
    Values a(small.m*small.k),b(small.k*small.n);
    for(std::size_t x=0;x<a.size();++x)
        a[x]=(x%3==0)?-(I(1)<<20):I(1)<<20;
    for(std::size_t k=0;k<small.k;++k)
        for(std::size_t j=0;j<small.n;++j)
            b[k*small.n+j]=(I(1)<<20)-I((k*17+j*11)%1501);
    PreparedRight tiny_p(small,b);
    req(tiny_p.route()==Route::tiny32_direct,
        "tiny direct route chosen");
    const auto original=oracle(small,a,b);
    b.assign(b.size(),-13);
    Workspace w;Stats st;
    tiny_p.multiply_into(a,w,st);
    req(tiny_p.output(w)==original&&st.exact_direct&&
        tiny_p.right_payload_bytes()==small.k*small.n*4,
        "tiny signed20 exact snapshot");
    auto before=tiny_p.output(w);
    Stats sentinel;sentinel.products=173;sentinel.original_a_reads=277;
    try{tiny_p.multiply_into({1},w,sentinel);
        throw std::runtime_error("tiny wrong shape accepted");}
    catch(const std::invalid_argument&){}
    auto bad_a=a;bad_a[small.k-1]=INT64_MIN;
    try{tiny_p.multiply_into(bad_a,w,sentinel);
        throw std::runtime_error("tiny bad A range accepted");}
    catch(const std::range_error&){}
    try{tiny_p.multiply_into(w.tiny_output,w,sentinel);
        throw std::runtime_error("tiny alias accepted");}
    catch(const std::invalid_argument&){}
    req(tiny_p.output(w)==before&&sentinel.products==173&&
        sentinel.original_a_reads==277,"tiny rejection transaction");

    // Wide signed20 directly uses existing proven V194 wide32 AVX2.
    Shape dense{65,64,129};
    Values da(dense.m*dense.k),db(dense.k*dense.n);
    for(std::size_t i=0;i<da.size();++i)
        da[i]=i%5?I(1)<<20:-(I(1)<<20);
    for(std::size_t k=0;k<dense.k;++k)
        for(std::size_t j=0;j<dense.n;++j)
            db[k*dense.n+j]=(k%2)?
                -(I(1)<<20)+I(j*791+k*17):
                (I(1)<<20)-I(j*791+k*17);
    PreparedRight dp(dense,db);
    req(dp.route()==Route::wide194_direct,"wide direct V194 routing");
    Workspace dw;Stats ds;
    dp.multiply_into(da,dw,ds);
    req(dp.output(dw)==oracle(dense,da,db),
        "wide signed20 4/2/1 rows and odd n GMP");
    dp.multiply_into(da,dw,ds,false);
    req(dp.output(dw)==oracle(dense,da,db),"wide forced scalar exact");

    // Full narrow B, cached paired path direct to V191, no wrapper chain.
    Values nb(dense.k*dense.n),na(dense.m*dense.k,32767);
    for(std::size_t k=0;k<dense.k;++k)
        for(std::size_t j=0;j<dense.n;++j)
            nb[k*dense.n+j]=I((k*37+j*11)%32767)-16000;
    PreparedRight np(dense,nb);
    req(np.route()==Route::narrow191_direct,"narrow direct V191 routing");
    Workspace nw;Stats ns;
    np.multiply_into(na,nw,ns);
    req(np.output(nw)==oracle(dense,na,nb),"paired-narrow exact");
    np.multiply_into(na,nw,ns,false);
    req(np.output(nw)==oracle(dense,na,nb),"narrow scalar exact");

    // Large half-supported nonperiodic B uses direct exact V190.
    Shape semi{65,128,129};
    Values sa(semi.m*semi.k,31),sb(semi.k*semi.n,0);
    for(std::size_t k=0;k<64;++k)
        for(std::size_t j=0;j<semi.n;++j)
            sb[k*semi.n+j]=I((k*19)%97)-48+I(j*3);
    PreparedRight sp(semi,sb);
    req(sp.route()==Route::reduced190_direct,"exact support V190 direct");
    Workspace sw;Stats ss;
    sp.multiply_into(sa,sw,ss);
    req(sp.output(sw)==oracle(semi,sa,sb),"half-supported exact");
    sp.multiply_into(sa,sw,ss,false);
    req(sp.output(sw)==oracle(semi,sa,sb),
        "half-supported no-ISA exact");

    // Preserve V196 exact four-column periodic direct route.
    Shape periodic{65,33,64};
    Values pa(periodic.m*periodic.k,17),
           pb(periodic.k*periodic.n);
    for(std::size_t k=0;k<periodic.k;++k)
        for(std::size_t j=0;j<periodic.n;++j)
            pb[k*periodic.n+j]=I(k*7+(j%4)*11-31);
    PreparedRight keep(periodic,pb);
    req(keep.route()==Route::periodic4_direct,"periodic direct preservation");
    Workspace pw;Stats ps;
    keep.multiply_into(pa,pw,ps);
    req(keep.output(pw)==oracle(periodic,pa,pb),
        "periodic proven route maintained");

    try{PreparedRight bad(small,{1});
        throw std::runtime_error("invalid B size accepted");}
    catch(const std::invalid_argument&){}
    b[8]=INT64_MIN;
    try{PreparedRight bad(small,b);
        throw std::runtime_error("unsampled B invalid accepted");}
    catch(const std::range_error&){}
    try{PreparedRight bad({513,2,2},Values(4,0));
        throw std::runtime_error("oversize B accepted");}
    catch(const std::invalid_argument&){}

    Shape max_s{2,512,9};
    Values ma(max_s.m*max_s.k,I(1)<<20),
           mb(max_s.k*max_s.n,I(1)<<20);
    mb[0]=-(I(1)<<20);
    PreparedRight max_p(max_s,mb);
    Workspace mw;Stats ms;
    max_p.multiply_into(ma,mw,ms);
    req(max_p.output(mw)==oracle(max_s,ma,mb),
        "full 2^49 signed64 exact bound");

    std::cout<<"GMP_cases="<<cases<<" tiny="<<tiny
             <<" narrow="<<narrow<<" wide="<<wide
             <<" reduced="<<reduced<<" legacy="<<legacy
             <<" periodic="<<periodic_count
             <<" immutable=PASS alias=PASS odd_n=PASS k512=PASS"
             <<" ALL_PARITY_PASS\n";
}
