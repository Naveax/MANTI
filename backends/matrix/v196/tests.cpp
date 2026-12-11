#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti::matrix196;

static void require(bool ok,const char* message){
    if(!ok)throw std::runtime_error(message);
}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values result(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)
        for(std::size_t j=0;j<s.n;++j){
            mpz_class sum=0;
            for(std::size_t k=0;k<s.k;++k)
                sum+=mpz_class(long(a[i*s.k+k]))*
                     mpz_class(long(b[k*s.n+j]));
            result[i*s.n+j]=std::stoll(sum.get_str());
        }
    return result;
}
int main(){
    std::mt19937_64 rng(196101);
    std::size_t cases=0,periodic=0,legacy=0,periodic_simd=0;
    std::size_t zero=0,singleton=0;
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
        PreparedRight prepared(s,b);
        Stats st,own,scalar;
        Workspace w;
        prepared.multiply_into(a,w,st,true);
        require(prepared.output(w)==expected,
                "V196 GMP exact selected workspace");
        auto owned=prepared.multiply(a,own,true);
        prepared.multiply_into(a,w,scalar,false);
        require(owned==expected&&prepared.output(w)==expected,
                "V196 owning and SIMD-disabled exact");
        require(st.original_a_reads==a.size()&&
                st.products<=std::uint64_t(m)*k*n&&
                st.right_payload_bytes==prepared.right_payload_bytes()&&
                st.workspace_capacity_bytes==
                    PreparedRight::workspace_capacity_bytes(w)&&
                st.route==prepared.route(),
                "V196 stats/retained payload");
        if(prepared.route()==Route::periodic4_direct){
            ++periodic;
            require(st.periodic_proven&&st.exact_columns==4&&
                    st.active_b_rows>=2,"verified four-column route");
            if(st.simd)++periodic_simd;
        }else{
            ++legacy;
            require(!st.periodic_proven,"fallback metadata");
        }
        if(profile==1)++zero;
        if(profile==2)++singleton;
        // Reused B must never assume A has not changed.
        for(I& x:a)x=I(rng()%(2*mag+1))-mag;
        const auto next=oracle(s,a,b);
        prepared.multiply_into(a,w,st,true);
        require(prepared.output(w)==next,
                "V196 fresh A full parity");
        ++cases;
    }
    require(cases==1536&&periodic>0&&legacy>0&&
            periodic_simd>0&&zero==192&&singleton==192,
            "V196 GMP fixture coverage");

    // Four unique signed20 columns, full original B at odd k=33,
    // output n=9 (AVX2 4-column stores plus one-column scalar tail),
    // and m=65 (4/2/1 A-row tiles).
    Shape odd{65,33,9};
    Values left(odd.m*odd.k),right(odd.k*odd.n);
    for(std::size_t i=0;i<left.size();++i)
        left[i]=(i%3==0)?-(I(1)<<20):(I(1)<<20);
    for(std::size_t k=0;k<odd.k;++k)
        for(std::size_t j=0;j<odd.n;++j)
            right[k*odd.n+j]=(k+j%4)%3==0?
                -(I(1)<<20)+I(j%4):
                (I(1)<<20)-I((k*17+j%4)%1021);
    PreparedRight odd_p(odd,right);
    require(odd_p.route()==Route::periodic4_direct,
            "odd n exact periodic B must be selected");
    const auto expected=oracle(odd,left,right);
    right.assign(right.size(),-3);
    Workspace work;Stats st;
    odd_p.multiply_into(left,work,st,true);
    require(odd_p.output(work)==expected&&
            st.active_b_rows==odd.k&&st.exact_columns==4,
            "snapshot signed64 odd tail exact");
    if(manti::matrix172::avx2_available())
        require(st.simd&&st.isa==36,"periodic4 AVX2 actually executed");
    odd_p.multiply_into(left,work,st,false);
    require(!st.simd&&odd_p.output(work)==expected,
            "periodic4 scalar fallback exact");

    // B inner support reduction with four unique columns and A invalid
    // coordinate outside the reduced support must still be rejected.
    Shape sparse{17,17,16};
    Values sparse_a(sparse.m*sparse.k,3),sparse_b(sparse.k*sparse.n);
    for(std::size_t k=0;k<sparse.k;++k)
        for(std::size_t j=0;j<sparse.n;++j)
            sparse_b[k*sparse.n+j]=k<5?
                I(7*k+11*(j%4)-45):0;
    PreparedRight subset(sparse,sparse_b);
    require(subset.route()==Route::periodic4_direct,
            "sparse B exact periodic selected");
    Workspace w;Stats stats;
    subset.multiply_into(sparse_a,w,stats);
    require(subset.output(w)==oracle(sparse,sparse_a,sparse_b)&&
            stats.active_b_rows==5,
            "sparse inner original coordinate reconstruction");
    auto output_before=w.output;
    Stats sentinel;sentinel.products=733;sentinel.original_a_reads=339;
    try{subset.multiply_into({1},w,sentinel);
        throw std::runtime_error("bad A shape accepted");}
    catch(const std::invalid_argument&){}
    Values bad=sparse_a;bad[16]=INT64_MIN;
    try{subset.multiply_into(bad,w,sentinel);
        throw std::runtime_error("invalid eliminated A accepted");}
    catch(const std::range_error&){}
    try{subset.multiply_into(w.output,w,sentinel);
        throw std::runtime_error("output alias accepted");}
    catch(const std::invalid_argument&){}
    try{subset.multiply_into(w.legacy.output,w,sentinel);
        throw std::runtime_error("legacy output alias accepted");}
    catch(const std::invalid_argument&){}
    require(output_before==w.output&&sentinel.products==733&&
            sentinel.original_a_reads==339,
            "invalid A and alias transactional");

    // Four-column sample hint matches, but one unsampled B coordinate
    // differs. Exact full B comparison MUST route to V195 fallback.
    Shape collision{8,17,33};
    Values collision_b(collision.k*collision.n);
    for(std::size_t k=0;k<collision.k;++k)
        for(std::size_t j=0;j<collision.n;++j)
            collision_b[k*collision.n+j]=I((k+1)*7+j%4);
    collision_b[3*collision.n+12]+=1;
    PreparedRight reject(collision,collision_b);
    require(reject.route()==Route::previous195,
            "nonperiodic hidden B mismatch must reject fast path");
    Values collision_a(collision.m*collision.k,43);
    Workspace cw;Stats cs;
    reject.multiply_into(collision_a,cw,cs);
    require(reject.output(cw)==oracle(collision,collision_a,collision_b),
            "adversarial nonperiodic B fallback exact");
    collision_b[7*collision.n+12]=INT64_MIN;
    try{PreparedRight invalid(collision,collision_b);
        throw std::runtime_error("invalid unsampled B accepted");}
    catch(const std::range_error&){}
    try{PreparedRight invalid(collision,{1});
        throw std::runtime_error("invalid B shape accepted");}
    catch(const std::invalid_argument&){}
    try{PreparedRight invalid({513,2,2},Values(4,0));
        throw std::runtime_error("oversize B shape accepted");}
    catch(const std::invalid_argument&){}

    Shape boundary{2,512,9};
    Values max_a(boundary.m*boundary.k,I(1)<<20),
           max_b(boundary.k*boundary.n,I(1)<<20);
    max_b[0]=-(I(1)<<20);
    PreparedRight max_case(boundary,max_b);
    Workspace mw;Stats ms;
    max_case.multiply_into(max_a,mw,ms);
    require(max_case.output(mw)==oracle(boundary,max_a,max_b),
            "signed64 upper bound k512 exact");

    std::cout<<"GMP_cases="<<cases<<" periodic="<<periodic
             <<" legacy="<<legacy<<" periodic_AVX2="<<periodic_simd
             <<" zero="<<zero<<" singleton="<<singleton
             <<" odd_tail=PASS snapshot=PASS hidden_B=PASS"
             <<" invalid=PASS k512=PASS ALL_PARITY_PASS\n";
}
