#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti::matrix193;

static void require(bool ok,const char* what){
    if(!ok)throw std::runtime_error(what);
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
    std::mt19937_64 rng(193101);
    std::size_t cases=0,zero=0,singleton=0,cache=0,
                wide=0,odd=0,warm=0,scalar=0;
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
        if(profile==3||profile==7){
            for(std::size_t t=1;t<k;t+=2)
                std::fill_n(b.begin()+t*n,n,0);
        }
        if(profile==4){
            for(std::size_t t=2;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
            if(k>1)b[n]=mag;
        }
        if(profile==5){
            const auto unique=std::min(n,std::size_t(4));
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t t=0;t<k;++t)
                    b[t*n+j]=b[t*n+(j%unique)];
        }
        if(profile==6&&k>1){
            b[0]=-mag;b[n]=mag;
        }
        const auto expected=oracle(s,a,b);
        PreparedRight prepared(s,b);
        Stats owning,without_simd,selected;
        const auto out=prepared.multiply(a,owning,true);
        const auto fallback=prepared.multiply(a,without_simd,false);
        Workspace w;
        prepared.multiply_into(a,w,selected,true);
        require(out==expected&&fallback==expected&&w.output==expected,
                "GMP tiled paired exact parity");
        require(selected.input_reads==a.size()&&
                selected.active_b_rows==prepared.active_b_rows()&&
                selected.retained_right_bytes==prepared.retained_right_bytes()&&
                selected.output_capacity_bytes==
                    w.output.capacity()*sizeof(I)&&
                selected.products<=std::uint64_t(m)*k*n&&
                selected.no_a_heap_packing,
                "V193 counters and no heap-packed A");
        if(prepared.active_b_rows()==0){
            require(selected.all_zero&&selected.products==0,
                    "all-zero B shortcut");
            ++zero;
        }else if(prepared.active_b_rows()==1){
            require(selected.singleton&&selected.products==m*n,
                    "single B row shortcut");
            ++singleton;
        }
        if(prepared.has_paired_cache()&&mag<=32767&&
           manti::matrix172::avx2_available()){
            require(selected.cache_used&&selected.isa>=13&&
                    selected.stack_pair_words<=(4*(k/2)),
                    "cached B paired stack admission");
            ++cache;
        }
        if(mag==(I(1)<<20))++wide;
        if(k%2)++odd;
        if(without_simd.cache_used==false)++scalar;
        prepared.multiply_into(a,w,selected,true);
        require(selected.output_reused&&w.output==expected,
                "warm output reuse");
        ++warm;++cases;
    }
    require(cases==1536&&zero==192&&singleton&&cache&&
            wide==512&&odd==768&&warm==cases&&scalar==cases,
            "coverage counts");

    Shape s{4,9,17};
    Values a(s.m*s.k,3),b(s.k*s.n,2);
    PreparedRight snapshot(s,b);
    const auto expected=oracle(s,a,b);
    b.assign(b.size(),-3);
    Stats st;
    require(snapshot.multiply(a,st)==expected,"immutable B snapshot");

    Workspace w;
    w.output.assign(11,919);
    const auto before_output=w.output;
    Stats sentinel;sentinel.products=117;sentinel.input_reads=349;
    try{snapshot.multiply_into({1},w,sentinel);
        throw std::runtime_error("bad A shape accepted");}
    catch(const std::invalid_argument&){}
    Values bad=a;bad[0]=INT64_MIN;
    try{snapshot.multiply_into(bad,w,sentinel);
        throw std::runtime_error("bad A range accepted");}
    catch(const std::range_error&){}
    require(w.output==before_output&&sentinel.products==117&&
            sentinel.input_reads==349,"invalid input transactional");
    try{snapshot.multiply_into(w.output,w,sentinel);
        throw std::runtime_error("aliased output accepted");}
    catch(const std::invalid_argument&){}
    require(w.output==before_output&&sentinel.products==117,
            "aliased input transactional");
    try{PreparedRight invalid(s,{1});
        throw std::runtime_error("bad B shape accepted");}
    catch(const std::invalid_argument&){}
    try{PreparedRight invalid(s,Values(s.k*s.n,INT64_MIN));
        throw std::runtime_error("bad B range accepted");}
    catch(const std::range_error&){}
    try{PreparedRight invalid({2,513,2},Values(1026,0));
        throw std::runtime_error("large dimensions accepted");}
    catch(const std::invalid_argument&){}

    Shape boundary{2,512,9};
    Values large_a(boundary.m*boundary.k,I(1)<<20);
    Values large_b(boundary.k*boundary.n,I(1)<<20);
    large_b[0]=-(I(1)<<20);
    PreparedRight p(boundary,large_b);
    Workspace work;Stats info;
    p.multiply_into(large_a,work,info,true);
    require(work.output==oracle(boundary,large_a,large_b)&&
            !info.cache_used,"signed64 boundary fallback");

    // Exercise the AVX2 signed32 chunk budget, not just small magnitudes.
    Shape chunk{32,511,129};
    Values x(chunk.m*chunk.k,32767),y(chunk.k*chunk.n,32767);
    PreparedRight chunked(chunk,y);
    Workspace out;Stats st2;
    chunked.multiply_into(x,out,st2,true);
    require(out.output==oracle(chunk,x,y),"chunked signed64 AVX2");
    if(manti::matrix172::avx2_available())
        require(st2.cache_used&&st2.stack_pair_words>0&&
                st2.output_capacity_bytes>=out.output.size()*sizeof(I),
                "chunked AVX2 and output capacity");
    std::cout<<"GMP_cases="<<cases<<" zero="<<zero
             <<" singleton="<<singleton<<" cached="<<cache
             <<" wide="<<wide<<" odd="<<odd<<" warm_reused="<<warm
             <<" no_simd="<<scalar
             <<" snapshot=PASS invalid=PASS chunk=PASS boundary=PASS ALL_PARITY_PASS\n";
}
