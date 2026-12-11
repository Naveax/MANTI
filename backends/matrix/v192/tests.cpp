#include "matrix.hpp"
#include <gmpxx.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti::matrix192;

static void require(bool ok,const char* msg){
    if(!ok)throw std::runtime_error(msg);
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
    std::mt19937_64 rng(192101);
    std::size_t cases=0,reduced=0,cached=0,zero=0,one=0;
    std::size_t valid_reuse=0,zeroed_coords=0,wide=0;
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
        if(profile==5){
            const auto active=std::min(k,std::max(std::size_t(2),k/2));
            for(std::size_t t=active;t<k;++t)
                std::fill_n(b.begin()+t*n,n,0);
        }
        if(profile==6)for(std::size_t t=7;t<k;t+=8)
            std::fill_n(b.begin()+t*n,n,0);
        const auto expected=oracle(s,a,b);
        PreparedRight prepared(s,b);
        Workspace w;
        Stats st,non_simd;
        prepared.multiply_into(a,w,st,true);
        require(prepared.output(w)==expected,"GMP v192 selected route parity");
        require(prepared.multiply(a,non_simd,false)==expected,
                "GMP v192 explicit no-AVX2 parity");
        require(st.input_reads==a.size()&&
                st.sampled_nonzero_rows==prepared.classification().sampled_nonzero_rows&&
                st.sampled_signature_classes==prepared.classification().sampled_signature_classes&&
                st.products<=std::uint64_t(m)*k*n&&
                st.right_payload_bytes==prepared.right_payload_bytes()&&
                st.workspace_capacity_bytes==
                    PreparedRight::workspace_capacity_bytes(w)&&
                st.exact_reduction==
                    (prepared.route()==Route::exact_reduction),
                "V192 metadata, memory and arithmetic accounting");
        if(st.route==Route::exact_reduction)++reduced;else ++cached;
        if(profile==1){
            require(prepared.route()==Route::cached_right&&
                    st.products==0,"zero-B route and product");
            ++zero;
        }
        if(profile==2){
            require(prepared.route()==Route::cached_right&&
                    st.products==m*n,"singleton route and product");
            ++one;
        }
        if(profile==3&&k>=8)
            require(prepared.route()==Route::exact_reduction,
                    "strong zero-support classifier");
        if(profile==4&&k>=8&&n>=33)
            require(prepared.route()==Route::exact_reduction,
                    "full-duplicate B classifier");
        if(profile==5&&k>=8&&n>=8)
            require(prepared.route()==Route::exact_reduction,
                    "joint-zero/duplicate classifier");
        if(profile==6&&k>=8&&k<=17&&n>=8)
            require(prepared.route()==Route::cached_right,
                    "weak structural signal must not overselect");
        if(mag==(I(1)<<20))++wide;

        // New A per reuse, with every coordinate still validated even if
        // its corresponding original B row was eliminated.
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        const auto changed=oracle(s,a,b);
        prepared.multiply_into(a,w,st,true);
        require(prepared.output(w)==changed,"fresh A reuse / snapshot parity");
        ++valid_reuse;++cases;
    }
    require(cases==1536&&zero==192&&one==192&&reduced&&cached&&
            valid_reuse==cases&&wide==512,"coverage counters");

    Shape s{4,17,33};
    Values a(s.m*s.k,3),b(s.k*s.n,7);
    for(std::size_t k=4;k<s.k;++k)
        std::fill_n(b.begin()+k*s.n,s.n,0);
    PreparedRight snapshot(s,b);
    require(snapshot.route()==Route::exact_reduction,"snapshot support");
    const auto expected=oracle(s,a,b);
    b.assign(b.size(),-7);
    Workspace w1,w2;
    Stats st1,st2;
    snapshot.multiply_into(a,w1,st1);
    snapshot.multiply_into(a,w2,st2,false);
    require(snapshot.output(w1)==expected&&snapshot.output(w2)==expected,
            "two independent workspaces / immutable B");

    auto original=PreparedRight::workspace_capacity_bytes(w1);
    require(original>0,"workspace capacity is tracked");
    const auto saved_output=w1.reduction.output;
    const auto saved_compact=w1.reduction.compact;
    const auto saved_cache=w1.cached.output;
    Stats sentinel;sentinel.products=771;sentinel.input_reads=339;
    try{snapshot.multiply_into({1},w1,sentinel);
        throw std::runtime_error("invalid A shape accepted");}
    catch(const std::invalid_argument&){}
    Values invalid=a;
    invalid[s.k-1]=INT64_MIN; // Eliminated B row must not hide bad A.
    try{snapshot.multiply_into(invalid,w1,sentinel);
        throw std::runtime_error("eliminated bad A accepted");}
    catch(const std::range_error&){}
    require(w1.reduction.output==saved_output&&
            w1.reduction.compact==saved_compact&&
            w1.cached.output==saved_cache&&
            sentinel.products==771&&sentinel.input_reads==339,
            "transactional invalid input");
    try{snapshot.multiply_into(w1.reduction.output,w1,sentinel);
        throw std::runtime_error("aliased output accepted");}
    catch(const std::invalid_argument&){}
    try{snapshot.multiply_into(w1.reduction.compact,w1,sentinel);
        throw std::runtime_error("aliased compact accepted");}
    catch(const std::invalid_argument&){}
    require(w1.reduction.output==saved_output&&
            sentinel.products==771,"workspace alias rejected");

    try{PreparedRight bad(s,{1});
        throw std::runtime_error("B shape accepted");}
    catch(const std::invalid_argument&){}
    try{PreparedRight bad(s,Values(s.k*s.n,INT64_MIN));
        throw std::runtime_error("B range accepted");}
    catch(const std::range_error&){}
    try{PreparedRight bad({2,513,2},Values(1026,0));
        throw std::runtime_error("large B dimension accepted");}
    catch(const std::invalid_argument&){}

    // The route classifier can miss nonzero rows and cannot validate every
    // coordinate. Only the selected exact engine is allowed to decide.
    Shape sampled_s{6,16,16};
    Values sampled_b(sampled_s.k*sampled_s.n,0);
    for(std::size_t k=0;k<sampled_s.k;++k)
        sampled_b[k*sampled_s.n+3]=I(k+1);
    Values sampled_a(sampled_s.m*sampled_s.k,7);
    PreparedRight sampled(sampled_s,sampled_b);
    require(sampled.classification().sampled_nonzero_rows==0,
            "sample test must exercise unseen B columns");
    Workspace sw;Stats ss;
    sampled.multiply_into(sampled_a,sw,ss);
    require(sampled.output(sw)==oracle(sampled_s,sampled_a,sampled_b),
            "unsampled B nonzero columns must not be eliminated");
    sampled_b[7]=INT64_MIN; // Not among the four sampled B columns.
    try{PreparedRight invalid_unsampled(sampled_s,sampled_b);
        throw std::runtime_error("invalid unsampled B accepted");}
    catch(const std::range_error&){}

    Shape extreme_s{2,512,8};
    Values extreme_a(extreme_s.m*extreme_s.k,I(1)<<20);
    Values extreme_b(extreme_s.k*extreme_s.n,I(1)<<20);
    extreme_b[0]=-(I(1)<<20);
    const auto extreme_expected=oracle(extreme_s,extreme_a,extreme_b);
    PreparedRight extreme(extreme_s,extreme_b);
    Workspace ew;Stats es;
    extreme.multiply_into(extreme_a,ew,es,true);
    require(extreme.output(ew)==extreme_expected,
            "512-inner signed64 exact boundary");

    std::cout<<"GMP_cases="<<cases<<" selected_reduction="<<reduced
             <<" selected_cached="<<cached<<" all_zero="<<zero
             <<" singleton="<<one<<" changed_A="<<valid_reuse
             <<" wide="<<wide
             <<" snapshot=PASS transaction=PASS boundary=PASS ALL_PARITY_PASS\n";
}
