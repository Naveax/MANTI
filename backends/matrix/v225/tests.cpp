#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <random>
#include <tuple>
#include <limits>
using namespace manti::matrix225;
static void require(bool x,const char* s){if(!x)throw std::runtime_error(s);}
static auto receipt(const Stats& s){
    return std::make_tuple(s.route,s.original_a_reads,s.active_b_rows,s.pair_budget_used,s.unique_columns,
        s.retained_right_payload_bytes,s.workspace_capacity_bytes,s.products,s.isa,
        s.panel_avx2,s.reused_output,s.exact_panel,s.validation_avx2,s.single_entry);
}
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
    std::mt19937_64 rng(225901);
    std::array<std::size_t,6> engines{};
    std::size_t cases=0,comparisons=0,rejects=0,small=0;
    for(Shape s:{Shape{16,16,16},Shape{32,32,32},Shape{63,128,64},Shape{64,63,64},
                 Shape{64,128,63},Shape{64,128,64},Shape{65,129,68}})
    for(unsigned profile=0;profile<8;++profile){
        Values a(s.m*s.k),b(s.k*s.n);
        const I mag=profile==7?1048576:63;
        for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==0)std::fill(b.begin(),b.end(),I(0));
        if(profile==1){std::fill(b.begin(),b.end(),I(0));b.back()=1048576;}
        if(profile>=2&&profile<=5){
            const unsigned period=profile==5?8:4;
            for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j){
                I v=I(j%period+1)*(k%2?-1:1);
                if(profile==2&&k>=s.k/2)v=0;
                if(profile==3)v*=100000;
                b[k*s.n+j]=v;
            }
        }
        const auto expected=oracle(s,a,b);
        PreparedRight p(s,b);manti::matrix224::PreparedRight old(s,b);
        require(p.route()==old.route()&&p.right_payload_bytes()==old.right_payload_bytes(),"V225 admission parity");
        ++engines[p.engine_index()];
        if(s.m<64||s.k<64||s.n<64){const bool tiny=bool(TinyPeriodic::admit(s,b));require(p.engine_index()==(tiny?5u:0u),"V225 direct small/rectangular fallback");++small;}
        if(s.m>=64&&s.k>=128&&s.n>=64&&available(Isa::avx2)){
            const unsigned selected=profile==0||profile==1?4:profile==2?1:profile==3?2:profile==4?3:profile==5&&s.n%8==0?3:0;
            require(p.engine_index()==selected,"V225 admission priority");
        }
        Workspace w,wo;Stats st,so;
        for(bool simd:{true,true,false}){
            p.multiply_into(a,w,st,simd);old.multiply_into(a,wo,so,simd);
            require(p.output(w)==expected&&old.output(wo)==expected&&receipt(st)==receipt(so),"V225 full output and receipt parity");++comparisons;
        }
        const auto saved=p.output(w);const auto* ptr=p.output(w).data();const auto prior=receipt(st);
        auto bad=a;bad.back()=std::numeric_limits<I>::min();bool rejected=false;
        try{p.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
        require(rejected&&p.output(w)==saved&&p.output(w).data()==ptr&&receipt(st)==prior,"V225 invalid A unchanged");++rejects;
        const auto& alias=p.output(w);rejected=false;
        try{p.multiply_into(alias,w,st);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected&&p.output(w)==saved&&p.output(w).data()==ptr&&receipt(st)==prior,"V225 alias unchanged");++rejects;
        bad=b;bad.back()=std::numeric_limits<I>::max();rejected=false;
        try{PreparedRight invalid(s,bad);}catch(const std::range_error&){rejected=true;}
        require(rejected,"V225 invalid B");++rejects;
        std::fill(b.begin(),b.end(),0);require(p.multiply(a,st)==expected&&old.multiply(a,so)==expected&&receipt(st)==receipt(so),"V225 immutable owning parity");++comparisons;
        ++cases;
    }
    require(cases==56&&comparisons==224&&rejects==168&&small==40,"V225 coverage");
    if(available(Isa::avx2))for(auto n:engines)require(n>0,"V225 every engine executed");
    std::cout<<"V225 GMP cases="<<cases<<" receipt_parity="<<comparisons<<" rejects="<<rejects<<" direct_small="<<small<<" engines=";
    for(auto n:engines)std::cout<<n<<",";std::cout<<"\n";
}
