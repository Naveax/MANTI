#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <limits>
#include <random>
#include <tuple>
using namespace manti::matrix230;
static void require(bool x,const char* m){if(!x)throw std::runtime_error(m);}
static auto receipt(const Stats& s){return std::make_tuple(s.route,s.original_a_reads,s.active_b_rows,s.pair_budget_used,s.unique_columns,s.retained_right_payload_bytes,s.workspace_capacity_bytes,s.products,s.isa,s.panel_avx2,s.reused_output,s.exact_panel,s.validation_avx2,s.single_entry);}
static Values oracle(Shape s,const Values& a,const Values& b){
    Values out(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t j=0;j<s.n;++j){mpz_class x=0;for(std::size_t k=0;k<s.k;++k)x+=mpz_class(long(a[i*s.k+k]))*mpz_class(long(b[k*s.n+j]));out[i*s.n+j]=std::stoll(x.get_str());}return out;
}
// Admission boundaries and all omitted coordinates are tested independently
// of the pre-existing GMP regression seed.
static void admission_boundaries(){
    const Shape s{64,64,64};
    Values a(s.m*s.k,1);
    unsigned cases=0,denials=0;
    for(std::size_t active:{0u,1u,15u,16u,17u,47u,48u,49u,63u,64u}){
        Values b(s.k*s.n,0);
        for(std::size_t i=0;i<active;++i){b[i*s.n]=127;b[i*s.n+3]=-127;b[i*s.n+7]=I(i%11)+1;}
        auto expected=oracle(s,a,b);PreparedRight q(s,b);
        manti::matrix228::PreparedRight prior(s,b);Workspace w;Stats st;
        const auto panel=PrefixPanel::admit(s,b);
        const bool should=available(Isa::avx2)&&active>=16&&active<=48;
        require(bool(panel)==should,"V230 active boundary");
        if(panel)require(panel->active_rows()==active,"V230 exact active rows");
        require(q.multiply(a,st)==expected&&prior.multiply(a,st)==expected,"V230 boundary GMP parity");
        if(panel){panel->multiply_into(a,w,st);require(w.panel_output==expected,"V230 admitted execution");}
        ++cases;
    }
    for(std::size_t i:{0u,1u,15u,16u,31u,47u,62u,63u}){
        Values b(s.k*s.n,0);
        for(std::size_t k=0;k<16;++k)b[k*s.n]=1;
        b[i*s.n+15]=std::numeric_limits<I>::min();
        require(!PrefixPanel::admit(s,b),"V230 invalid B admission");
        bool denied=false;try{PreparedRight q(s,b);}catch(const std::range_error&){denied=true;}
        require(denied,"V230 fallback must fully validate B");++denials;
    }
    for(std::size_t i:{17u,18u,31u,32u,47u,62u,63u}){
        Values b(s.k*s.n,0);
        for(std::size_t k=0;k<16;++k)b[k*s.n]=1;
        b[i*s.n+31]=1;
        require(!PrefixPanel::admit(s,b),"V230 hole admission");
        PreparedRight q(s,b);Stats st;
        require(q.multiply(a,st)==oracle(s,a,b),"V230 hole GMP fallback");++cases;
    }
    for(Shape bad:{Shape{0,64,64},Shape{64,513,64},Shape{64,64,0},Shape{64,64,63}}){
        bool denied=false;try{PrefixPanel::admit(bad,Values(s.k*s.n));}catch(const std::invalid_argument&){denied=true;}
        require(denied,"V230 bad shape");++denials;
    }
    // A zero or singleton rejection cannot authorize ignoring a distant invalid B.
    for(bool singleton:{false,true}){
        Values b(s.k*s.n,0);if(singleton)b[0]=1;
        b[31*s.n+13]=std::numeric_limits<I>::max();
        require(!PrefixPanel::admit(s,b),"V230 early decline");
        bool denied=false;try{PreparedRight q(s,b);}catch(const std::range_error&){denied=true;}
        require(denied,"V230 early decline still validates suffix");++denials;
    }
    require(cases==17&&denials==14,"V230 new coverage");
    std::cout<<"V230 admission GMP cases="<<cases<<" validation denials="<<denials<<"\n";
}
static void periodic_endpoint_regression(){
    unsigned count=0,denials=0;
    for(Shape s:{Shape{64,64,64},Shape{64,128,64},Shape{65,129,68},Shape{64,128,72}}){
        Values a(s.m*s.k,1);
        for(unsigned mode=0;mode<9;++mode){
            Values b(s.k*s.n,0);
            if(mode==1)b[0]=127;
            if(mode==2)b.back()=-127;
            if(mode>=3){
                const auto limit=mode==3||mode==4?s.k/2:s.k;
                for(std::size_t k=0;k<limit;++k)
                    for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=I(j%4)+1;
                if(mode==4||mode==6)std::fill_n(b.begin(),s.n,I(0));
                if(mode==7)std::fill_n(b.end()-s.n,s.n,I(0));
                if(mode==8)b[s.n+7]=0;
            }
            auto p=manti::matrix230prefix::PrefixPeriodic::admit(s,b);
            auto op=manti::matrix220::PrefixPeriodic::admit(s,b);
            auto n=manti::matrix230narrow::NarrowPeriodic::admit(s,b);
            auto on=manti::matrix224::NarrowPeriodic::admit(s,b);
            require(bool(p)==bool(op)&&bool(n)==bool(on),"V230 endpoint admission parity");
            PreparedRight q(s,b);manti::matrix229::PreparedRight prior(s,b);
            Stats st,old;Workspace w;
            const auto exact=oracle(s,a,b);
            require(q.engine_index()==prior.engine_index(),"V230 dispatch parity");
            require(q.multiply(a,st)==exact&&prior.multiply(a,old)==exact,"V230 exact endpoint GMP");
            q.multiply_into(a,w,st,false);
            require(q.output(w)==exact,"V230 scalar endpoint GMP");
            for(std::size_t pos:{std::size_t(0),s.n+7,b.size()-1}){
                auto bad=b;bad[pos]=std::numeric_limits<I>::max();
                bool denied=false;try{PreparedRight invalid(s,bad);}catch(const std::range_error&){denied=true;}
                require(denied,"V230 rejected candidate validates original B");++denials;
            }
            ++count;
        }
    }
    require(count==36&&denials==108,"V230 endpoint coverage");
    std::cout<<"V230 endpoint GMP cases="<<count<<" validation denials="<<denials<<"\n";
}
int main(){
    admission_boundaries();
    periodic_endpoint_regression();
    unsigned cases=0,previous=0,avx2=0,avx512=0,vnni=0,rejects=0,fallback=0;
    std::mt19937_64 rng(228901);
    for(Shape s:{Shape{64,64,64},Shape{65,129,80},Shape{66,256,64},Shape{64,512,64}})
    for(bool odd:{false,true})for(bool wide:{false,true}){
        auto active=s.k/2+(odd?1:0);
        Values a(s.m*s.k),b(s.k*s.n,0);
        for(auto& x:a)x=wide?((rng()&1)?1048576:-1048576):((rng()&1)?32767:-32768);
        for(std::size_t k=0;k<active;++k){for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=I(rng()%255)-127;b[k*s.n]=127;}
        // Break any periodic equality, regardless of random draws.
        b[4]=0;b[8]=1;
        const auto expected=oracle(s,a,b);
        PreparedRight q(s,b);manti::matrix226::PreparedRight old(s,b);Workspace w,u;Stats st,os;
        for(bool simd:{true,false,true}){q.multiply_into(a,w,st,simd);old.multiply_into(a,u,os,simd);require(q.output(w)==expected&&old.output(u)==expected,"V230 GMP previous parity");++previous;}
        if(available(Isa::avx2)){
            require(q.engine_index()==7&&q.right_payload_bytes()==((active+1)/2)*s.n*4,"V230 prefix payload");
            auto p=PrefixPanel::admit(s,b);require(bool(p)&&p->active_rows()==active,"V230 prefix proof");
            p->multiply_into(a,w,st,true,Isa::avx2);require(w.panel_output==expected&&st.isa==(wide?0u:72u),"V230 forced AVX2");++avx2;
            if(available(Isa::avx512bw)){p->multiply_into(a,w,st,true,Isa::avx512bw);require(w.panel_output==expected&&st.isa==(wide?0u:73u),"V230 forced AVX512");++avx512;}
            if(available(Isa::avx512vnni)){p->multiply_into(a,w,st,true,Isa::avx512vnni);require(w.panel_output==expected&&st.isa==(wide?0u:74u),"V230 forced VNNI");++vnni;}
            p->multiply_into(a,w,st,false);require(w.panel_output==expected&&st.isa==0,"V230 scalar");
            auto saved=w.panel_output;auto ptr=w.panel_output.data();auto rs=receipt(st);
            auto bad=a;bad.back()=std::numeric_limits<I>::min();bool denied=false;
            try{p->multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
            require(denied&&w.panel_output==saved&&w.panel_output.data()==ptr&&receipt(st)==rs,"V230 eliminated A reject");++rejects;
            denied=false;try{p->multiply_into(w.panel_output,w,st);}catch(const std::invalid_argument&){denied=true;}
            require(denied&&w.panel_output==saved&&receipt(st)==rs,"V230 alias reject");++rejects;
            denied=false;try{p->multiply_into(a,w,st,false,Isa::avx2);}catch(const std::invalid_argument&){denied=true;}
            require(denied&&w.panel_output==saved&&receipt(st)==rs,"V230 ISA reject");++rejects;
        }
        auto bad=b;bad.back()=std::numeric_limits<I>::max();bool denied=false;
        try{PreparedRight invalid(s,bad);}catch(const std::range_error&){denied=true;}require(denied,"V230 eliminated B reject");++rejects;
        bad=b;bad.back()=1;PreparedRight nonprefix(s,bad);require(nonprefix.engine_index()!=7&&nonprefix.multiply(a,st)==oracle(s,a,bad),"V230 nonprefix fallback");++fallback;
        bad=b;bad[5]=128;PreparedRight wide_b(s,bad);require(wide_b.engine_index()!=7&&wide_b.multiply(a,st)==oracle(s,a,bad),"V230 wide B fallback");++fallback;
        std::fill(b.begin(),b.end(),0);require(q.multiply(a,st)==expected,"V230 immutable B");++cases;
    }
    require(cases==16&&previous==48&&fallback==32&&avx2==(available(Isa::avx2)?16u:0u)&&avx512==(available(Isa::avx2)&&available(Isa::avx512bw)?16u:0u)&&vnni==(available(Isa::avx2)&&available(Isa::avx512vnni)?16u:0u)&&rejects==(available(Isa::avx2)?64u:16u),"V230 coverage");
    std::cout<<"V230 GMP cases="<<cases<<" previous parity="<<previous<<" forced256="<<avx2<<" forced512="<<avx512<<" forcedvnni="<<vnni<<" rejects="<<rejects<<" fallbacks="<<fallback<<"\n";
}
