#include "matrix.hpp"
#include <gmpxx.h>
#include <iostream>
#include <limits>
#include <random>
#include <tuple>
using namespace manti::matrix233;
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
        require(bool(panel)==should,"V233 active boundary");
        if(panel)require(panel->active_rows()==active,"V233 exact active rows");
        require(q.multiply(a,st)==expected&&prior.multiply(a,st)==expected,"V233 boundary GMP parity");
        if(panel){panel->multiply_into(a,w,st);require(w.panel_output==expected,"V233 admitted execution");}
        ++cases;
    }
    for(std::size_t i:{0u,1u,15u,16u,31u,47u,62u,63u}){
        Values b(s.k*s.n,0);
        for(std::size_t k=0;k<16;++k)b[k*s.n]=1;
        b[i*s.n+15]=std::numeric_limits<I>::min();
        require(!PrefixPanel::admit(s,b),"V233 invalid B admission");
        bool denied=false;try{PreparedRight q(s,b);}catch(const std::range_error&){denied=true;}
        require(denied,"V233 fallback must fully validate B");++denials;
    }
    for(std::size_t i:{17u,18u,31u,32u,47u,62u,63u}){
        Values b(s.k*s.n,0);
        for(std::size_t k=0;k<16;++k)b[k*s.n]=1;
        b[i*s.n+31]=1;
        require(!PrefixPanel::admit(s,b),"V233 hole admission");
        PreparedRight q(s,b);Stats st;
        require(q.multiply(a,st)==oracle(s,a,b),"V233 hole GMP fallback");++cases;
    }
    for(Shape bad:{Shape{0,64,64},Shape{64,513,64},Shape{64,64,0},Shape{64,64,63}}){
        bool denied=false;try{PrefixPanel::admit(bad,Values(s.k*s.n));}catch(const std::invalid_argument&){denied=true;}
        require(denied,"V233 bad shape");++denials;
    }
    // A zero or singleton rejection cannot authorize ignoring a distant invalid B.
    for(bool singleton:{false,true}){
        Values b(s.k*s.n,0);if(singleton)b[0]=1;
        b[31*s.n+13]=std::numeric_limits<I>::max();
        require(!PrefixPanel::admit(s,b),"V233 early decline");
        bool denied=false;try{PreparedRight q(s,b);}catch(const std::range_error&){denied=true;}
        require(denied,"V233 early decline still validates suffix");++denials;
    }
    require(cases==17&&denials==14,"V233 new coverage");
    std::cout<<"V233 admission GMP cases="<<cases<<" validation denials="<<denials<<"\n";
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
            require(bool(p)==bool(op)&&bool(n)==bool(on),"V233 endpoint admission parity");
            PreparedRight q(s,b);manti::matrix229::PreparedRight prior(s,b);
            Stats st,old;Workspace w;
            const auto exact=oracle(s,a,b);
            require(q.engine_index()==prior.engine_index(),"V233 dispatch parity");
            require(q.multiply(a,st)==exact&&prior.multiply(a,old)==exact,"V233 exact endpoint GMP");
            q.multiply_into(a,w,st,false);
            require(q.output(w)==exact,"V233 scalar endpoint GMP");
            for(std::size_t pos:{std::size_t(0),s.n+7,b.size()-1}){
                auto bad=b;bad[pos]=std::numeric_limits<I>::max();
                bool denied=false;try{PreparedRight invalid(s,bad);}catch(const std::range_error&){denied=true;}
                require(denied,"V233 rejected candidate validates original B");++denials;
            }
            ++count;
        }
    }
    require(count==36&&denials==108,"V233 endpoint coverage");
    std::cout<<"V233 endpoint GMP cases="<<count<<" validation denials="<<denials<<"\n";
}
static void flat_scan_regression(){
    unsigned cases=0,accepted=0,denials=0,outputs=0,isa2=0,isa512=0;
    for(Shape s:{Shape{64,64,64},Shape{65,65,67},Shape{64,128,128},Shape{64,255,257},Shape{64,256,256},Shape{64,257,256},Shape{64,512,512}}){
        Values a(s.m*s.k,0);for(std::size_t i=0;i<a.size();++i)a[i]=I(i%2097153)-1048576;
        Values b(s.k*s.n,0);
        const std::size_t total=b.size();
        const std::size_t positions[]={0,1,31,32,63,64,95,96,total/2,total-1};
        for(unsigned mode=0;mode<5;++mode)for(std::size_t pos:positions){
            std::fill(b.begin(),b.end(),I(0));
            if(mode==1)b[pos]=-1048576;
            if(mode==2){b[pos]=1048576;b[(pos+1)%total]=1;}
            if(mode==3)b[pos]=std::numeric_limits<I>::max();
            if(mode==4){b[pos]=1;b[(pos+1)%total]=std::numeric_limits<I>::min();}
            for(bool simd:{false,true})for(bool wide:{false,true}){
                bool old_error=false,new_error=false;
                std::optional<manti::matrix230::FlatEntry> old;
                std::optional<FlatEntry> q;
                try{old=manti::matrix230::FlatEntry::admit(s,b,simd);}catch(const std::range_error&){old_error=true;}
                try{q=FlatEntry::admit(s,b,simd,wide);}catch(const std::range_error&){new_error=true;}
                require(old_error==new_error&&bool(old)==bool(q),"V233 exact scan admission");
                ++cases;
                if(new_error){++denials;continue;}
                if(!q)continue;
                ++accepted;
                require(q->route()==old->route()&&q->retained_bytes()==old->retained_bytes(),"V233 flat payload");
                const bool avx2=simd&&available(Isa::avx2);
                const unsigned expected=!avx2?0u:(total>=4096&&total<=65536)?(wide&&available(Isa::avx512bw)?3u:2u):1u;
                require(q->scan_path()==expected,"V233 actual scan path");
                isa2+=expected==2;isa512+=expected==3;
                // Exact direct zero/singleton oracle independent of admission.
                Values expected_out(s.m*s.n,0);
                if(mode==1)for(std::size_t i=0;i<s.m;++i)expected_out[i*s.n+pos%s.n]=a[i*s.k+pos/s.n]*b[pos];
                Workspace w,u;Stats st,os;
                for(bool exec_simd:{false,true}){
                    q->multiply_into(a,w,st,exec_simd);old->multiply_into(a,u,os,exec_simd);
                    require(w.panel_output==expected_out&&u.panel_output==expected_out&&receipt(st)==receipt(os),"V233 output and receipt");
                    ++outputs;
                }
                auto saved=w.panel_output;auto ptr=w.panel_output.data();auto rs=receipt(st);
                auto bad=a;bad.back()=std::numeric_limits<I>::min();
                bool denied=false;try{q->multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
                require(denied&&w.panel_output==saved&&w.panel_output.data()==ptr&&receipt(st)==rs,"V233 invalid A transactional");
            }
        }
    }
    require(cases==1400&&accepted==560&&outputs==1120,"V233 scan coverage");
    std::cout<<"V233 flat scan decisions="<<cases<<" accepted="<<accepted<<" output parity="<<outputs<<" range denials="<<denials<<" avx2tail="<<isa2<<" avx512tail="<<isa512<<"\n";
}
static void dual_prefix_regression(){
    unsigned cases=0,executions=0,dual=0,denials=0;
    struct Fixture{Shape s;std::size_t active;};
    for(Fixture f:{Fixture{{255,256,256},127},Fixture{{256,256,240},127},Fixture{{256,256,256},94},Fixture{{256,256,256},95},Fixture{{257,256,256},97},Fixture{{259,512,256},383}}){
        const Shape s=f.s;const auto active=f.active;
        Values b(s.k*s.n,0),a(s.m*s.k);
        for(std::size_t k=0;k<active;++k)for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=(j==0?-127:j==4?126:I((k*31+j*7)%255)-127);
        for(unsigned mode=0;mode<3;++mode){
            for(std::size_t i=0;i<a.size();++i)a[i]=mode==0?-32768:mode==1?32767:(i%2?1048576:-1048576);
            Values exact(s.m*s.n,0);
            for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<active;++k)for(std::size_t j=0;j<s.n;++j)exact[i*s.n+j]+=a[i*s.k+k]*b[k*s.n+j];
            PreparedRight q(s,b);manti::matrix231::PreparedRight prior(s,b);Workspace w,u;Stats st,os;
            require(q.engine_index()==prior.engine_index(),"V233 prior dispatch parity");
            q.multiply_into(a,w,st);prior.multiply_into(a,u,os);
            require(q.output(w)==exact&&prior.output(u)==exact,"V233 full matrix exact");
            ++cases;++executions;
            if(available(Isa::avx2)){
                auto p=PrefixPanel::admit(s,b);require(bool(p),"V233 direct prefix admission");
                const bool eligible=s.m>=256&&s.n>=256&&(active+1)/2>=48;
                require(p->dual_eligible()==eligible,"V233 shape threshold");
                for(Isa isa:{Isa::avx2,Isa::avx512bw,Isa::avx512vnni}){
                    if(!available(isa))continue;
                    p->multiply_into(a,w,st,true,isa);
                    const unsigned expected=mode==2?0:isa==Isa::avx2?72:isa==Isa::avx512bw?73:eligible?75:74;
                    require(w.panel_output==exact&&st.isa==expected,"V233 forced tile and exact output");
                    dual+=expected==75;++executions;
                }
                auto saved=w.panel_output;auto ptr=w.panel_output.data();auto before=receipt(st);
                auto bad=a;bad.back()=std::numeric_limits<I>::min();
                bool denied=false;try{p->multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
                require(denied&&w.panel_output==saved&&w.panel_output.data()==ptr&&receipt(st)==before,"V233 invalid A transactional");
                ++denials;
            }
        }
    }
    require(cases==18&&dual==(available(Isa::avx2)&&available(Isa::avx512vnni)?6u:0u),"V233 dual coverage");
    std::cout<<"V233 dual prefix cases="<<cases<<" executions="<<executions<<" dual="<<dual<<" invalid A="<<denials<<"\n";
}
static void row_pack_regression(){
    unsigned cases=0,packed=0,outputs=0,denials=0;
    if(!available(Isa::avx2)){
        std::cout<<"V233 row pack cases=0 packed=0 outputs=0 denials=0 unsupported=1\n";return;
    }
    struct Fixture{Shape s;std::size_t active;};
    for(Fixture f:{Fixture{{64,128,64},64},Fixture{{64,128,112},64},
        Fixture{{64,128,128},63},Fixture{{64,128,128},64},Fixture{{65,128,128},65},
        Fixture{{65,128,144},65},Fixture{{65,128,192},65},Fixture{{97,192,192},97},
        Fixture{{127,256,256},127},Fixture{{129,256,256},129},Fixture{{129,256,272},129},
        Fixture{{255,512,512},255},Fixture{{383,512,256},383}}){
        const Shape s=f.s;const auto active=f.active;
        Values b(s.k*s.n,0);
        for(std::size_t k=0;k<active;++k)for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=j==0?-127:j==4?127:I((k*31+j*7)%255)-127;
        const auto saved_b=b;
        auto q=PrefixPanel::admit(s,b);auto prior=manti::matrix232::PrefixPanel::admit(s,b);
        require(bool(q)&&bool(prior),"V233 direct packing admission");
        const bool eligible=s.n>=128&&s.n<=256&&s.n%64==0&&active>=64;
        require(q->row_packed()==eligible&&q->retained_bytes()==prior->retained_bytes()&&q->active_rows()==active,"V233 pack path and payload");
        packed+=q->row_packed();++cases;
        // B is immutable: invalidate the original input buffer after admission.
        std::fill(b.begin(),b.end(),I(0));
        Workspace w,u;Stats st,os;
        for(I scale:{I(1),I(-32768)}){
            Values a(s.m*s.k,0),expected(s.m*s.n,0);
            for(std::size_t i=0;i<s.m;++i){
                // m >= active, so every retained B row is observed exactly.
                const std::size_t k=i%active;
                a[i*s.k+k]=scale;
                for(std::size_t j=0;j<s.n;++j)expected[i*s.n+j]=scale*saved_b[k*s.n+j];
            }
            for(bool simd:{true,false}){
                q->multiply_into(a,w,st,simd);prior->multiply_into(a,u,os,simd);
                require(w.panel_output==expected&&u.panel_output==expected&&receipt(st)==receipt(os),"V233 complete basis output and receipt");
                ++outputs;
            }
            auto saved=w.panel_output;auto ptr=w.panel_output.data();auto before=receipt(st);
            a.back()=std::numeric_limits<I>::max();
            bool denied=false;try{q->multiply_into(a,w,st);}catch(const std::range_error&){denied=true;}
            require(denied&&w.panel_output==saved&&w.panel_output.data()==ptr&&receipt(st)==before,"V233 invalid A transactional");
            ++denials;
        }
        for(std::size_t pos:{std::size_t(0),saved_b.size()-1}){
            auto bad=saved_b;bad[pos]=std::numeric_limits<I>::min();
            require(!PrefixPanel::admit(s,bad),"V233 invalid B cannot pack");
            bool denied=false;try{PreparedRight invalid(s,bad);}catch(const std::range_error&){denied=true;}
            require(denied,"V233 invalid B fallback");++denials;
        }
    }
    require(cases==13&&packed==7&&outputs==52&&denials==52,"V233 packing coverage");
    std::cout<<"V233 row pack cases="<<cases<<" packed="<<packed<<" outputs="<<outputs<<" denials="<<denials<<" unsupported=0\n";
}
int main(){
    row_pack_regression();
    dual_prefix_regression();
    flat_scan_regression();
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
        for(bool simd:{true,false,true}){q.multiply_into(a,w,st,simd);old.multiply_into(a,u,os,simd);require(q.output(w)==expected&&old.output(u)==expected,"V233 GMP previous parity");++previous;}
        if(available(Isa::avx2)){
            require(q.engine_index()==7&&q.right_payload_bytes()==((active+1)/2)*s.n*4,"V233 prefix payload");
            auto p=PrefixPanel::admit(s,b);require(bool(p)&&p->active_rows()==active,"V233 prefix proof");
            p->multiply_into(a,w,st,true,Isa::avx2);require(w.panel_output==expected&&st.isa==(wide?0u:72u),"V233 forced AVX2");++avx2;
            if(available(Isa::avx512bw)){p->multiply_into(a,w,st,true,Isa::avx512bw);require(w.panel_output==expected&&st.isa==(wide?0u:73u),"V233 forced AVX512");++avx512;}
            if(available(Isa::avx512vnni)){p->multiply_into(a,w,st,true,Isa::avx512vnni);require(w.panel_output==expected&&st.isa==(wide?0u:74u),"V233 forced VNNI");++vnni;}
            p->multiply_into(a,w,st,false);require(w.panel_output==expected&&st.isa==0,"V233 scalar");
            auto saved=w.panel_output;auto ptr=w.panel_output.data();auto rs=receipt(st);
            auto bad=a;bad.back()=std::numeric_limits<I>::min();bool denied=false;
            try{p->multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
            require(denied&&w.panel_output==saved&&w.panel_output.data()==ptr&&receipt(st)==rs,"V233 eliminated A reject");++rejects;
            denied=false;try{p->multiply_into(w.panel_output,w,st);}catch(const std::invalid_argument&){denied=true;}
            require(denied&&w.panel_output==saved&&receipt(st)==rs,"V233 alias reject");++rejects;
            denied=false;try{p->multiply_into(a,w,st,false,Isa::avx2);}catch(const std::invalid_argument&){denied=true;}
            require(denied&&w.panel_output==saved&&receipt(st)==rs,"V233 ISA reject");++rejects;
        }
        auto bad=b;bad.back()=std::numeric_limits<I>::max();bool denied=false;
        try{PreparedRight invalid(s,bad);}catch(const std::range_error&){denied=true;}require(denied,"V233 eliminated B reject");++rejects;
        bad=b;bad.back()=1;PreparedRight nonprefix(s,bad);require(nonprefix.engine_index()!=7&&nonprefix.multiply(a,st)==oracle(s,a,bad),"V233 nonprefix fallback");++fallback;
        bad=b;bad[5]=128;PreparedRight wide_b(s,bad);require(wide_b.engine_index()!=7&&wide_b.multiply(a,st)==oracle(s,a,bad),"V233 wide B fallback");++fallback;
        std::fill(b.begin(),b.end(),0);require(q.multiply(a,st)==expected,"V233 immutable B");++cases;
    }
    require(cases==16&&previous==48&&fallback==32&&avx2==(available(Isa::avx2)?16u:0u)&&avx512==(available(Isa::avx2)&&available(Isa::avx512bw)?16u:0u)&&vnni==(available(Isa::avx2)&&available(Isa::avx512vnni)?16u:0u)&&rejects==(available(Isa::avx2)?64u:16u),"V233 coverage");
    std::cout<<"V233 GMP cases="<<cases<<" previous parity="<<previous<<" forced256="<<avx2<<" forced512="<<avx512<<" forcedvnni="<<vnni<<" rejects="<<rejects<<" fallbacks="<<fallback<<"\n";
}
