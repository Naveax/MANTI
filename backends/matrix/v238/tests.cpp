#include "matrix.hpp"
#include "signed_fixture.hpp"
#include <iostream>
#include <random>
#include <tuple>
using namespace manti::matrix238;
static void require(bool v,const char* m){if(!v)throw std::runtime_error(m);}
static auto receipt(const Stats& s){return std::make_tuple(s.route,s.original_a_reads,s.active_b_rows,s.pair_budget_used,s.unique_columns,s.retained_right_payload_bytes,s.workspace_capacity_bytes,s.products,s.isa,s.panel_avx2,s.reused_output,s.exact_panel,s.validation_avx2,s.single_entry);}
static Values exact(Shape s,const Values& a,const Values& b){
    Values out(s.m*s.n,0);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)
        out[i*s.n+j]+=a[i*s.k+k]*b[k*s.n+j];
    return out;
}
int main(){
    std::mt19937_64 rng(236401);
    unsigned cases=0,outputs=0,denials=0,selected=0,forced256=0,forced512=0,forcedvnni=0;
    struct Fixture{Shape s;std::size_t groups,active;};
    for(Fixture f:{Fixture{{128,128,128},1,128},Fixture{{129,128,144},3,64},
        Fixture{{130,128,128},7,64},Fixture{{129,256,160},15,128},
        Fixture{{131,512,128},1,512},Fixture{{128,256,256},16,256}}){
        const auto s=f.s;auto fixture=manti::matrix238fixture::make(s,f.groups,f.active,rng);
        auto b=fixture.b;Values a(s.m*s.k);
        PreparedRight q(s,b);manti::matrix237::PreparedRight old(s,b);auto p=SignedPanel::admit(s,b);
        const bool enabled=available(Isa::avx2);require(bool(p)==enabled,"V238 group admission");
        require(q.engine_index()==(enabled?10:old.engine_index()),"V238 dispatch");
        if(p){require(p->unique_rows()==f.groups&&p->active_rows()==f.active,"V238 exact grouping");require(p->retained_bytes()>=f.active*sizeof(std::int32_t)+(2*f.groups+1)*sizeof(std::uint16_t),"V238 index payload accounting");++selected;}
        Workspace w,u;Stats st,os;
        for(I value:{I(63),I(32767),I(-32768),I(1048576),I(-1048576)}){
            std::fill(a.begin(),a.end(),value);
            for(std::size_t i=0;i<s.m;++i)for(auto pair:fixture.pairs)a[i*s.k+pair.second]=-value;
            const auto expected=exact(s,a,b);
            q.multiply_into(a,w,st);old.multiply_into(a,u,os);
            require(q.output(w)==expected&&old.output(u)==expected,"V238 full matrix parity");++outputs;
            q.multiply_into(a,w,st,false);require(q.output(w)==expected,"V238 scalar");++outputs;
            if(p)for(Isa isa:{Isa::avx2,Isa::avx512bw,Isa::avx512vnni}){
                if(!available(isa))continue;
                auto compact_before=w.compact_a;auto compact_ptr=w.compact_a.data();auto compact_cap=w.compact_a.capacity();
                p->multiply_into(a,w,st,true,isa);
                require(w.compact_a==compact_before&&w.compact_a.data()==compact_ptr&&w.compact_a.capacity()==compact_cap,"V238 fused preparation must not publish compact A");
                const unsigned base=isa==Isa::avx2?91:isa==Isa::avx512bw?92:93;
                require(w.panel_output==expected&&(st.isa==base||st.isa==base+3),"V238 forced ISA and exact digits");
                require(st.original_a_reads==a.size()&&st.active_b_rows==f.active&&st.products==std::uint64_t(s.m)*f.groups*s.n*(st.isa>=94?2:1),"V238 work receipt");
                forced256+=isa==Isa::avx2;forced512+=isa==Isa::avx512bw;forcedvnni+=isa==Isa::avx512vnni;++outputs;
            }
        }
        manti::matrix238fixture::fill_input(s,fixture,a,1048576,1,rng);
        q.multiply_into(a,w,st);require(q.output(w)==Values(s.m*s.n,0),"V238 exact complete cancellation");++outputs;
        auto saved=q.output(w);auto op=q.output(w).data();auto pack=w.packed_a;auto pp=w.packed_a.data();auto pc=w.packed_a.capacity();auto sum=w.compact_a;auto sp=w.compact_a.data();auto sc=w.compact_a.capacity();auto rs=receipt(st);
        for(std::size_t pos:{std::size_t(0),fixture.omitted.empty()?s.k-1:fixture.omitted[0],a.size()-1})
        for(I x:{I(-1048577),I(1048577),std::numeric_limits<I>::min(),std::numeric_limits<I>::max()}){
            auto bad=a;bad[pos]=x;bool denied=false;try{q.multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
            require(denied&&q.output(w)==saved&&q.output(w).data()==op&&w.packed_a==pack&&w.packed_a.data()==pp&&w.packed_a.capacity()==pc&&w.compact_a==sum&&w.compact_a.data()==sp&&w.compact_a.capacity()==sc&&receipt(st)==rs,"V238 invalid A transaction");++denials;
        }
        for(std::size_t pos:{std::size_t(0),s.n+7,b.size()-1}){
            auto bad=b;bad[pos]=std::numeric_limits<I>::max();
            require(!SignedPanel::admit(s,bad),"V238 invalid B admission");
            bool denied=false;try{PreparedRight invalid(s,bad);}catch(const std::range_error&){denied=true;}
            require(denied,"V238 invalid B fallback");++denials;
        }
        const auto expected=exact(s,a,b);std::fill(b.begin(),b.end(),0);require(q.multiply(a,st)==expected,"V238 immutable B");++outputs;++cases;
    }
    Shape s{128,128,128};Values b(s.k*s.n,0),a(s.m*s.k,1);
    for(unsigned mode=0;mode<3;++mode){
        std::fill(b.begin(),b.end(),0);
        if(mode==0)for(std::size_t k=0;k<s.k;++k)b[k*s.n]=I(k)+1;
        if(mode==1)for(std::size_t k=0;k<16;++k)b[k*s.n]=1;
        require(!SignedPanel::admit(s,b),"V238 decline");
        PreparedRight q(s,b);Stats st;require(q.multiply(a,st)==exact(s,a,b),"V238 decline fallback");++outputs;
    }
    // Same-sign duplicates stay on V237's original group engine. If the
    // sampled first column cannot prove a candidate, full checked fallback.
    for(unsigned mode=0;mode<2;++mode){
        auto fixture=manti::matrix238fixture::make(s,3,64,rng);
        if(mode==0)for(auto pair:fixture.pairs)
            std::copy_n(fixture.b.data()+pair.first*s.n,s.n,fixture.b.data()+pair.second*s.n);
        else for(std::size_t k=0;k<s.k;++k)fixture.b[k*s.n]=0;
        require(!SignedPanel::admit(s,fixture.b),"V238 safe gate decline");
        PreparedRight q(s,fixture.b);manti::matrix237::PreparedRight old(s,fixture.b);Stats st;
        require(q.engine_index()==old.engine_index()&&q.multiply(a,st)==exact(s,a,fixture.b),"V238 safe fallback parity");++outputs;
    }
    require(cases==6&&denials==90&&selected==(available(Isa::avx2)?6u:0u),"V238 coverage");
    std::cout<<"V238 signed cases="<<cases<<" selected="<<selected<<" outputs="<<outputs<<" denials="<<denials<<" forced256="<<forced256<<" forced512="<<forced512<<" forcedvnni="<<forcedvnni<<"\n";
}
