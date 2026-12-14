#include "matrix.hpp"
#include <iostream>
#include <random>
#include <tuple>
using namespace manti::matrix239;
static void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
static auto receipt(const Stats& s){return std::make_tuple(s.route,s.original_a_reads,s.active_b_rows,s.pair_budget_used,s.unique_columns,s.retained_right_payload_bytes,s.workspace_capacity_bytes,s.products,s.isa,s.panel_avx2,s.reused_output,s.exact_panel,s.validation_avx2,s.single_entry);}
static Values oracle(Shape s,const Values&a,const Values&b){
    Values o(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)o[i*s.n+j]+=a[i*s.k+k]*b[k*s.n+j];
    return o;
}
int main(){
    std::mt19937_64 rng(239991);
    unsigned cases=0,outputs=0,denials=0,forced512=0,forced256=0,selected=0;
    for(std::size_t m:{8u,11u,19u,24u,31u,32u})for(std::size_t k:{8u,15u,23u,32u})
    for(std::size_t n:{16u,24u,32u})for(unsigned period:{4u,8u})for(bool dense:{false,true}){
        Shape s{m,k,n};Values b(k*n),a(m*k);
        for(std::size_t q=0;q<k;++q)if(dense||q%3){
            for(std::size_t j=0;j<period;++j)b[q*n+j]=I(rng()%2097153)-1048576;
            // Ensure primitive period and nonzero row without depending on RNG.
            b[q*n]=1048576;b[q*n+4%period]=period==8?-1048576:1048576;
            for(std::size_t j=period;j<n;++j)b[q*n+j]=b[q*n+j%period];
        }
        PreparedRight q(s,b);manti::matrix238::PreparedRight old(s,b);
        auto p=TinyPeriodic::admit(s,b);bool avx2=available(Isa::avx2),avx512=available(Isa::avx512bw);
        require(bool(p)==avx2,"admission");require(q.engine_index()==old.engine_index(),"dispatcher parity");
        bool wide=avx512&&period==8&&dense;
        if(p){require(p->wide_layout()==wide,"wide gate");selected+=wide;}
        auto selected_proof=TinyPeriodic::admit(s,b,true);require(bool(selected_proof)==wide,"selective dispatch proof");
        Workspace w,u;Stats st,os;
        for(I mag:{I(1),I(63),I(32768),I(1048576)}){
            for(auto& v:a)v=I(rng()%std::uint64_t(2*mag+1))-mag;
            auto expected=oracle(s,a,b);
            q.multiply_into(a,w,st);old.multiply_into(a,u,os);
            require(q.output(w)==expected&&old.output(u)==expected,"integrated parity");outputs+=2;
            if(wide)require(st.isa==97,"real AVX512 execution");
            q.multiply_into(a,w,st,false);require(q.output(w)==expected,"scalar parity");++outputs;
            if(p){p->multiply_into(a,w,st,true,Isa::avx2);require(w.panel_output==expected,"forced avx2");++forced256;++outputs;}
            if(wide){p->multiply_into(a,w,st,true,Isa::avx512bw);require(w.panel_output==expected&&st.isa==97,"forced AVX512");++forced512;++outputs;}
        }
        auto saved=q.output(w);auto ptr=q.output(w).data();auto cap=q.output(w).capacity();auto rs=receipt(st);
        auto packed=w.packed_a;auto pp=w.packed_a.data();auto pc=w.packed_a.capacity();
        auto compact=w.compact_a;auto cp=w.compact_a.data();auto cc=w.compact_a.capacity();
        for(std::size_t pos:{std::size_t(0),k-1,a.size()-1})for(I x:{I(-1048577),I(1048577),std::numeric_limits<I>::min(),std::numeric_limits<I>::max()}){
            auto bad=a;bad[pos]=x;bool rejected=false;try{q.multiply_into(bad,w,st);}catch(const std::range_error&){rejected=true;}
            require(rejected&&q.output(w)==saved&&q.output(w).data()==ptr&&q.output(w).capacity()==cap&&receipt(st)==rs&&w.packed_a==packed&&w.packed_a.data()==pp&&w.packed_a.capacity()==pc&&w.compact_a==compact&&w.compact_a.data()==cp&&w.compact_a.capacity()==cc,"transactional rejection");++denials;
        }
        bool rejected=false;try{q.multiply_into(w.panel_output,w,st);}catch(const std::invalid_argument&){rejected=true;}
        require(rejected&&q.output(w)==saved&&q.output(w).data()==ptr&&receipt(st)==rs,"alias rejection");++denials;
        auto bad=b;bad.back()=std::numeric_limits<I>::max();rejected=false;try{PreparedRight invalid(s,bad);}catch(const std::range_error&){rejected=true;}
        require(rejected,"invalid B fallback");++denials;
        auto e=oracle(s,a,b);std::fill(b.begin(),b.end(),0);require(q.multiply(a,st)==e,"immutable B");++outputs;++cases;
    }
    require(cases==288&&denials==4032,"domain");
    // A period-8 matrix whose first row happens to repeat period-4
    // must safely decline the optimization and still compute exactly.
    {Shape s{16,16,16};Values b(s.k*s.n),a(s.m*s.k,1048576);
     for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=k==0?I(j%4+1):I(j%8+1);
     require(!TinyPeriodic::admit(s,b,true),"reject-only first-row gate");
     PreparedRight q(s,b);Stats st;require(q.multiply(a,st)==oracle(s,a,b)&&st.isa!=97,"conservative fallback");++outputs;}

    std::cout<<"V239 tiny cases="<<cases<<" selected="<<selected<<" outputs="<<outputs<<" denials="<<denials<<" forced256="<<forced256<<" forced512="<<forced512<<"\n";
}
