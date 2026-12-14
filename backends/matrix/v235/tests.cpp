#include "matrix.hpp"
#include <iostream>
#include <random>
#include <tuple>
using namespace manti::matrix235;
static void require(bool v,const char* m){if(!v)throw std::runtime_error(m);}
static auto receipt(const Stats& s){return std::make_tuple(s.route,s.original_a_reads,s.active_b_rows,s.pair_budget_used,s.unique_columns,s.retained_right_payload_bytes,s.workspace_capacity_bytes,s.products,s.isa,s.panel_avx2,s.reused_output,s.exact_panel,s.validation_avx2,s.single_entry);}
static Values exact(Shape s,const Values& a,const Values& b){
    Values out(s.m*s.n,0);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)
        out[i*s.n+j]+=a[i*s.k+k]*b[k*s.n+j];
    return out;
}
int main(){
    std::mt19937_64 rng(235101);
    unsigned cases=0,outputs=0,denials=0,dispatch=0,forced256=0,forced512=0,forcedvnni=0;
    struct Fixture{Shape s;std::size_t active;};
    for(Fixture f:{Fixture{{64,64,64},8},Fixture{{65,64,80},9},Fixture{{127,128,128},31},
        Fixture{{128,128,128},64},Fixture{{129,255,192},127},Fixture{{256,256,256},32},
        Fixture{{257,256,256},127},Fixture{{65,512,64},256}}){
        const auto s=f.s;Values b(s.k*s.n,0),a(s.m*s.k);
        std::vector<std::size_t> idx;for(std::size_t k=1;k<s.k;++k)idx.push_back(k);
        std::shuffle(idx.begin(),idx.end(),rng);
        idx.resize(f.active);
        for(auto k:idx)for(std::size_t j=0;j<s.n;++j)b[k*s.n+j]=j==0?-127:j==4?127:I(rng()%255)-127;
        for(auto& x:a)x=I(rng()%65536)-32768;
        const auto expected=exact(s,a,b);
        PreparedRight q(s,b);manti::matrix234::PreparedRight old(s,b);
        Workspace w,u;Stats st,os;
        const bool enabled=available(Isa::avx2);
        require(q.engine_index()==(enabled?8:old.engine_index()),"V235 sparse dispatch");
        auto sparse=SparsePanel::admit(s,b);require(bool(sparse)==enabled,"V235 direct admission");
        if(enabled){require(sparse->active_rows()==f.active,"V235 active rows");++dispatch;}
        for(bool simd:{true,false,true}){
            q.multiply_into(a,w,st,simd);old.multiply_into(a,u,os,simd);
            require(q.output(w)==expected&&old.output(u)==expected,"V235 full output");
            if(enabled)require(st.original_a_reads==a.size()&&st.active_b_rows==f.active&&st.products==std::uint64_t(s.m)*f.active*s.n,"V235 exact work receipt");
            ++outputs;
        }
        if(enabled)for(Isa isa:{Isa::avx2,Isa::avx512bw,Isa::avx512vnni}){
            if(!available(isa))continue;
            sparse->multiply_into(a,w,st,true,isa);
            require(w.panel_output==expected&&st.isa==(isa==Isa::avx2?76u:isa==Isa::avx512bw?77u:78u),"V235 forced sparse ISA");
            forced256+=isa==Isa::avx2;forced512+=isa==Isa::avx512bw;forcedvnni+=isa==Isa::avx512vnni;++outputs;
        }
        // Wide valid value in an eliminated row and in an active row.
        auto wide=a;wide[0]=1048576;wide[idx[0]]=-1048576;
        q.multiply_into(wide,w,st);require(q.output(w)==exact(s,wide,b),"V235 wide exact");++outputs;
        auto saved=q.output(w);auto op=q.output(w).data();auto pack=w.packed_a;auto pp=w.packed_a.data();auto pc=w.packed_a.capacity();auto rs=receipt(st);
        for(std::size_t pos:{std::size_t(0),idx[0],a.size()-1})
        for(I x:{I(-1048577),I(1048577),std::numeric_limits<I>::min(),std::numeric_limits<I>::max()}){
            auto bad=a;bad[pos]=x;bool denied=false;
            try{q.multiply_into(bad,w,st);}catch(const std::range_error&){denied=true;}
            require(denied&&q.output(w)==saved&&q.output(w).data()==op&&w.packed_a==pack&&w.packed_a.data()==pp&&w.packed_a.capacity()==pc&&receipt(st)==rs,"V235 invalid A transaction");++denials;
        }
        for(std::size_t pos:{std::size_t(0),idx[0]*s.n,b.size()-1}){
            auto bad=b;bad[pos]=std::numeric_limits<I>::max();
            require(!SparsePanel::admit(s,bad),"V235 invalid B admission");
            bool denied=false;try{PreparedRight invalid(s,bad);}catch(const std::range_error&){denied=true;}
            require(denied,"V235 invalid B fallback");++denials;
        }
        // Prepared B owns its data independently.
        std::fill(b.begin(),b.end(),0);require(q.multiply(a,st)==expected,"V235 immutable B");++outputs;++cases;
    }
    // Rejection boundaries: dense, exact prefix, all-zero, singleton, and
    // sparse row set with no sampled zero (safe decline, full fallback).
    Shape s{64,64,64};Values b(s.k*s.n,0),a(s.m*s.k,1);
    for(unsigned mode=0;mode<5;++mode){
        std::fill(b.begin(),b.end(),0);
        if(mode==0)std::fill(b.begin(),b.end(),1);
        if(mode==1)for(std::size_t k=0;k<32;++k)b[k*s.n]=1;
        if(mode==3)b[17]=1;
        if(mode==4)for(std::size_t k:{0u,1u,2u,3u,4u,16u,32u,48u,63u})b[k*s.n]=1;
        require(!SparsePanel::admit(s,b),"V235 safe decline");
        PreparedRight q(s,b);Stats st;require(q.multiply(a,st)==exact(s,a,b),"V235 decline fallback");
        ++outputs;
    }
    require(cases==8&&denials==120&&dispatch==(available(Isa::avx2)?8u:0u),"V235 coverage");
    std::cout<<"V235 sparse cases="<<cases<<" dispatch="<<dispatch<<" outputs="<<outputs<<" denials="<<denials<<" forced256="<<forced256<<" forced512="<<forced512<<" forcedvnni="<<forcedvnni<<"\n";
}
