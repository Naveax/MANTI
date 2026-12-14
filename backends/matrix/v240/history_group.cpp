// Separate held-out exact grouping fixtures. No replacement of historical rows.
#include "full_matrix.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace manti::matrix240full;
using Clock=std::chrono::steady_clock;
static long long ns(Clock::time_point a,Clock::time_point b){return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();}
static Values exact(Shape s,const Values& a,const Values& b){
    Values out(s.m*s.n,0);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k)
        for(std::size_t j=0;j<s.n;++j)out[i*s.n+j]+=a[i*s.k+k]*b[k*s.n+j];
    return out;
}
template<class E> static void run(unsigned route,unsigned rep,unsigned calls,Shape s,const Values& b,
    const std::vector<Values>& inputs,const std::vector<Values>& expected,std::size_t groups,unsigned pattern,I mag){
    Workspace w;Stats st;auto start=Clock::now();E q(s,b);auto prep=Clock::now();
    if(calls==0){q.multiply_into(inputs[0],w,st);start=Clock::now();prep=start;q.multiply_into(inputs[rep],w,st);}
    else for(unsigned k=0;k<calls;++k)q.multiply_into(inputs[k],w,st);
    auto end=Clock::now();
    if(q.output(w)!=expected[calls?calls-1:rep])throw std::runtime_error("V240 group measured parity");
    std::cout<<s.n<<','<<groups<<','<<pattern<<','<<mag<<','<<route<<','<<calls<<','<<rep<<','<<ns(start,end)<<','<<ns(start,prep)<<','<<st.isa<<','<<q.right_payload_bytes()<<','<<st.workspace_capacity_bytes<<'\n';
}
int main(){
    std::mt19937_64 rng(236501),order(236502);unsigned verified=0;
    std::cout<<"n,groups,pattern,mag,route,calls,rep,ns,prep_ns,isa,bytes_right,bytes_workspace\n";
    for(std::size_t n:{128u,256u})for(std::size_t groups:{3u,7u})for(unsigned pattern:{0u,1u})for(I mag:{I(63),I(32767),I(1048576)}){
        Shape s{n,n,n};const auto active=pattern?n/2:n;
        Values b(n*n,0),unique(groups*n);
        for(std::size_t g=0;g<groups;++g){for(std::size_t j=0;j<n;++j)unique[g*n+j]=I(rng()%255)-127;unique[g*n]=I(g)+1;unique[g*n+4]=-127;unique[g*n+8]=127;}
        std::vector<std::size_t> idx;for(std::size_t k=pattern?1:0;k<n;++k)idx.push_back(k);
        std::shuffle(idx.begin(),idx.end(),rng);
        for(std::size_t k=0;k<active;++k)std::copy_n(unique.data()+(k%groups)*n,n,b.data()+idx[k]*n);
        std::vector<Values> inputs(64,Values(n*n)),expected;
        for(auto& a:inputs){for(auto& x:a)x=I(rng()%(2*mag+1))-mag;expected.push_back(exact(s,a,b));}
        PreparedRight q(s,b);manti::matrix237::PreparedRight newest(s,b);manti::matrix236::PreparedRight prev(s,b);manti::matrix235::PreparedRight old(s,b);manti::matrix238::PreparedRight immediate(s,b);manti::matrix239::PreparedRight last(s,b);Workspace w,z,v,u,t238,t239;Stats st,zs,ps,os,st238,st239;
        if(available(Isa::avx2)&&q.engine_index()!=9)throw std::runtime_error("V240 group route not selected");
        for(unsigned k=0;k<64;++k){q.multiply_into(inputs[k],w,st);newest.multiply_into(inputs[k],z,zs);prev.multiply_into(inputs[k],v,ps);old.multiply_into(inputs[k],u,os);immediate.multiply_into(inputs[k],t238,st238);last.multiply_into(inputs[k],t239,st239);
            if(q.output(w)!=expected[k]||newest.output(z)!=expected[k]||prev.output(v)!=expected[k]||old.output(u)!=expected[k]||immediate.output(t238)!=expected[k]||last.output(t239)!=expected[k])throw std::runtime_error("V240 group preflight");
            verified+=6;
        }
        for(unsigned calls:{0u,1u,4u,16u,64u})for(unsigned rep=0;rep<(calls?3u:9u);++rep){
            const unsigned start=unsigned(order()%6);
            for(unsigned t=0;t<6;++t)switch((start+t)%6){
            case 0:run<PreparedRight>(0,rep,calls,s,b,inputs,expected,groups,pattern,mag);break;
            case 1:run<manti::matrix237::PreparedRight>(1,rep,calls,s,b,inputs,expected,groups,pattern,mag);break;
            case 2:run<manti::matrix236::PreparedRight>(2,rep,calls,s,b,inputs,expected,groups,pattern,mag);break;
            case 3:run<manti::matrix235::PreparedRight>(3,rep,calls,s,b,inputs,expected,groups,pattern,mag);break;
            case 4:run<manti::matrix238::PreparedRight>(4,rep,calls,s,b,inputs,expected,groups,pattern,mag);break;
            case 5:run<manti::matrix239::PreparedRight>(5,rep,calls,s,b,inputs,expected,groups,pattern,mag);break;
            }
        }
    }
    std::cerr<<"V240_GROUP_PREFLIGHT verified_calls="<<verified<<"\n";
    std::cout<<"ALL_GROUP_PARITY_PASS\n";
}
