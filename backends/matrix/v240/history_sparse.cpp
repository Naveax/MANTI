// Independent sparse fixtures, not substituted for historical acceptance routes.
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
template<class E> static void batch(unsigned route,unsigned rep,unsigned calls,Shape s,const Values& b,
    const std::vector<Values>& inputs,const std::vector<Values>& expected,std::size_t active,unsigned pattern){
    Workspace w;Stats st;auto start=Clock::now();E q(s,b);auto prep=Clock::now();
    for(unsigned k=0;k<calls;++k)q.multiply_into(inputs[k],w,st);
    auto end=Clock::now();if(q.output(w)!=expected[calls-1])throw std::runtime_error("V240 sparse batch parity");
    std::cout<<s.n<<','<<active<<','<<pattern<<','<<route<<','<<calls<<','<<rep<<','<<ns(start,end)<<','<<ns(start,prep)<<','<<st.isa<<','<<q.right_payload_bytes()<<','<<st.workspace_capacity_bytes<<'\n';
}
template<class E> static void warm(unsigned route,Shape s,const Values& b,const std::vector<Values>& inputs,const std::vector<Values>& expected,std::size_t active,unsigned pattern){
    E q(s,b);Workspace w;Stats st;q.multiply_into(inputs[0],w,st);
    for(unsigned rep=0;rep<9;++rep){auto begin=Clock::now();q.multiply_into(inputs[rep],w,st);auto end=Clock::now();
        if(q.output(w)!=expected[rep])throw std::runtime_error("V240 sparse warm parity");
        std::cout<<s.n<<','<<active<<','<<pattern<<','<<route<<",0,"<<rep<<','<<ns(begin,end)<<",0,"<<st.isa<<','<<q.right_payload_bytes()<<','<<st.workspace_capacity_bytes<<'\n';
    }
}
int main(){
    std::mt19937_64 rng(235201),order(235202);unsigned verified=0;
    std::cout<<"n,active,pattern,route,calls,rep,ns,prep_ns,isa,bytes_right,bytes_workspace\n";
    for(std::size_t n:{64u,128u,256u})for(unsigned density:{1u,2u,4u})for(unsigned pattern:{0u,1u}){
        Shape s{n,n,n};const std::size_t active=n*density/8+(pattern?1:0);
        if(active>n/2)continue;
        Values b(n*n,0);std::vector<std::size_t> idx;for(std::size_t k=1;k<n;++k)idx.push_back(k);
        if(pattern)std::shuffle(idx.begin(),idx.end(),rng);
        else{idx.clear();for(std::size_t k=1;k<n;k+=2)idx.push_back(k);for(std::size_t k=2;k<n;k+=2)idx.push_back(k);}
        for(std::size_t k=0;k<active;++k)for(std::size_t j=0;j<n;++j)b[idx[k]*n+j]=j==0?127:j==4?-127:I(rng()%255)-127;
        std::vector<Values> inputs(64,Values(n*n)),expected;
        for(auto& a:inputs){for(auto& x:a)x=I(rng()%65536)-32768;expected.push_back(exact(s,a,b));}
        PreparedRight q(s,b);manti::matrix237::PreparedRight newest(s,b);manti::matrix236::PreparedRight prev(s,b);manti::matrix235::PreparedRight old(s,b);manti::matrix238::PreparedRight immediate(s,b);manti::matrix239::PreparedRight last(s,b);Workspace w,z,v,u,t238,t239;Stats st,zs,ps,os,st238,st239;
        if(available(Isa::avx2)&&q.engine_index()!=8)throw std::runtime_error("V240 sparse benchmark route not executed");
        for(unsigned k=0;k<64;++k){q.multiply_into(inputs[k],w,st);newest.multiply_into(inputs[k],z,zs);prev.multiply_into(inputs[k],v,ps);old.multiply_into(inputs[k],u,os);immediate.multiply_into(inputs[k],t238,st238);last.multiply_into(inputs[k],t239,st239);
            if(q.output(w)!=expected[k]||newest.output(z)!=expected[k]||prev.output(v)!=expected[k]||old.output(u)!=expected[k]||immediate.output(t238)!=expected[k]||last.output(t239)!=expected[k])throw std::runtime_error("V240 sparse preflight");
            verified+=6;
        }
        const unsigned start=unsigned(order()%6);
        for(unsigned t=0;t<6;++t)switch((start+t)%6){
        case 0:warm<PreparedRight>(0,s,b,inputs,expected,active,pattern);break;
        case 1:warm<manti::matrix237::PreparedRight>(1,s,b,inputs,expected,active,pattern);break;
        case 2:warm<manti::matrix236::PreparedRight>(2,s,b,inputs,expected,active,pattern);break;
        case 3:warm<manti::matrix235::PreparedRight>(3,s,b,inputs,expected,active,pattern);break;
            case 4:warm<manti::matrix238::PreparedRight>(4,s,b,inputs,expected,active,pattern);break;
            case 5:warm<manti::matrix239::PreparedRight>(5,s,b,inputs,expected,active,pattern);break;
        }
        for(unsigned calls:{1u,4u,16u,64u})for(unsigned rep=0;rep<3;++rep){
            const unsigned start=unsigned(order()%6);
            for(unsigned t=0;t<6;++t)switch((start+t)%6){
            case 0:batch<PreparedRight>(0,rep,calls,s,b,inputs,expected,active,pattern);break;
            case 1:batch<manti::matrix237::PreparedRight>(1,rep,calls,s,b,inputs,expected,active,pattern);break;
            case 2:batch<manti::matrix236::PreparedRight>(2,rep,calls,s,b,inputs,expected,active,pattern);break;
            case 3:batch<manti::matrix235::PreparedRight>(3,rep,calls,s,b,inputs,expected,active,pattern);break;
            case 4:batch<manti::matrix238::PreparedRight>(4,rep,calls,s,b,inputs,expected,active,pattern);break;
            case 5:batch<manti::matrix239::PreparedRight>(5,rep,calls,s,b,inputs,expected,active,pattern);break;
            }
        }
    }
    std::cerr<<"V240_SPARSE_PREFLIGHT verified_calls="<<verified<<"\n";
    std::cout<<"ALL_SPARSE_PARITY_PASS\n";
}
