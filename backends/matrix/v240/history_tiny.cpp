// Held-out rectangular and sparse/dense tiny profiles. Full same-run V238
// control; every distinct input checked outside timing; real batch preparation.
#include "full_matrix.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <array>
using namespace manti::matrix240full;
using Clock=std::chrono::steady_clock;
static constexpr Shape shapes[]={{8,9,16},{9,12,24},{12,16,16},{15,17,32},{16,24,24},{17,8,16},{19,31,24},{23,15,32},{24,24,24},{29,32,16},{31,23,32},{32,32,32}};
static long long ns(Clock::time_point a,Clock::time_point b){return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();}
static Values exact(Shape s,const Values&a,const Values&b){
    Values o(s.m*s.n);
    for(std::size_t i=0;i<s.m;++i)for(std::size_t k=0;k<s.k;++k)for(std::size_t j=0;j<s.n;++j)o[i*s.n+j]+=a[i*s.k+k]*b[k*s.n+j];
    return o;
}
static void require(bool b){if(!b)throw std::runtime_error("V240 tiny measured parity or receipt");}
struct Meta {unsigned fixture,period,dense;I mag;};
static void emit(Meta f,unsigned route,unsigned calls,unsigned rep,long long time,long long prep,unsigned isa,std::size_t right,std::size_t work,const Values& o){
    require(time>0&&prep>=0&&prep<=time);
    std::cout<<f.fixture<<','<<f.period<<','<<f.dense<<','<<f.mag<<','<<route<<','<<calls<<','<<rep<<','<<time<<','<<prep<<','<<isa<<','<<right<<','<<work<<','<<std::uint64_t(o[(f.fixture+rep+calls)%o.size()])<<','<<available(Isa::avx2)<<','<<available(Isa::avx512bw)<<'\n';
}
template<class E> static void batch(Meta f,unsigned route,unsigned calls,unsigned rep,Shape s,const Values& b,const std::vector<Values>& a,const std::vector<Values>& e){
    Workspace w;Stats st;
    auto begin=Clock::now();E q(s,b);auto prep=Clock::now();
    for(unsigned i=0;i<calls;++i)q.multiply_into(a[i],w,st);
    auto end=Clock::now();
    require(q.output(w)==e[calls-1]);
    emit(f,route,calls,rep,ns(begin,end),ns(begin,prep),st.isa,q.right_payload_bytes(),st.workspace_capacity_bytes,q.output(w));
}
template<class E> static void warm(Meta f,unsigned route,unsigned rep,const E& q,Workspace&w,Stats&st,const Values&a,const Values&e){
    auto begin=Clock::now();q.multiply_into(a,w,st);auto end=Clock::now();
    require(q.output(w)==e);
    emit(f,route,0,rep,ns(begin,end),0,st.isa,q.right_payload_bytes(),st.workspace_capacity_bytes,q.output(w));
}
int main(){
    std::mt19937_64 rng(2395813),order(2395814);unsigned verified=0;
    std::cout<<"fixture,period,dense,mag,route,calls,rep,ns,prep_ns,isa,bytes_right,bytes_workspace,checksum,avx2,avx512\n";
    for(unsigned id=0;id<sizeof(shapes)/sizeof(shapes[0]);++id)
    for(unsigned period:{4u,8u})for(unsigned dense:{0u,1u})for(I mag:{I(63),I(1048576)}){
        auto s=shapes[id];Meta f{id,period,dense,mag};Values b(s.k*s.n);
        for(std::size_t k=0;k<s.k;++k)if(dense||k%3){
            auto* row=b.data()+k*s.n;
            for(unsigned j=0;j<period;++j)row[j]=I(rng()%std::uint64_t(2*mag+1))-mag;
            row[0]=mag;if(period==8)row[4]=-mag;
            for(std::size_t j=period;j<s.n;++j)row[j]=row[j%period];
        }
        std::vector<Values> a(64,Values(s.m*s.k)),e;
        for(auto& v:a){for(auto& x:v)x=I(rng()%std::uint64_t(2*mag+1))-mag;e.push_back(exact(s,v,b));}
        PreparedRight q(s,b);manti::matrix238::PreparedRight old(s,b);manti::matrix239::PreparedRight last(s,b);Workspace w,u,v;Stats st,os,ls;
        bool target=available(Isa::avx512bw)&&dense&&period==8;
        for(unsigned i=0;i<64;++i){
            q.multiply_into(a[i],w,st);old.multiply_into(a[i],u,os);last.multiply_into(a[i],v,ls);
            require(q.output(w)==e[i]&&old.output(u)==e[i]&&last.output(v)==e[i]);
            if(available(Isa::avx2))require(st.isa==(target?97u:period==4?66u:67u)&&os.isa==(period==4?66u:67u)&&ls.isa==st.isa);
            verified+=3;
        }
        for(unsigned rep=0;rep<9;++rep){
            for(unsigned t=0,start=order()%3;t<3;++t)switch((start+t)%3){case 0:warm(f,0,rep,q,w,st,a[rep],e[rep]);break;case 1:warm(f,1,rep,old,u,os,a[rep],e[rep]);break;case 2:warm(f,2,rep,last,v,ls,a[rep],e[rep]);break;}
        }
        std::vector<std::pair<unsigned,unsigned>> jobs;
        for(unsigned calls:{1u,4u,16u,64u})for(unsigned rep=0;rep<3;++rep)jobs.emplace_back(calls,rep);
        std::shuffle(jobs.begin(),jobs.end(),order);
        for(auto [calls,rep]:jobs){
            for(unsigned t=0,start=order()%3;t<3;++t)switch((start+t)%3){case 0:batch<PreparedRight>(f,0,calls,rep,s,b,a,e);break;case 1:batch<manti::matrix238::PreparedRight>(f,1,calls,rep,s,b,a,e);break;case 2:batch<manti::matrix239::PreparedRight>(f,2,calls,rep,s,b,a,e);break;}
        }
    }
    require(verified==18432);
    std::cerr<<"V240_TINY_PREFLIGHT verified_calls="<<verified<<"\n";
    std::cout<<"ALL_TINY_PARITY_PASS\n";
}
