#include "pool.hpp"
#include "../../dag/v90/candidate.hpp"
#include <chrono>
#include <random>
#include <iostream>
using namespace manti::runtime103;using Clock=std::chrono::steady_clock;
using manti::dag66::Q;using manti::dag66::Builder;using manti::dag66::Op;
template<class T> using Named=std::pair<std::string,std::function<T()>>;
template<class T> void measure(std::string profile,unsigned n,const T& expected,std::vector<Named<T>> routes,std::mt19937& rng){
    std::vector<unsigned> order(routes.size());std::iota(order.begin(),order.end(),0);
    for(unsigned k=0;k<10;++k){std::shuffle(order.begin(),order.end(),rng);for(auto i:order){
        auto t=Clock::now();auto out=routes[i].second();auto us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
        if(out!=expected)throw std::runtime_error("benchmark parity");
        if(k)std::cout<<profile<<','<<n<<','<<routes[i].first<<','<<k-1<<','<<us<<'\n';
    }}
}
int main(){
    std::mt19937 data(1030104),order(1030105);
    std::cout<<"hardware_threads="<<std::thread::hardware_concurrency()<<"\nprofile,n,route,rep,us\n";
    Builder b;auto x=b.input(),y=b.input(),v=b.binary(Op::mul,x,y),c=b.constant(Q(1,3)),two=b.constant(2);
    for(unsigned k=0;k<12;++k){v=b.binary(Op::add,v,c);v=b.binary(Op::div,v,two);v=b.binary(Op::sub,v,y);}
    manti::dag66::Engine ref(b,{v});
    Candidate classic{"classic_gmp",[](){return [](const Rows& rows){Rows out;out.reserve(rows.size());for(auto& row:rows){
        Q x=row[0],y=row[1];x.canonicalize();y.canonicalize();Q v=x*y;
        for(unsigned k=0;k<12;++k){v+=Q(1,3);v/=2;v-=y;}out.push_back({std::move(v)});}
        return out;};}};
    for(unsigned n:{128u,512u,4096u,16384u}){
        Rows rows,expected;for(unsigned i=0;i<n;++i){rows.push_back({Q(long(data()%127)-63,1+data()%7),Q(long(data()%127)-63,1+data()%11)});ref.reset(rows.back());expected.push_back(ref.outputs());}
        std::vector<Named<Rows>> routes;
        for(auto base:{classic,manti::dag90::candidate(b,{v})})for(unsigned w:{1u,2u,4u,8u}){
            auto old=std::make_shared<manti::runtime94::Batch>(base,Options{w,64});
            auto e=std::make_shared<Batch>(base,Options{w,64});
            routes.emplace_back("v94/"+base.id+"/"+std::to_string(w),[&,old]{return old->evaluate(rows).outputs;});
            routes.emplace_back("v103/"+base.id+"/"+std::to_string(w),[&,e]{return e->evaluate(rows).outputs;});
        }
        measure("rational",n,expected,std::move(routes),order);
    }
    for(unsigned n:{512u,4096u})for(I s:{1,4,32,128}){
        Points p;for(unsigned i=0;i<n;++i)p.push_back({I(i%16)*s+I(data()%3),I((i/16)%16)*s+I(data()%3),I(i/256)*s+I(data()%3)});
        auto expected=manti::cuda58::cpu_reference(p,64);std::vector<Named<Points>> routes{
            {"classic_all",[&]{return manti::cuda58::cpu_reference(p,64);}},
            {"v92_sweep",[&]{return manti::physics92::sweep(p,64).force;}},
            {"v92_adaptive",[&]{return manti::physics92::compute(p,64).force;}}};
        for(unsigned w:{1u,2u,4u,8u})for(auto route:{PhysicsRoute::grid,PhysicsRoute::adaptive}){
            auto e=std::make_shared<ContactSession>(Options{w,64});
            routes.emplace_back("v94_"+std::to_string(int(route))+"_"+std::to_string(w),[&,w,route]{return manti::runtime94::contact(p,64,{w,64},route).force;});
            routes.emplace_back("v103_"+std::to_string(int(route))+"_"+std::to_string(w),[&,e,route]{return e->evaluate(p,64,route).force;});
        }
        measure("physics_"+std::to_string(s),n,expected,std::move(routes),order);
    }
}
