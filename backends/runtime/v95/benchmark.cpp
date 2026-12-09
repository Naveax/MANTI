#include "fixtures.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <iostream>
#include <iomanip>
using namespace manti::runtime95;
template<class In,class Out> void measure(const std::string& name,std::size_t n,
 const std::vector<runtime75::Candidate<In,Out>>& classic,const std::vector<runtime75::Candidate<In,Out>>& manti,
 const runtime75::Factory<In,Out>& oracle,const std::vector<In>& train,const std::vector<In>& hold){
    // Independent training selects each family winner; holdout is not used to pick routes.
    auto run=[&](const char* family,const auto& c){
        auto d=calibrate(c,oracle,train,hold,{100000,3,0.0,1.0});
        auto i=std::find_if(c.begin(),c.end(),[&](auto& x){return x.id==d.winner;});
        if(i==c.end())throw std::logic_error("winner");
        auto call=i->factory(),ref=oracle();std::vector<Out> expected;
        for(auto& x:hold)expected.push_back(ref(x));std::vector<double> raw;
        for(unsigned k=0;k<10;++k){auto t=std::chrono::steady_clock::now();
            for(std::size_t j=0;j<hold.size();++j)if(call(hold[j])!=expected[j])throw std::logic_error("holdout parity");
            auto ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t).count()/hold.size();if(k)raw.push_back(ns);}
        std::sort(raw.begin(),raw.end());
        std::cout<<"RESULT,"<<name<<','<<n<<','<<family<<','<<i->id<<','<<raw[4]<<','<<raw.back()<<','<<d.calibration_ms<<','<<d.selected<<'\n';
        for(auto v:raw)std::cout<<"RAW,"<<name<<','<<n<<','<<family<<','<<v<<'\n';
    };run("classic",classic);run("manti",manti);
}
using namespace manti;
int main(){
    std::cout<<std::setprecision(12);std::mt19937_64 rng(950096);Options o;o.workers=4;o.min_rows=256;
    for(unsigned kind=0;kind<3;++kind)for(unsigned mix:{0u,2u}){
        auto f=fixture(kind);auto c=math_routes(f.graph,f.outputs,o);
        MathCandidate classic{"classic_gmp_formula",[kind](){return [kind](const Rows& r){return formula(kind,r);};}};
        std::vector<MathCandidate> baseline{classic,runtime94::candidate(classic,{2,256}),runtime94::candidate(classic,{4,256})};
        runtime75::Factory<Rows,Rows> oracle=[f](){return [f](const Rows& r){return reference(f,r);};};
        std::vector<Rows> train,hold;for(unsigned k=0;k<4;++k)(k<2?train:hold).push_back(input(kind,4096,mix,rng));
        measure("math_"+std::to_string(kind)+"_"+std::to_string(mix),4096,baseline,c,oracle,train,hold);
    }
    for(bool wide:{false,true}){
        std::vector<Geometry> train,hold;
        for(unsigned k=0;k<4;++k){Geometry rows(16384);for(std::size_t i=0;i<rows.size();++i)for(auto& p:rows[i])for(auto& v:p)v=wide&&i%8==0?static_cast<I>(rng()):I(rng()%2001)-1000;(k<2?train:hold).push_back(std::move(rows));}
        auto c=geometry_routes();
        GeometryCandidate boost{"classic_boost256",[](){return [](const Geometry& rows){Signs out;out.reserve(rows.size());using W=boost::multiprecision::int256_t;
            for(auto& a:rows){std::array<geometry71::P3<W>,4> p;for(unsigned i=0;i<4;++i)for(unsigned j=0;j<3;++j)p[i][j]=a[i][j];out.push_back(geometry71::sign(geometry71::det3(p[0],p[1],p[2],p[3])));}return out;};}};
        std::vector<GeometryCandidate> baseline{boost};
        if(!wide)baseline.push_back({"classic_int64_bounded",[](){return [](const Geometry& rows){Signs out;out.reserve(rows.size());for(auto& a:rows)out.push_back(geometry71::sign(geometry71::det3(a[0],a[1],a[2],a[3])));return out;};}});
        measure(wide?"geometry_full":"geometry_small",16384,baseline,c,c.front().factory,train,hold);
    }
    for(I s:{1,4,32,128}){
        auto c=contact_routes(o);std::vector<Contact> train,hold;
        for(unsigned k=0;k<4;++k)(k<2?train:hold).push_back(scene(4096,s,rng));
        std::vector<ContactCandidate> baseline{
          {"classic_all_pairs",[](){return [](const Contact& c){return cuda58::cpu_reference(c.points,c.radius);};}},
          {"classic_sweep",[](){return [](const Contact& c){return physics92::sweep(c.points,c.radius).force;};}},
          {"classic_parallel_all_4",[](){return [](const Contact& c){cuda58::validate(c.points,c.radius);Points out(c.points.size());auto w=runtime94::workers_for(c.points.size(),{4,256});
              runtime94::parallel(w,[&](unsigned k){for(auto i=runtime94::boundary(c.points.size(),k,w);i<runtime94::boundary(c.points.size(),k+1,w);++i){cuda58::Point sum{};for(std::size_t j=0;j<c.points.size();++j)if(i!=j)cuda58::add(sum,cuda58::contribution(c.points[i],c.points[j],c.radius));out[i]=sum;}});return out;};}}};
        measure("physics_"+std::to_string(s),4096,baseline,c,baseline.front().factory,train,hold);
    }
    std::cout<<"ALL_PARITY_PASS\n";
}
