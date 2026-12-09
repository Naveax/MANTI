#include "../v106/measurement.hpp"
#include "catalog.hpp"
#include <boost/multiprecision/cpp_int.hpp>
using namespace manti::runtime100;
using namespace manti;
int main(){
    std::cout<<std::setprecision(std::numeric_limits<double>::max_digits10);std::mt19937_64 rng(1140106);Options o;o.workers=4;o.min_rows=256;
    for(unsigned kind=0;kind<3;++kind)for(unsigned mix:{0u,1u,2u}){
        auto f=fixture(kind);auto c=manti::runtime114::math_catalog(f.graph,f.outputs,o);
        MathCandidate classic{"classic_gmp_formula",[kind](){return [kind](const Rows& r){return formula(kind,r);};}};
        std::vector<MathCandidate> baseline{classic,runtime94::candidate(classic,{2,256}),runtime94::candidate(classic,{4,256})};
        MathCandidate raw{"classic_raw_gmp_formula",[kind](){return [kind](const Rows& r){return manti::runtime100::classic::raw_formula(kind,r);};}};
        baseline.push_back(raw);baseline.push_back(runtime94::candidate(raw,{2,256}));baseline.push_back(runtime94::candidate(raw,{4,256}));
        manti::runtime114::add_previous(baseline,manti::runtime106::math_catalog(f.graph,f.outputs,o));
        ::manti::runtime75::Factory<Rows,Rows> oracle=[f](){return [f](const Rows& r){return reference(f,r);};};
        std::vector<Rows> train,validation,blind;for(unsigned k=0;k<8;++k)(k<2?train:k<4?validation:blind).push_back(input(kind,4096,mix,rng));
        manti::runtime106::measure("math_"+std::to_string(kind)+"_"+std::to_string(mix),4096,baseline,c,oracle,train,validation,blind);
    }
    for(unsigned profile:{0u,1u,2u,3u,4u}){
        std::vector<Geometry> train,validation,blind;
        for(unsigned k=0;k<8;++k){Geometry rows(16384);for(std::size_t i=0;i<rows.size();++i)for(auto& p:rows[i])for(auto& v:p)v=profile==4?(i%2?INT64_MAX-65536:INT64_MIN+65536)+I(rng()%32768):(profile>=2||(profile==1&&i%8==0))?static_cast<I>(rng()):I(rng()%2001)-1000;if(profile==3)for(auto& a:rows)a[3]=a[2];(k<2?train:k<4?validation:blind).push_back(std::move(rows));}
        auto c=manti::runtime114::geometry_catalog();
        GeometryCandidate boost{"classic_boost256",[](){return [](const Geometry& rows){Signs out;out.reserve(rows.size());using W=boost::multiprecision::int256_t;
            for(auto& a:rows){std::array<geometry71::P3<W>,4> p;for(unsigned i=0;i<4;++i)for(unsigned j=0;j<3;++j)p[i][j]=a[i][j];out.push_back(geometry71::sign(geometry71::det3(p[0],p[1],p[2],p[3])));}return out;};}};
        std::vector<GeometryCandidate> baseline{boost};
        if(profile==0)baseline.push_back({"classic_int64_bounded",[](){return [](const Geometry& rows){Signs out;out.reserve(rows.size());for(auto& a:rows)out.push_back(geometry71::sign(geometry71::det3(a[0],a[1],a[2],a[3])));return out;};}});
        if(profile==4)baseline.push_back({"classic_translated_int64",[](){return [](const Geometry& rows){Signs out;out.reserve(rows.size());
            for(auto& a:rows){auto x=a;for(auto& p:x)for(unsigned j=0;j<3;++j)p[j]-=a[0][j];
                const geometry71::P3<I> zero{};out.push_back(geometry71::sign(geometry71::det3(zero,x[1],x[2],x[3])));}return out;};}});
        manti::runtime114::add_previous(baseline,manti::runtime100::geometry_routes());
        manti::runtime106::measure(profile==0?"geometry_small":profile==1?"geometry_mixed":profile==2?"geometry_full":profile==3?"geometry_degenerate":"geometry_translated",16384,baseline,c,c.front().factory,train,validation,blind);
    }
    for(I s:{1,4,16,32,128,256}){
        auto c=manti::runtime114::contact_catalog(o);std::vector<Contact> train,validation,blind;
        for(unsigned k=0;k<8;++k){
            auto x=scene(4096,s==256?16:s,rng);
            if(s==256){auto unique=x.points;unique.resize(64);for(std::size_t j=0;j<x.points.size();++j)x.points[j]=unique[j%64];std::shuffle(x.points.begin(),x.points.end(),rng);}
            (k<2?train:k<4?validation:blind).push_back(std::move(x));
        }
        std::vector<ContactCandidate> baseline{
          {"classic_all_pairs",[](){return [](const Contact& c){return cuda58::cpu_reference(c.points,c.radius);};}},
          {"classic_sweep",[](){return [](const Contact& c){return physics92::sweep(c.points,c.radius).force;};}},
          {"classic_parallel_all_4",[](){return [](const Contact& c){cuda58::validate(c.points,c.radius);Points out(c.points.size());auto w=runtime94::workers_for(c.points.size(),{4,256});
              runtime94::parallel(w,[&](unsigned k){for(auto i=runtime94::boundary(c.points.size(),k,w);i<runtime94::boundary(c.points.size(),k+1,w);++i){cuda58::Point sum{};for(std::size_t j=0;j<c.points.size();++j)if(i!=j)cuda58::add(sum,cuda58::contribution(c.points[i],c.points[j],c.radius));out[i]=sum;}});return out;};}}};
        baseline.push_back({"classic_hash_grid_1",[](){return [](const Contact& c){return classic::hash_grid(c,1);};}});
        baseline.push_back({"classic_hash_grid_4",[](){return [](const Contact& c){return classic::hash_grid(c,4);};}});
        baseline.push_back({"control_moment_or_grid",[](){return [](const Contact& c){return classic::moment_or_grid(c);};}});
        manti::runtime114::add_previous(baseline,manti::runtime106::contact_catalog(o));
        manti::runtime106::measure(s==256?"physics_repeated":"physics_"+std::to_string(s),4096,baseline,c,baseline.front().factory,train,validation,blind);
    }
    std::cout<<"ALL_PARITY_PASS\n";
}
