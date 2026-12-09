#include "measurement.hpp"
#include "catalog.hpp"
#include <sstream>
using namespace manti::runtime106;
void ck(bool v){if(!v)throw std::runtime_error("V106 evidence contract");}
int main(){
    Decision d;d.winner="fast_train";d.selected="reference";
    ck(selected_index(d,{"reference","fast_train"})==0);
    d.selected="fast_train";ck(selected_index(d,{"reference","fast_train"})==1);
    try{selected_index(d,{"reference"});throw std::logic_error("missing");}catch(const std::logic_error& e){ck(std::string(e.what())=="selected route missing");}
    std::vector<double> samples;for(unsigned i=1;i<=36;++i)samples.push_back(i);
    auto s=summarize(samples);ck(s.median_ns==18&&s.p95_ns==35);
    ck(percentile({1,2,3},95)==3);
    try{percentile({-1,2},50);throw std::logic_error("timing");}catch(const std::invalid_argument&){}
    // End-to-end synthetic contract: expected_calls=0 forces baseline
    // selection without timing any alternate factory. Blind data must not
    // be passed into calibration. Verify exactly 36 per-call raw samples.
    unsigned alt=0;
    std::vector<Candidate<int,int>> routes{
        {"reference",[](){return [](const int& x){return x+1;};}},
        {"alternate",[&](){++alt;return [](const int& x){return x+1;};}}};
    Factory<int,int> oracle=routes.front().factory;
    std::ostringstream log;auto* old=std::cout.rdbuf(log.rdbuf());
    try{measure("synthetic",1,routes,routes,oracle,{1,2},{3,4},{5,6,7,8},{0,3,.05,.1});}
    catch(...){std::cout.rdbuf(old);throw;}std::cout.rdbuf(old);
    ck(alt==0);auto line=log.str();ck(line.find("DECISION,synthetic,1,manti,reference,reference,0,0,0")!=std::string::npos);
    unsigned raw=0;std::istringstream stream(line);std::string item;
    while(std::getline(stream,item))if(item.rfind("RAW,",0)==0)++raw;
    ck(raw==72);
    // Verify all catalog candidates preserve exact outputs and unique identities.
    manti::runtime100::Options options;options.workers=4;options.min_rows=1;
    std::mt19937_64 rng(1060207);
    auto f=manti::runtime100::fixture(2);
    auto rows=manti::runtime100::input(2,17,1,rng);
    auto expected=manti::runtime100::reference(f,rows);
    std::set<std::string> ids;
    bool pool=false,range=false;
    for(auto& c:math_catalog(f.graph,f.outputs,options)){
        ck(ids.insert(c.id).second);auto session=c.factory();ck(session(rows)==expected);ck(session(rows)==expected);
        pool=pool||c.id.rfind("v103/",0)==0;range=range||c.id.rfind("v104/",0)==0;
    }
    ck(pool&&range);
    auto scene=manti::runtime100::scene(33,16,rng);
    auto force=manti::cuda58::cpu_reference(scene.points,scene.radius);
    ids.clear();bool fused=false;
    for(auto& c:contact_catalog(options)){
        ck(ids.insert(c.id).second);auto session=c.factory();ck(session(scene)==force);ck(session(scene)==force);
        fused=fused||c.id.rfind("v105/",0)==0;
    }
    ck(fused);
    std::cout<<"V106 measurement contract PASS raw="<<raw<<"\n";
}
