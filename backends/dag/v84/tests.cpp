#include "catalog.hpp"
#include "../v78/fixtures.hpp"
#include <iostream>
#include <random>
using namespace manti::dag84;
int main(int argc,char** argv){
 bool gpu=argc>1&&std::string(argv[1])=="gpu";if(gpu&&!manti::dag80::gpu_available())return 77;
 bool bench=argc>1&&std::string(argv[1])=="benchmark";
 auto f=manti::dag82::fixture(1);manti::dag74::Options o{gpu,64u<<20,256};
 auto c=catalog(f.graph,f.outputs,o);std::mt19937 rng(840084);
 manti::dag74::Trace train,holdout;
 for(unsigned k=0;k<6;++k){Rows rows;for(unsigned i=0;i<(bench?256u:17u)+k;++i)rows.push_back({i%7==0?Q(1,3):Q(rng()%1000)});(k<3?train:holdout).push_back(rows);}
 auto oracle=c.routes.front().factory();std::size_t checks=0;
 for(auto& route:c.routes){auto e=route.factory();for(auto& trace:{train,holdout})for(auto& rows:trace){if(e(rows)!=oracle(rows))throw std::runtime_error(route.id);checks+=rows.size();}
 Rows edge{{manti::dag69::rational(INT64_MAX)},{manti::dag69::rational(INT64_MIN)}};if(e(edge)!=oracle(edge))throw std::runtime_error("overflow "+route.id);}
 auto d=manti::dag84::calibrate(f.graph,f.outputs,train,holdout,o,{100000,3,0.05,0.1});
 if(d.training.size()!=c.routes.size())throw std::runtime_error("coverage");
 for(auto& e:d.training)std::cout<<"training,"<<e.id<<','<<e.timing.cold_ms<<','<<e.timing.warm_ms<<','<<e.timing.p95_ms<<'\n';
 for(auto& e:d.holdout)std::cout<<"holdout,"<<e.id<<','<<e.timing.cold_ms<<','<<e.timing.warm_ms<<','<<e.timing.p95_ms<<'\n';
 auto bad=manti::dag82::fixture(0);auto bc=catalog(bad.graph,bad.outputs,o);
 for(auto& route:bc.routes){auto e=route.factory();bool rejected=false;try{e({{1,2,0}});}catch(const std::domain_error&){rejected=true;}if(!rejected)throw std::runtime_error("domain "+route.id);if(e({{1,2,3}})!=Rows{{3,9,3}})throw std::runtime_error("recovery "+route.id);}
 for(unsigned id=0;id<5;++id){
  auto f78=manti::dag78::fixture(id);auto cat=catalog(f78.graph,f78.outputs,o);
  manti::dag66::Engine ref(f78.graph,f78.outputs);Rows rows,expected;
  std::mt19937 hold(781984+id);
  for(unsigned i=0;i<67;++i){std::vector<Q> row;for(auto x:ref.inputs()){(void)x;row.push_back(i%11==0?manti::dag69::rational(INT64_MAX):i%13==0?manti::dag69::rational(INT64_MIN):i%7==0?Q(1,3):Q(1+hold()%100));}ref.reset(row);expected.push_back(ref.outputs());rows.push_back(std::move(row));}
  unsigned matched=0;for(auto& route:cat.routes)if(route.id.rfind("v78/",0)==0){++matched;if(route.factory()(rows)!=expected)throw std::runtime_error("V78 holdout parity");}
  if(matched!=2)throw std::runtime_error("V78 registration");
 }
 {Builder b;auto x=b.input();auto c=b.constant(1234567);auto y=b.binary(manti::dag66::Op::add,x,c);auto cat=catalog(b,{y},o);for(auto& route:cat.routes)if(route.id.rfind("v78/",0)==0)throw std::runtime_error("unregistered V78 graph");}
 for(auto& s:c.excluded)std::cout<<"excluded,"<<s<<'\n';
 std::cout<<"routes="<<c.routes.size()<<" checks="<<checks<<" domain_routes="<<bc.routes.size()<<" selected="<<d.selected<<" physical="<<gpu<<'\n';
}
