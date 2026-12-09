#include "catalog.hpp"
#include "../v78/fixtures.hpp"
#include "generated78.hpp"
namespace manti::dag84 {
void add_v78(Catalog& c,const Builder& b,const std::vector<Id>& out){
 using Eval=dag78::Row(*)(const dag78::Row&);
 const Eval native[]={generated78::k0::evaluate,generated78::k1::evaluate,generated78::k2::evaluate,generated78::k3::evaluate,generated78::k4::evaluate};
 const Eval exact[]={generated78::k0::exact,generated78::k1::exact,generated78::k2::exact,generated78::k3::exact,generated78::k4::exact};
 for(unsigned i=0;i<5;++i){
  auto f=dag78::fixture(i);
  if(!dag79::same(Graph{"",b,out,{},0},Graph{"",f.graph,f.outputs,{},0}))continue;
  auto add=[&](const char* name,Eval fn){c.routes.push_back({name,[fn](){return [fn](const Rows& rows){Rows out;out.reserve(rows.size());for(auto& row:rows)out.push_back(fn(row));return out;};}});};
  add("v78/native_exact_replay",native[i]);add("v78/generated_gmp",exact[i]);return;
 }
 c.excluded.push_back("v78: no exact registered graph");
}
}
