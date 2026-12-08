#pragma once
#include "graph45.hpp"
#include "profiles45.hpp"
#include <variant>
namespace u45 {
// Explicit calibration opt-in; no correctness assumptions on input magnitude.
// Only this one-step workload was measured. All other shapes use generic Graph<Q>.
class PhysicsPlan {
 using G=std::variant<std::monostate,Graph<Q>,Graph<R>>;
 G g; bool compact_=false; int threads_=1;
 public:
 PhysicsPlan(unsigned profile,S n,bool measured=false){
  if(!n||n>SIZE_MAX/2)throw std::invalid_argument("particle count");
  if(measured)for(auto p:profiles45)if(p[0]==profile&&p[1]==n){compact_=true;threads_=p[2];}
  std::vector<Node> ns={{Op::Input},{Op::Input},{Op::Physics,0,1}};
  std::vector<S> out={2},shapes={2*n,4};
  if(compact_)g.emplace<Graph<R>>(ns,out,shapes,true,true,threads_,1);
  else g.emplace<Graph<Q>>(ns,out,shapes,true,true,1,1);
 }
 bool compact()const{return compact_;} int threads()const{return threads_;}
 void run(const std::vector<V>&in,bool incremental=true){if(compact_)std::get<Graph<R>>(g).run(in,incremental);else std::get<Graph<Q>>(g).run(in,incremental);}
 V output()const{return compact_?std::get<Graph<R>>(g).output(0):std::get<Graph<Q>>(g).output(0);}
};
}
