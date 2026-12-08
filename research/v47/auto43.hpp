#pragma once
#include "dag43.hpp"
#include "profiles43.hpp"
namespace u43 {
// Profile policy applies ONLY to the exact two-chain graph in bench43.cpp.
// Explicit profile opt-in is required; host-specific and excludes cold graph construction.
class TwoBranchPlan {
 unsigned b; size_t n; bool selected; std::unique_ptr<Graph> graph;
 public:
 TwoBranchPlan(unsigned bits,size_t count,unsigned depth,bool use_host_profile=false,size_t packed_budget=SIZE_MAX):b(bits),n(count),selected(false){if(!depth||bits>1048576||depth>4096)throw std::invalid_argument("plan limits");if(use_host_profile)for(auto&p:accepted43)if(p.b==b&&p.n==n&&p.d==depth)selected=true;std::vector<Node> ns(4,{Op::Input});std::vector<size_t> out;for(size_t branch=0;branch<2;branch++){size_t a=branch*2;for(unsigned j=0;j<depth;j++){ns.push_back({Op::Chain,a,branch*2+1});a=ns.size()-1;}out.push_back(a);}ns.push_back({Op::Add,out[0],out[1]});out.push_back(ns.size()-1);graph=std::make_unique<Graph>(std::move(ns),std::move(out),4,n,true,selected,selected,packed_budget);}
 bool v42_selected()const{return selected;}
 const Stats& run(const std::vector<V>& in){if(in.size()!=4)throw std::invalid_argument("input count");for(auto&v:in){if(v.size()!=n)throw std::invalid_argument("shape");for(auto&x:v)if(x<0||(x!=0&&mpz_sizeinbase(x.get_mpz_t(),2)>b))throw std::overflow_error("input range");}return graph->run(in);}
 const V& output(size_t i)const{return graph->output(i);}
};
}
