#pragma once
#include "graph44.hpp"
#include "profiles44.hpp"
#include <variant>
namespace u44 {
// Explicit host-profile opt-in. Geometry only; all other graphs use Graph<Q> by default.
class GeometryPlan {
 unsigned profile; S count; unsigned depth; bool selected=false;
 std::variant<std::monostate,Graph<Q>,Graph<R>> graph;
 public:
 GeometryPlan(unsigned p,S n,unsigned d,bool measured=false):profile(p),count(n),depth(d){if(p>1||!n||n>SIZE_MAX/3||!d||d>4096)throw std::invalid_argument("profile");if(measured)for(auto k:profiles44)if(k[0]==p&&k[1]==n&&k[2]==d)selected=true;std::vector<Node>ns(d+1,{Op::Input});std::vector<S>shapes={3*n};shapes.insert(shapes.end(),d,12);S prev=0;for(unsigned j=0;j<d;j++){ns.push_back({Op::Affine,prev,j+1});prev=ns.size()-1;}if(selected)graph.emplace<Graph<R>>(ns,std::vector<S>{prev},shapes,true);else graph.emplace<Graph<Q>>(ns,std::vector<S>{prev},shapes,true);}
 bool hybrid()const{return selected;}
 void run(const std::vector<V>& in,bool incremental=true){if(in.size()!=depth+1)throw std::invalid_argument("count");for(S j=0;j<in.size();j++){if(in[j].size()!=(j?12:3*count))throw std::invalid_argument("shape");for(auto&q:in[j]){ // canonical public profile contract; reject out-of-range before commit
 auto a=mpq_numref(q.get_mpq_t()),b=mpq_denref(q.get_mpq_t());if(!mpz_fits_slong_p(a)||!mpz_fits_slong_p(b))throw std::domain_error("profile width");long x=mpz_get_si(a),y=mpz_get_si(b);if(y<1||y>long(profile?(j?5:7):1)||x>long(j?3:64*y)||x< -long(j?3:64*y))throw std::domain_error("profile range");}}
 if(selected)std::get<Graph<R>>(graph).run(in,incremental);else std::get<Graph<Q>>(graph).run(in,incremental);}
 V output(S i)const{return selected?std::get<Graph<R>>(graph).output(i):std::get<Graph<Q>>(graph).output(i);}
 S cached_inline_bytes()const{return selected?std::get<Graph<R>>(graph).cached_inline_bytes():std::get<Graph<Q>>(graph).cached_inline_bytes();}
};
}
