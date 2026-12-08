#include "dyad33.hpp"
#include "adaptive32.hpp"
#include <cassert>
#include <iostream>
using u33::D;using u33::evaluate;using u33::scale_limit;
int main(){size_t c=0;
 for(unsigned bits:{262144u,1048576u}){Z x=1; x<<=bits-1;x+=3;u33::Graph g({{'I'},{'I'},{'*',0,1},{'-',2,2},{'H',2,0,13}});u33::Engine a(g,true),b(g,false);std::vector<D> in{D(-x,3),D(x,7)};a.full(in);b.full(in);for(size_t i=0;i<5;i++){assert(a.value(i)==b.value(i));c++;}assert(a.value(2).magnitude_bits()==2*bits-1);assert(a.value(2).n==-x*x);a.update({{0,D(x,3)}},0);b.full({D(x,3),D(x,7)});for(size_t i=0;i<5;i++){assert(a.value(i)==b.value(i));c++;}}
 for(unsigned w=0;w<=256;w++){std::vector<Node> ns{{'I',w,0},{'I',w,0},{'+',0,1},{'*',0,1},{'+',2,3}};Adaptive32 old(ns);u33::Graph g({{'I'},{'I'},{'+',0,1},{'*',0,1},{'+',2,3}});u33::Engine e(g,true);Z a=0,b=0;if(w){a=1;a<<=w-1;b=a-1;}old.update({a,b});e.full({D(a),D(b)});for(size_t i=0;i<5;i++){assert(e.value(i).s==0&&e.value(i).n==old.value(i));c++;}}
 u33::Graph g({{'I'},{'I'},{'*',0,1}});u33::Engine e(g,true);e.full({D(3),D(5)});for(auto edits:std::vector<std::vector<std::pair<size_t,D>>>{{{2,D(1)}},{{0,D(1)},{0,D(2)}},{{1,D(1)},{0,D(2)}}}){try{e.update(edits);assert(false);}catch(const std::invalid_argument&){}assert(e.value(2).n==15);c++;}
 try{e.update({{0,D(1,scale_limit)},{1,D(1,1)}});assert(false);}catch(const std::overflow_error&){}try{e.value(2);assert(false);}catch(const std::logic_error&){}e.full({D(3),D(5)});e.update({{0,D(7)}});assert(e.value(2).n==35);c++;
 for(unsigned s:{0u,1u,31u,62u,63u,64u,127u}){D a(Z(std::numeric_limits<long>::min()),s),b(Z(std::numeric_limits<long>::max()),0),x,y;for(char op:{'+','-','*'}){evaluate(x,op,a,b,0,true);evaluate(y,op,a,b,0,false);assert(x==y);c++;}}
 std::cout<<"edge_and_V32_comparisons "<<c<<" PASS\n";
}
