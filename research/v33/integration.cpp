#include "adaptive33.hpp"
#include <random>
#include <iostream>
#include <cassert>
using namespace u33;
int main(){std::mt19937_64 r(3391);size_t comparisons=0,updates=0,invalid=0;for(int profile=0;profile<6;profile++){
 std::vector<Node> nodes(24,{'I'});for(size_t i=24;i<1027;i++){size_t a=r()%i,b=r()%i;char op=i%3==0?'H':i%3==1?'+':'-';if(i%17==0){op='*';a%=24;b%=24;}if(i%11==0){op='-';b=a;}nodes.push_back({op,a,b,op=='H'?unsigned(i%6):0});}
 // Deliberately exercise all backend types and an unseen edit count.
 Adaptive33 a(nodes,{{1,101},{2,102},{3,135},{4,-1},{5,-2},{6,203}});Graph g(nodes);Engine ref(g);auto sample=[&](){Z v=(long)(r()%8191)-4095;if(profile%2)v<<=100;return D(v,unsigned(r()%20));};std::vector<D> in;for(int j=0;j<24;j++)in.push_back(sample());a.full(in);
 for(int j=0;j<120;j++){std::vector<std::pair<S,D>> edits;for(int k=0;k<j%8;k++){in[k]=sample();edits.emplace_back(k,in[k]);}a.update(edits);ref.full(in);for(size_t i=0;i<nodes.size();i++){assert(a.value(i)==ref.value(i));comparisons++;}updates++;try{a.update({{24,D(1)}});assert(false);}catch(const std::invalid_argument&){}assert(a.value(1026)==ref.value(1026));invalid++;}
 }
 std::cout<<"{\"updates\":"<<updates<<",\"comparisons\":"<<comparisons<<",\"invalid\":"<<invalid<<"}\n";
}
