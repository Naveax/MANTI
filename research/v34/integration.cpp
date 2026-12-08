#define main regression_main
#include "graph_test.cpp"
#undef main
#include "profile34.hpp"
int main(){std::mt19937_64 rng(34013);S count=0,frames=0,rejected=0;for(int p=0;p<4;p++)for(int s=0;s<3;s++){auto ns=graph(1027,64,s);Graph g(ns);Engine<Q>ref(g);Adaptive a(ns,measured_mode(p,s));std::vector<Q>in(64);for(auto&x:in)x=gen(rng,p);in[0]=p==0?Q(1):p==1?Q(2):Q(3,7);a.full(in);ref.full(in);for(S i=0;i<ns.size();i++){assert(a.value(i)==ref.value(i));count++;}for(int k=0;k<20;k++){S ix=1+rng()%63;in[ix]=gen(rng,p);a.update({{ix,in[ix]}});ref.full(in);for(S i=0;i<ns.size();i++){assert(a.value(i)==ref.value(i));count++;}frames++;}try{a.update({{64,Q(1)}});assert(false);}catch(const std::invalid_argument&){rejected++;}assert(a.ready());}std::cout<<"{\"comparisons\":"<<count<<",\"updates\":"<<frames<<",\"rejections\":"<<rejected<<",\"mismatches\":0}\n";}
