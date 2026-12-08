#pragma once
#include "plan32.hpp"
#include <memory>
// Mode is chosen by calibration on the exact same graph. No profile => strongest safe fixed native backend or GMP.
struct Adaptive32{
 Graph graph;Plan32 plan;int mode;std::unique_ptr<Engine> mixed;std::vector<Z> big;std::vector<uint64_t> a64,in64;std::vector<U>a128,in128;bool ready=false;
 explicit Adaptive32(std::vector<Node>ns,int choice=-8):graph(std::move(ns)),plan(graph),mode(choice){if(graph.nodes.empty())throw std::invalid_argument("empty graph");S b=plan.maxbits;if(mode==-8)mode=b<=64?-3:b<=128?-4:-2;
 if(mode>=-1){if(mode>128)throw std::invalid_argument("mode");mixed=std::make_unique<Engine>(graph,mode);}
 else if(mode==-3||mode==-5){if(b>64)throw std::invalid_argument("unsafe 64");a64.resize(mode==-5?plan.slots:graph.nodes.size());in64.resize(graph.inputs.size());}
 else if(mode==-4||mode==-6){if(b>128)throw std::invalid_argument("unsafe 128");a128.resize(mode==-6?plan.slots:graph.nodes.size());in128.resize(graph.inputs.size());}
 else if(mode==-2||mode==-7)big.resize(mode==-7?plan.slots:graph.nodes.size());else throw std::invalid_argument("mode");}
 Adaptive32(const Adaptive32&)=delete;Adaptive32&operator=(const Adaptive32&)=delete;Adaptive32(Adaptive32&&)=delete;Adaptive32&operator=(Adaptive32&&)=delete;
 template<class T>void dense(std::vector<T>&v,const std::vector<T>&in){S j=0;for(S i=0;i<graph.nodes.size();i++){auto n=graph.nodes[i];v[i]=n.op=='I'?in[j++]:calc<T>(n.op,v[n.a],n.op=='S'?0:v[n.b],n.b);}}
 void update(const std::vector<Z>&in){graph.validate(in);ready=false; // invalid arguments preserve prior valid state; allocation failure invalidates state
 if(mixed)mixed->run_prevalidated(in);else if(mode==-3||mode==-5){for(S i=0;i<in.size();i++)in64[i]=uint64_t(narrow(in[i]));if(mode==-5)plan.execute(a64,in64);else dense(a64,in64);}
 else if(mode==-4||mode==-6){for(S i=0;i<in.size();i++)in128[i]=narrow(in[i]);if(mode==-6)plan.execute(a128,in128);else dense(a128,in128);}
 else if(mode==-7)plan.executeZ(big,in);else{S j=0;for(S i=0;i<graph.nodes.size();i++){auto n=graph.nodes[i];if(n.op=='I')big[i]=in[j++];else calcZ(big[i],n.op,big[n.a],big[n.op=='S'?n.a:n.b],n.b);}}ready=true;}
 Z value(S i)const{if(!ready||i>=graph.nodes.size())throw std::logic_error("no output or invalid index");if(mixed)return mixed->value(i);S k=mode==-5||mode==-6||mode==-7?plan.map[i]:i;if(mode==-2||mode==-7)return big[k];Z z;widen(z,mode==-3||mode==-5?U(a64[k]):a128[k]);return z;}
};
