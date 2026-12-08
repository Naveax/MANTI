#pragma once
#include "rational34.hpp"
namespace u34 {
struct Mode {int type=0,threads=1;S cutoff=64;};
// Only use calibrated modes on matching hardware/topology/workload. Default is serial GMP.
// Backend fixed per engine lifetime; no duplicate resident numeric state.
class Adaptive {
 Graph graph;Mode mode;std::unique_ptr<Engine<Q>> q;std::unique_ptr<Engine<Rat>> r;
 static Q canonical(Q x){if(mpz_sgn(mpq_denref(x.get_mpq_t()))==0)throw std::domain_error("zero denominator");x.canonicalize();return x;}
public:
 explicit Adaptive(std::vector<Node> nodes,Mode m={}):graph(std::move(nodes)),mode(m){if(m.type<0||m.type>1||m.threads<1||m.threads>64||!m.cutoff)throw std::invalid_argument("mode");if(m.type)r=std::make_unique<Engine<Rat>>(graph);else q=std::make_unique<Engine<Q>>(graph);}
 Adaptive(const Adaptive&)=delete;Adaptive&operator=(const Adaptive&)=delete;Adaptive(Adaptive&&)=delete;Adaptive&operator=(Adaptive&&)=delete;
 void full(const std::vector<Q>&in){if(in.size()!=graph.inputs.size())throw std::invalid_argument("input count");if(r){std::vector<Rat>v;v.reserve(in.size());for(auto&x:in)v.push_back(Rat::from(x));r->full(v,mode.threads,mode.cutoff);}else{std::vector<Q>v;v.reserve(in.size());for(auto&x:in)v.push_back(canonical(x));q->full(v,mode.threads,mode.cutoff);}}
 void update(const std::vector<std::pair<S,Q>>&edits){for(S j=0;j<edits.size();j++)if(edits[j].first>=graph.inputs.size()||(j&&edits[j-1].first>=edits[j].first))throw std::invalid_argument("edits");if(r){std::vector<std::pair<S,Rat>>v;v.reserve(edits.size());for(auto&x:edits)v.emplace_back(x.first,Rat::from(x.second));r->update(v);}else{std::vector<std::pair<S,Q>>v;v.reserve(edits.size());for(auto&x:edits)v.emplace_back(x.first,canonical(x.second));q->update(v);}}
 Q value(S i)const{return r?r->value(i).exact():q->value(i);}
 bool ready()const{return r?r->ready():q->ready();}Mode selected()const{return mode;}
};
}
