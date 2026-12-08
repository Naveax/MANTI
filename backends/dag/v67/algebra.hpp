#pragma once
#include "../v66/exact_dag.hpp"
#include <memory>
namespace manti::dag67 {
using dag66::Q;using dag66::Id;using dag66::Op;using dag66::Builder;using dag66::Edit;using dag66::Stats;
struct Fact {bool total=false,constant=false;Q value=0;};
struct RewriteStats {std::size_t source_ops=0,folded=0,identities=0,total_elisions=0;};
// Optional graph snapshot for downstream execution; original API unchanged.
struct Export {Builder graph;std::vector<Id> outputs,input_map;};
// Only total expressions may be discarded. No assumptions about runtime input values.
class Optimized {
    std::vector<Id> inputs_,mapping_;
    std::vector<unsigned char> retained_;
    std::unique_ptr<dag66::Engine> engine_;
    RewriteStats stats_;
    bool ready_=false;
public:
    Optimized(const Builder& source,const std::vector<Id>& outputs,Export* exported=nullptr){
        dag66::Engine original(source,outputs);inputs_=original.inputs();
        const auto& nodes=source.nodes();mapping_.resize(nodes.size());retained_.resize(nodes.size());
        std::vector<unsigned char> reachable(nodes.size());
        for(auto id:outputs)reachable[id]=1;
        for(Id i=nodes.size();i-->0;)if(reachable[i]&&nodes[i].op!=Op::input&&nodes[i].op!=Op::constant)
            reachable[nodes[i].a]=reachable[nodes[i].b]=1;
        Builder b;std::vector<Fact> facts;
        auto record=[&](Id id,Fact f){if(facts.size()<=id)facts.resize(id+1);facts[id]=std::move(f);return id;};
        auto constant=[&](Q q){auto id=b.constant(q);return record(id,{true,true,std::move(q)});};
        for(Id i=0;i<nodes.size();++i)if(reachable[i]){
            const auto& n=nodes[i];
            if(n.op==Op::input){mapping_[i]=record(b.input(),{true,false,0});continue;}
            if(n.op==Op::constant){mapping_[i]=constant(n.value);continue;}
            ++stats_.source_ops;
            auto a=mapping_[n.a],c=mapping_[n.b];auto x=facts[a],y=facts[c];
            auto is=[](const Fact& f,long v){return f.constant&&f.value==v;};
            if(x.constant&&y.constant&&(n.op!=Op::div||y.value!=0)){
                mapping_[i]=constant(dag66::apply(n.op,x.value,y.value));++stats_.folded;continue;
            }
            if((n.op==Op::add&&is(y,0))||(n.op==Op::sub&&is(y,0))||(n.op==Op::mul&&is(y,1))||(n.op==Op::div&&is(y,1))){
                mapping_[i]=a;++stats_.identities;continue;
            }
            if((n.op==Op::add&&is(x,0))||(n.op==Op::mul&&is(x,1))){
                mapping_[i]=c;++stats_.identities;continue;
            }
            if((n.op==Op::sub&&a==c&&x.total)||(n.op==Op::mul&&((is(x,0)&&y.total)||(is(y,0)&&x.total)))){
                mapping_[i]=constant(Q(0));++stats_.total_elisions;continue;
            }
            auto id=b.binary(n.op,a,c);
            mapping_[i]=record(id,{x.total&&y.total&&(n.op!=Op::div||(y.constant&&y.value!=0)),false,0});
        }
        std::vector<Id> mapped;for(auto id:outputs)mapped.push_back(mapping_[id]);
        if(exported){exported->graph=b;exported->outputs=mapped;}
        engine_=std::make_unique<dag66::Engine>(b,std::move(mapped));
        for(auto i:inputs_)retained_[i]=std::binary_search(engine_->inputs().begin(),engine_->inputs().end(),mapping_[i]);
        if(exported){exported->input_map.clear();for(std::size_t k=0;k<inputs_.size();++k)if(retained_[inputs_[k]])exported->input_map.push_back(k);}
    }
    const std::vector<Id>& inputs()const noexcept{return inputs_;}
    RewriteStats rewrite_stats()const noexcept{return stats_;}
    Stats reset(const std::vector<Q>& values){
        if(values.size()!=inputs_.size())throw std::invalid_argument("input count");
        std::vector<Q> next;next.reserve(engine_->inputs().size());
        for(std::size_t k=0;k<values.size();++k){auto q=dag66::canonical(values[k]);if(retained_[inputs_[k]])next.push_back(std::move(q));}
        auto s=engine_->reset(next);ready_=true;return s;
    }
    Stats update(const std::vector<Edit>& edits){
        if(!ready_)throw std::logic_error("reset required");
        std::set<Id> seen;std::vector<Edit> next;
        for(const auto& e:edits){
            if(!std::binary_search(inputs_.begin(),inputs_.end(),e.input)||!seen.insert(e.input).second)throw std::invalid_argument("input edit");
            auto q=dag66::canonical(e.value);if(retained_[e.input])next.push_back({mapping_[e.input],std::move(q)});
        }
        return engine_->update(next);
    }
    std::vector<Q> outputs()const{return engine_->outputs();}
};
}
