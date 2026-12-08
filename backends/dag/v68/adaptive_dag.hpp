#pragma once
#include "number.hpp"
namespace manti::dag68 {
using dag66::Id;using dag66::Node;using dag66::Builder;using dag66::Edit;using dag66::Stats;
class Engine {
    std::vector<Node> nodes_;
    std::vector<Id> outputs_,inputs_;
    std::vector<unsigned char> active_;
    std::vector<std::vector<Id>> users_;
    std::vector<Number> values_;
    bool ready_=false;
public:
    Engine(const Builder& b,std::vector<Id> outputs):nodes_(b.nodes()),outputs_(std::move(outputs)),active_(nodes_.size()),users_(nodes_.size()){
        if(outputs_.empty())throw std::invalid_argument("outputs");
        for(auto id:outputs_){if(id>=nodes_.size())throw std::invalid_argument("output");active_[id]=1;}
        for(Id i=nodes_.size();i-->0;)if(active_[i]){
            auto n=nodes_[i];if(n.op!=Op::input&&n.op!=Op::constant){active_[n.a]=active_[n.b]=1;users_[n.a].push_back(i);if(n.a!=n.b)users_[n.b].push_back(i);}
        }
        for(Id i=0;i<nodes_.size();++i)if(active_[i]&&nodes_[i].op==Op::input)inputs_.push_back(i);
    }
    const std::vector<Id>& inputs()const noexcept{return inputs_;}
    std::size_t node_count()const noexcept{return nodes_.size();}
    Stats reset(const std::vector<Q>& inputs){
        if(inputs.size()!=inputs_.size())throw std::invalid_argument("input count");
        std::vector<Number> next(nodes_.size());std::size_t k=0;Stats stats;
        for(Id i=0;i<nodes_.size();++i)if(active_[i]){
            const auto& n=nodes_[i];
            if(n.op==Op::input)next[i]=Number::from(inputs[k++]);
            else if(n.op==Op::constant)next[i]=Number::from(n.value);
            else{next[i]=calculate(n.op,next[n.a],next[n.b]);++stats.evaluated;}
        }
        values_.swap(next);ready_=true;return stats;
    }
    Stats update(const std::vector<Edit>& edits){
        if(!ready_)throw std::logic_error("reset required");
        std::set<Id> seen;std::map<Id,Number> staged;
        Stats s;
        // Validate and canonicalize all edits before any persistent mutation.
        for(const auto& e:edits){
            if(e.input>=nodes_.size()||!active_[e.input]||nodes_[e.input].op!=Op::input||!seen.insert(e.input).second)throw std::invalid_argument("input edit");
            auto q=Number::from(e.value);if(q!=values_[e.input]){staged.emplace(e.input,std::move(q));++s.input_changes;}
        }
        std::set<Id> pending;
        auto enqueue=[&](Id id){for(auto u:users_[id])pending.insert(u);};
        for(const auto& e:staged)enqueue(e.first);
        auto read=[&](Id id)->const Number&{auto p=staged.find(id);return p==staged.end()?values_[id]:p->second;};
        // Topological IDs ensure each affected node is visited once, after every changed operand.
        while(!pending.empty()){
            auto i=*pending.begin();pending.erase(pending.begin());const auto& n=nodes_[i];
            auto q=calculate(n.op,read(n.a),read(n.b));++s.evaluated;
            if(q!=values_[i]){staged.emplace(i,std::move(q));++s.value_changes;enqueue(i);}
        }
        // Number swap is allocation-free; any earlier exception leaves persistent state unchanged.
        for(auto& e:staged)values_[e.first].swap(e.second);
        return s;
    }
    std::vector<Q> outputs()const{
        if(!ready_)throw std::logic_error("reset required");
        std::vector<Q> out;out.reserve(outputs_.size());for(auto i:outputs_)out.push_back(values_[i].rational());return out;
    }
};
}
