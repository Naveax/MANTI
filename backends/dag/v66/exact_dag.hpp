#pragma once
#include <gmpxx.h>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
namespace manti::dag66 {
using Q=mpq_class;using Id=std::size_t;
enum class Op {input,constant,add,sub,mul,div};
struct Node {Op op;Id a=0,b=0;Q value=0;};
inline Q canonical(Q q){
    if(mpz_sgn(mpq_denref(q.get_mpq_t()))==0)throw std::domain_error("zero denominator");
    q.canonicalize();return q;
}
inline Q apply(Op op,const Q& a,const Q& b){
    switch(op){
        case Op::add:return Q(a+b);
        case Op::sub:return Q(a-b);
        case Op::mul:return Q(a*b);
        case Op::div:if(b==0)throw std::domain_error("division by zero");return Q(a/b);
        default:throw std::logic_error("not arithmetic");
    }
}
class Builder {
    std::vector<Node> nodes_;
    std::map<Q,Id> constants_;
    std::map<std::tuple<Op,Id,Id>,Id> expressions_;
public:
    Id input(){auto id=nodes_.size();nodes_.push_back({Op::input});return id;}
    Id constant(Q q){
        q=canonical(std::move(q));auto pos=constants_.find(q);if(pos!=constants_.end())return pos->second;
        auto id=nodes_.size();nodes_.push_back({Op::constant,0,0,q});
        try{constants_.emplace(std::move(q),id);}catch(...){nodes_.pop_back();throw;}return id;
    }
    Id binary(Op op,Id a,Id b){
        if(a>=nodes_.size()||b>=nodes_.size())throw std::invalid_argument("operand");
        if(op!=Op::add&&op!=Op::sub&&op!=Op::mul&&op!=Op::div)throw std::invalid_argument("operation");
        if((op==Op::add||op==Op::mul)&&a>b)std::swap(a,b);
        auto key=std::make_tuple(op,a,b);auto pos=expressions_.find(key);if(pos!=expressions_.end())return pos->second;
        auto id=nodes_.size();nodes_.push_back({op,a,b});
        try{expressions_.emplace(key,id);}catch(...){nodes_.pop_back();throw;}return id;
    }
    const std::vector<Node>& nodes()const noexcept{return nodes_;}
};
struct Edit {Id input;Q value;};
struct Stats {std::size_t input_changes=0,evaluated=0,value_changes=0;};
// Graph snapshot, only output-reachable nodes are active. IDs refer to the source builder.
class Engine {
    std::vector<Node> nodes_;
    std::vector<Id> outputs_,inputs_;
    std::vector<unsigned char> active_;
    std::vector<std::vector<Id>> users_;
    std::vector<Q> values_;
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
        std::vector<Q> next(nodes_.size());std::size_t k=0;Stats stats;
        for(Id i=0;i<nodes_.size();++i)if(active_[i]){
            const auto& n=nodes_[i];
            if(n.op==Op::input)next[i]=canonical(inputs[k++]);
            else if(n.op==Op::constant)next[i]=n.value;
            else{next[i]=apply(n.op,next[n.a],next[n.b]);++stats.evaluated;}
        }
        values_.swap(next);ready_=true;return stats;
    }
    Stats update(const std::vector<Edit>& edits){
        if(!ready_)throw std::logic_error("reset required");
        std::set<Id> seen;std::map<Id,Q> staged;
        Stats s;
        // Validate and canonicalize all edits before any persistent mutation.
        for(const auto& e:edits){
            if(e.input>=nodes_.size()||!active_[e.input]||nodes_[e.input].op!=Op::input||!seen.insert(e.input).second)throw std::invalid_argument("input edit");
            auto q=canonical(e.value);if(q!=values_[e.input]){staged.emplace(e.input,std::move(q));++s.input_changes;}
        }
        std::set<Id> pending;
        auto enqueue=[&](Id id){for(auto u:users_[id])pending.insert(u);};
        for(const auto& e:staged)enqueue(e.first);
        auto read=[&](Id id)->const Q&{auto p=staged.find(id);return p==staged.end()?values_[id]:p->second;};
        // Topological IDs ensure each affected node is visited once, after every changed operand.
        while(!pending.empty()){
            auto i=*pending.begin();pending.erase(pending.begin());const auto& n=nodes_[i];
            auto q=apply(n.op,read(n.a),read(n.b));++s.evaluated;
            if(q!=values_[i]){staged.emplace(i,std::move(q));++s.value_changes;enqueue(i);}
        }
        // GMP swap is allocation-free; any earlier exception leaves persistent state unchanged.
        for(auto& e:staged)mpq_swap(values_[e.first].get_mpq_t(),e.second.get_mpq_t());
        return s;
    }
    std::vector<Q> outputs()const{
        if(!ready_)throw std::logic_error("reset required");
        std::vector<Q> out;out.reserve(outputs_.size());for(auto i:outputs_)out.push_back(values_[i]);return out;
    }
};
}
