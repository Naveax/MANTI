#pragma once
#include "../v66/exact_dag.hpp"
namespace manti::dag77 {
using dag66::Q;using dag66::Id;using dag66::Op;using dag66::Builder;
struct Instruction {Op op;Id dst=0,a=0,b=0;Q value=0;};
struct PlanStats {std::size_t source_nodes=0,reachable_nodes=0,arithmetic_ops=0,slots=0;};
struct Result {std::vector<Q> outputs;std::size_t evaluated=0;};
class Plan {
    std::vector<Id> inputs_,outputs_;
    std::vector<Instruction> code_;
    PlanStats stats_;
public:
    Plan(const Builder& b,const std::vector<Id>& outputs){
        const auto& nodes=b.nodes();stats_.source_nodes=nodes.size();
        if(outputs.empty())throw std::invalid_argument("outputs");
        std::vector<unsigned char> active(nodes.size());
        for(auto i:outputs){if(i>=nodes.size())throw std::invalid_argument("output");active[i]=1;}
        for(Id i=nodes.size();i-->0;)if(active[i]&&nodes[i].op!=Op::input&&nodes[i].op!=Op::constant)active[nodes[i].a]=active[nodes[i].b]=1;
        std::vector<Id> uses(nodes.size()),slots(nodes.size()),free;
        // One reference per operand occurrence, including a==b. Outputs pinned until end.
        for(auto i:outputs)++uses[i];
        for(Id i=0;i<nodes.size();++i)if(active[i]&&nodes[i].op!=Op::input&&nodes[i].op!=Op::constant){++uses[nodes[i].a];++uses[nodes[i].b];}
        auto acquire=[&](){if(free.empty())return stats_.slots++;auto s=free.back();free.pop_back();return s;};
        auto consume=[&](Id i){if(!uses[i])throw std::logic_error("liveness");if(--uses[i]==0)free.push_back(slots[i]);};
        for(Id i=0;i<nodes.size();++i)if(active[i]){
            const auto& n=nodes[i];Instruction p{};p.op=n.op;++stats_.reachable_nodes;
            if(n.op==Op::input){p.a=inputs_.size();inputs_.push_back(i);}
            else if(n.op==Op::constant)p.value=n.value;
            else{p.a=slots[n.a];p.b=slots[n.b];consume(n.a);consume(n.b);++stats_.arithmetic_ops;}
            // Evaluation computes into a separate temporary before overwriting dst,
            // so either dead operand slot is safe for immediate reuse.
            p.dst=slots[i]=acquire();code_.push_back(std::move(p));
        }
        for(auto i:outputs)outputs_.push_back(slots[i]);
    }
    const std::vector<Id>& inputs()const noexcept{return inputs_;}
    const PlanStats& stats()const noexcept{return stats_;}
    const std::vector<Instruction>& instructions()const noexcept{return code_;}
    const std::vector<Id>& output_slots()const noexcept{return outputs_;}
};
// A workspace is single-caller. No observable partial result after an exception.
class Workspace {
    Plan plan_;std::vector<Q> values_;
public:
    Workspace(const Builder& b,const std::vector<Id>& outputs):plan_(b,outputs),values_(plan_.stats().slots){}
    const Plan& plan()const noexcept{return plan_;}
    Result evaluate(const std::vector<Q>& input){
        if(input.size()!=plan_.inputs().size())throw std::invalid_argument("input count");
        Result result;
        for(const auto& n:plan_.instructions()){
            Q next;
            if(n.op==Op::input)next=dag66::canonical(input[n.a]);
            else if(n.op==Op::constant)next=n.value;
            else{next=dag66::apply(n.op,values_[n.a],values_[n.b]);++result.evaluated;}
            mpq_swap(values_[n.dst].get_mpq_t(),next.get_mpq_t());
        }
        result.outputs.reserve(plan_.output_slots().size());
        for(auto s:plan_.output_slots())result.outputs.push_back(values_[s]);
        return result;
    }
};
}
