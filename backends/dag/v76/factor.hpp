#pragma once
#include "../v66/exact_dag.hpp"
#include <memory>
namespace manti::dag76 {
using dag66::Q;using dag66::Id;using dag66::Op;using dag66::Builder;using dag66::Edit;using dag66::Stats;
struct RewriteStats {std::size_t before=0,after=0,factors=0,horner=0;bool accepted=false;};
inline std::vector<unsigned char> reachable(const Builder& b,const std::vector<Id>& out){
    std::vector<unsigned char> r(b.nodes().size());for(auto i:out){if(i>=r.size())throw std::invalid_argument("output");r[i]=1;}
    for(Id i=r.size();i-->0;)if(r[i]){const auto& n=b.nodes()[i];if(n.op!=Op::input&&n.op!=Op::constant)r[n.a]=r[n.b]=1;}return r;
}
inline std::size_t ops(const Builder& b,const std::vector<Id>& out){
    auto r=reachable(b,out);std::size_t count=0;for(Id i=0;i<r.size();++i)if(r[i]&&b.nodes()[i].op!=Op::input&&b.nodes()[i].op!=Op::constant)++count;return count;
}
struct Options {bool factor=true,horner=true;unsigned max_degree=32;};
struct Export {Builder graph;std::vector<Id> outputs;};
class Optimized {
    std::unique_ptr<dag66::Engine> engine_;
    std::vector<Id> original_inputs_,mapped_inputs_;
    RewriteStats stats_;
public:
    Optimized(const Builder& source,const std::vector<Id>& outputs,Options o={},Export* exported=nullptr){
        if(!o.max_degree||o.max_degree>64)throw std::invalid_argument("degree budget");
        dag66::Engine original(source,outputs);original_inputs_=original.inputs();
        const auto& nodes=source.nodes();auto active=reachable(source,outputs);stats_.before=ops(source,outputs);
        Builder b;std::vector<Id> map(nodes.size());std::vector<std::size_t> uses(nodes.size());
        for(auto i:outputs)++uses[i];
        for(Id i=0;i<nodes.size();++i)if(active[i]&&nodes[i].op!=Op::input&&nodes[i].op!=Op::constant){++uses[nodes[i].a];++uses[nodes[i].b];}
        // Polynomial recognition is deliberately restricted to constant coefficients and one input.
        // No division or unknown leaf is removed. Dense degree is bounded.
        using Poly=std::map<unsigned,Q>;
        auto recognize=[&](Id root,Id variable)->std::pair<bool,Poly>{
            std::map<Id,Poly> cache;
            auto reach=reachable(source,{root});
            for(Id i=0;i<=root;++i)if(reach[i]){
                const auto& n=nodes[i];Poly p;
                if(i==variable)p[1]=1;
                else if(n.op==Op::constant){if(n.value!=0)p[0]=n.value;}
                else if(n.op==Op::add||n.op==Op::sub||n.op==Op::mul){
                    const auto& a=cache.at(n.a);const auto& c=cache.at(n.b);
                    if(n.op==Op::mul){for(auto& x:a)for(auto& y:c){if(x.first+y.first>o.max_degree)return {false,{}};p[x.first+y.first]+=x.second*y.second;}}
                    else {p=a;for(auto& y:c){if(n.op==Op::add)p[y.first]+=y.second;else p[y.first]-=y.second;}}
                }else return {false,{}};
                for(auto it=p.begin();it!=p.end();)if(it->second==0)it=p.erase(it);else ++it;
                cache.emplace(i,std::move(p));
            }return {true,std::move(cache.at(root))};
        };
        // Map topologically. Factor only single-consumer products, retaining all operand dependencies.
        for(Id i=0;i<nodes.size();++i)if(active[i]){
            const auto& n=nodes[i];
            if(n.op==Op::input){map[i]=b.input();continue;}
            if(n.op==Op::constant){map[i]=b.constant(n.value);continue;}
            bool factored=false;
            if(o.factor&&(n.op==Op::add||n.op==Op::sub)&&n.a!=n.b&&uses[n.a]==1&&uses[n.b]==1){
                auto a=nodes[n.a],c=nodes[n.b];
                if(a.op==Op::mul&&c.op==Op::mul){
                    for(auto x:{a.a,a.b})if(!factored&&(x==c.a||x==c.b)){
                        auto y=x==a.a?a.b:a.a,z=x==c.a?c.b:c.a;
                        map[i]=b.binary(Op::mul,map[x],b.binary(n.op,map[y],map[z]));factored=true;++stats_.factors;
                    }
                }
            }
            if(!factored)map[i]=b.binary(n.op,map[n.a],map[n.b]);
        }
        std::vector<Id> mapped;for(auto i:outputs)mapped.push_back(map[i]);
        // Try Horner only for a graph with exactly one reachable input. Keep original
        // transformed output if Horner does not reduce global reachable operation count.
        if(o.horner&&original_inputs_.size()==1){
            auto variable=original_inputs_.front();
            for(std::size_t i=0;i<outputs.size();++i){
                auto poly=recognize(outputs[i],variable);if(!poly.first||poly.second.empty())continue;
                auto degree=poly.second.rbegin()->first;if(degree<2)continue;
                auto candidate=b;auto value=candidate.constant(poly.second.rbegin()->second);
                for(unsigned k=degree;k-->0;){
                    value=candidate.binary(Op::mul,value,map[variable]);
                    auto it=poly.second.find(k);if(it!=poly.second.end())value=candidate.binary(Op::add,value,candidate.constant(it->second));
                }
                auto trial=mapped;trial[i]=value;
                if(ops(candidate,trial)<ops(b,mapped)){b=std::move(candidate);mapped=std::move(trial);++stats_.horner;}
            }
        }
        stats_.after=ops(b,mapped);
        dag66::Engine trial(b,mapped);
        // Keep original active input contract; reject any rewrite that removes an input.
        bool same_inputs=trial.inputs().size()==original_inputs_.size();
        for(std::size_t i=0;same_inputs&&i<original_inputs_.size();++i)same_inputs=trial.inputs()[i]==map[original_inputs_[i]];
        if(stats_.after<stats_.before&&same_inputs){
            if(exported){exported->graph=b;exported->outputs=mapped;}
            stats_.accepted=true;engine_=std::make_unique<dag66::Engine>(std::move(trial));for(auto i:original_inputs_)mapped_inputs_.push_back(map[i]);
        }else{if(exported){exported->graph=source;exported->outputs=outputs;}stats_.after=stats_.before;engine_=std::make_unique<dag66::Engine>(std::move(original));mapped_inputs_=original_inputs_;}
    }
    const std::vector<Id>& inputs()const noexcept{return original_inputs_;}
    RewriteStats rewrite_stats()const noexcept{return stats_;}
    Stats reset(const std::vector<Q>& v){return engine_->reset(v);}
    Stats update(const std::vector<Edit>& edits){
        std::vector<Edit> mapped;mapped.reserve(edits.size());
        for(const auto& e:edits){auto it=std::lower_bound(original_inputs_.begin(),original_inputs_.end(),e.input);
            if(it==original_inputs_.end()||*it!=e.input)throw std::invalid_argument("input edit");
            mapped.push_back({mapped_inputs_[it-original_inputs_.begin()],e.value});}
        return engine_->update(mapped);
    }
    std::vector<Q> outputs()const{return engine_->outputs();}
};
}
