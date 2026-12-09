#include "partition.hpp"
namespace manti::dag83 {
namespace {
bool arithmetic(Op op){return op!=Op::input&&op!=Op::constant;}
std::size_t add(std::size_t a,std::size_t b){if(a>std::numeric_limits<std::size_t>::max()-b)throw std::range_error("counter");return a+b;}
std::size_t mul(std::size_t a,std::size_t b){if(b&&a>std::numeric_limits<std::size_t>::max()/b)throw std::range_error("counter");return a*b;}
using Call=runtime75::Call<Rows,Rows>;
Call executor(const Region& r,Route route,const dag74::Options& o){
    if(!o.max_rows||!o.buffer_budget)throw std::invalid_argument("workspace options");
    switch(route){
    case Route::regional4:case Route::regional8:case Route::regional_avx2:case Route::regional_avx512:{
        auto m=route==Route::regional4?dag69::Mode::native4:route==Route::regional8?dag69::Mode::native8:route==Route::regional_avx2?dag69::Mode::avx2:dag69::Mode::avx512;
        if(dag69::resolved(m)!=m)throw std::runtime_error("requested ISA unavailable");
        auto e=std::make_shared<dag81::Batch>(r.graph,r.local_outputs);
        return [e,m](const Rows& rows){return e->evaluate(rows,m).outputs;};
    }
    case Route::compact_host:case Route::compact_cuda:{
        if(route==Route::compact_cuda&&!o.enable_gpu)throw std::invalid_argument("GPU not authorized");
        auto e=std::make_shared<dag80::PersistentBatch>(r.graph,r.local_outputs,dag80::Options{route==Route::compact_cuda?dag80::Mode::cuda:dag80::Mode::host_model,o.buffer_budget,o.max_rows});
        return [e](const Rows& rows){return e->evaluate(rows).outputs;};
    }
    default:break;
    }
    dag74::Route m;
    switch(route){
    case Route::gmp:m=dag74::Route::gmp;break;
    case Route::adaptive:m=dag74::Route::adaptive;break;
    case Route::native4:m=dag74::Route::native4;break;
    case Route::native8:m=dag74::Route::native8;break;
    case Route::avx2:m=dag74::Route::avx2;break;
    case Route::avx512:m=dag74::Route::avx512;break;
    default:throw std::invalid_argument("route");
    }
    auto e=std::shared_ptr<dag74::Session>(dag74::make_session(m,r.graph,r.local_outputs,o));
    return [e](const Rows& rows){return e->evaluate(rows);};
}
}
Plan partition(const Builder& b,const std::vector<Id>& outputs,std::size_t max_ops){
    if(!max_ops)throw std::invalid_argument("region size");
    dag66::Engine ref(b,outputs);Plan p;p.inputs=ref.inputs();p.outputs=outputs;
    auto& nodes=b.nodes();std::vector<unsigned char> active(nodes.size()),pinned(nodes.size());
    for(auto i:outputs)active[i]=pinned[i]=1;
    for(Id i=nodes.size();i-->0;)if(active[i]&&arithmetic(nodes[i].op))active[nodes[i].a]=active[nodes[i].b]=1;
    constexpr auto none=std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> owner(nodes.size(),none);
    std::vector<std::vector<Id>> members;
    for(Id i=0;i<nodes.size();++i)if(active[i]&&arithmetic(nodes[i].op)){
        if(members.empty()||members.back().size()==max_ops)members.emplace_back();
        owner[i]=members.size()-1;members.back().push_back(i);++p.arithmetic_ops;
    }
    std::vector<unsigned char> exported=pinned;
    for(Id i=0;i<nodes.size();++i)if(active[i]&&arithmetic(nodes[i].op)){
        for(auto a:{nodes[i].a,nodes[i].b})if(owner[a]!=none&&owner[a]!=owner[i])exported[a]=1;
    }
    for(auto i:outputs)if(nodes[i].op==Op::constant)p.constants.emplace(i,nodes[i].value);
    for(std::size_t k=0;k<members.size();++k){
        Region r;std::map<Id,Id> map;
        auto operand=[&](Id i){
            auto it=map.find(i);if(it!=map.end())return it->second;
            Id local;
            if(nodes[i].op==Op::constant)local=r.graph.constant(nodes[i].value);
            else{if(owner[i]!=none&&owner[i]>=k)throw std::logic_error("region order");
                local=r.graph.input();r.inputs.push_back(i);++p.consumers[i];}
            map.emplace(i,local);return local;
        };
        for(auto i:members[k]){
            auto& n=nodes[i];auto a=operand(n.a),b=operand(n.b);map.emplace(i,r.graph.binary(n.op,a,b));++r.operations;
            if(exported[i]){r.outputs.push_back(i);r.local_outputs.push_back(map.at(i));}
        }
        if(r.outputs.empty())throw std::logic_error("unreachable region");
        dag66::Engine check(r.graph,r.local_outputs);
        if(check.inputs().size()!=r.inputs.size())throw std::logic_error("region input contract");
        p.regions.push_back(std::move(r));
    }
    for(auto i:outputs)if(nodes[i].op!=Op::constant)++p.consumers[i];
    return p;
}
std::vector<Route> available(const dag74::Options& o){
    std::vector<Route> v{Route::gmp,Route::adaptive,Route::native4,Route::native8,Route::regional4,Route::regional8,Route::compact_host};
    if(dag69::avx2_available()){v.push_back(Route::avx2);v.push_back(Route::regional_avx2);}
    if(dag69::avx512_available()){v.push_back(Route::avx512);v.push_back(Route::regional_avx512);}
    if(o.enable_gpu&&dag80::gpu_available())v.push_back(Route::compact_cuda);
    return v;
}
Session::Session(Plan p,std::vector<Route> routes,dag74::Options o):plan_(std::move(p)){
    if(routes.size()!=plan_.regions.size())throw std::invalid_argument("route count");
    for(std::size_t i=0;i<routes.size();++i)executors_.push_back(executor(plan_.regions[i],routes[i],o));
}
Result Session::evaluate(const Rows& rows){
    auto remaining=plan_.consumers;std::map<Id,std::vector<Q>> live;
    Result result;result.stats.regions=plan_.regions.size();result.stats.arithmetic_ops=mul(plan_.arithmetic_ops,rows.size());
    for(auto& row:rows)if(row.size()!=plan_.inputs.size())throw std::invalid_argument("input count");
    for(std::size_t k=0;k<plan_.inputs.size();++k){auto& col=live[plan_.inputs[k]];col.reserve(rows.size());
        for(auto& row:rows)col.push_back(dag66::canonical(row[k]));}
    auto peak=[&](){result.stats.peak_live_values=std::max(result.stats.peak_live_values,mul(live.size(),rows.size()));};peak();
    auto consume=[&](Id i){auto it=remaining.find(i);if(it==remaining.end()||!it->second)throw std::logic_error("boundary lifetime");
        if(!--it->second)live.erase(i);};
    for(std::size_t k=0;k<plan_.regions.size();++k){
        auto& r=plan_.regions[k];Rows in(rows.size());
        for(auto& row:in)row.reserve(r.inputs.size());
        for(auto i:r.inputs){auto& col=live.at(i);for(std::size_t j=0;j<rows.size();++j)in[j].push_back(col[j]);}
        result.stats.boundary_values=add(result.stats.boundary_values,mul(r.inputs.size(),rows.size()));
        for(auto i:r.inputs)consume(i);
        auto out=executors_[k](in);
        if(out.size()!=rows.size())throw std::logic_error("region output rows");
        for(auto& row:out)if(row.size()!=r.outputs.size())throw std::logic_error("region output columns");
        for(std::size_t i=0;i<r.outputs.size();++i){auto inserted=live.emplace(r.outputs[i],std::vector<Q>{});
            if(!inserted.second)throw std::logic_error("duplicate boundary");
            auto& col=inserted.first->second;col.reserve(rows.size());for(auto& row:out)col.push_back(std::move(row[i]));}
        result.stats.boundary_values=add(result.stats.boundary_values,mul(r.outputs.size(),rows.size()));peak();
    }
    result.outputs.resize(rows.size());
    for(auto& row:result.outputs)row.reserve(plan_.outputs.size());
    for(auto i:plan_.outputs){auto c=plan_.constants.find(i);
        if(c!=plan_.constants.end()){for(auto& row:result.outputs)row.push_back(c->second);continue;}
        auto& col=live.at(i);for(std::size_t j=0;j<rows.size();++j)result.outputs[j].push_back(col[j]);consume(i);}
    if(!live.empty())throw std::logic_error("unconsumed boundary");
    return result;
}
Candidate candidate(std::string id,const Plan& plan,std::vector<Route> routes,dag74::Options o){
    if(id.empty())throw std::invalid_argument("candidate identity");
    auto p=std::make_shared<const Plan>(plan);
    return {std::move(id),[p,routes,o](){auto e=std::make_shared<Session>(*p,routes,o);return [e](const Rows& rows){return e->evaluate(rows).outputs;};}};
}
}
