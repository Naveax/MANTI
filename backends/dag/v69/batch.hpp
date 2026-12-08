#pragma once
#include "simd.hpp"
namespace manti::dag69 {
using dag66::Builder;using dag66::Id;using dag66::Node;
using Rows=std::vector<std::vector<Q>>;
struct Stats {Mode actual=Mode::gmp;std::size_t native_rows=0,gmp_rows=0,vector_ops=0;};
struct Result {Rows outputs;Stats stats;};
// Same graph across independent input rows, no incremental state. Exact GMP rerun per invalid lane.
class Batch {
    Builder source_;std::vector<Id> outputs_,inputs_;std::vector<unsigned char> active_;
    std::vector<I> constants_;std::vector<unsigned char> native_constants_;
public:
    Batch(const Builder& b,std::vector<Id> outputs):source_(b),outputs_(std::move(outputs)),active_(b.nodes().size()),constants_(active_.size()),native_constants_(active_.size()){
        dag66::Engine ref(b,outputs_);inputs_=ref.inputs();
        const auto& nodes=source_.nodes();for(auto i:outputs_)active_[i]=1;
        for(Id i=nodes.size();i-->0;)if(active_[i]){
            const auto& n=nodes[i];
            if(n.op==Op::constant)native_constants_[i]=native(n.value,constants_[i]);
            else if(n.op!=Op::input)active_[n.a]=active_[n.b]=1;
        }
    }
    const std::vector<Id>& inputs()const noexcept{return inputs_;}
    Result evaluate(const Rows& rows,Mode mode=Mode::gmp)const{
        for(const auto& row:rows)if(row.size()!=inputs_.size())throw std::invalid_argument("input count");
        Result result;result.outputs.resize(rows.size());result.stats.actual=resolved(mode);
        dag66::Engine fallback(source_,outputs_);
        auto gmp=[&](std::size_t i){fallback.reset(rows[i]);result.outputs[i]=fallback.outputs();++result.stats.gmp_rows;};
        if(mode==Mode::gmp){for(std::size_t i=0;i<rows.size();++i)gmp(i);return result;}
        const auto m=result.stats.actual;const unsigned w=width(m);const auto& nodes=source_.nodes();
        std::vector<Lanes> values(nodes.size());
        for(std::size_t base=0;base<rows.size();base+=w){
            auto count=static_cast<unsigned>(std::min<std::size_t>(w,rows.size()-base));unsigned valid=(1u<<count)-1,k=0;
            for(Id i=0;i<nodes.size()&&valid;++i)if(active_[i]){
                const auto& n=nodes[i];auto& v=values[i];
                if(n.op==Op::input){
                    v.fill(0);
                    for(unsigned lane=0;lane<count;++lane)if(valid&(1u<<lane)){
                        auto q=dag66::canonical(rows[base+lane][k]);if(!native(q,v[lane]))valid&=~(1u<<lane);
                    }++k;
                }else if(n.op==Op::constant){
                    if(!native_constants_[i]){valid=0;break;}v.fill(constants_[i]);
                }else{
                    auto mask=block(m,n.op,values[n.a],values[n.b],v);
                    valid&=mask.valid;result.stats.vector_ops+=mask.vectorized;
                }
            }
            for(unsigned lane=0;lane<count;++lane){
                if(!(valid&(1u<<lane))){gmp(base+lane);continue;}
                auto& out=result.outputs[base+lane];out.reserve(outputs_.size());
                for(auto i:outputs_)out.push_back(rational(values[i][lane]));++result.stats.native_rows;
            }
        }
        return result;
    }
};
}
