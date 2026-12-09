#pragma once
#include "../v94/parallel.hpp"
#include "../../dag/v90/rational.hpp"
#include "../../dag/v91/integer.hpp"
#include "../../dag/v97/workspace.hpp"
namespace manti::runtime104 {
using runtime94::Rows;using runtime94::Options;using runtime94::Candidate;
using dag66::Builder;using dag66::Id;using dag66::Q;
enum class Engine{rational,fixed,gmp};
struct Result{Rows outputs;unsigned workers=1;std::size_t input_rows_copied=0,intermediate_output_rows=0;};
// All row references remain borrowed only for the synchronous call.
// Each worker owns one engine and a disjoint range of output rows.
// No input slices, intermediate output batches, or concatenation.
template<class E> class Batch{
    Builder builder_;std::vector<Id> outputs_;Options options_;
    std::vector<std::unique_ptr<E>> engines_;
    void prepare(unsigned count){
        if(engines_.size()>=count)return;
        while(engines_.size()<count)engines_.push_back(std::make_unique<E>(builder_,outputs_));
    }
public:
    Batch(const Builder& b,const std::vector<Id>& out,Options o={}):builder_(b),outputs_(out),options_(o){
        runtime94::validate(o);
        // Validate graph at construction, even for an empty first batch.
        engines_.push_back(std::make_unique<E>(builder_,outputs_));
    }
    Result evaluate(const Rows& rows){
        Result r;r.workers=runtime94::workers_for(rows.size(),options_);
        try{
            prepare(r.workers);r.outputs.resize(rows.size());
            runtime94::parallel(r.workers,[&](unsigned k){
                auto lo=runtime94::boundary(rows.size(),k,r.workers),hi=runtime94::boundary(rows.size(),k+1,r.workers);
                engines_[k]->evaluate_into(rows,lo,hi,r.outputs);
            });
            return r;
        }catch(...){engines_.clear();throw;}
    }
};
inline Candidate candidate(const Builder& b,const std::vector<Id>& out,Engine engine,Options o){
    runtime94::validate(o);
    std::string name="v104/"+std::to_string(o.workers)+"/";
    switch(engine){
        case Engine::rational:return {name+"native_rational",[b,out,o](){auto p=std::make_shared<Batch<dag90::Batch>>(b,out,o);return [p](const Rows& r){return p->evaluate(r).outputs;};}};
        case Engine::fixed:return {name+"fixed_integer",[b,out,o](){auto p=std::make_shared<Batch<dag91::Batch>>(b,out,o);return [p](const Rows& r){return p->evaluate(r).outputs;};}};
        case Engine::gmp:return {name+"gmp_reuse",[b,out,o](){auto p=std::make_shared<Batch<dag97::Batch>>(b,out,o);return [p](const Rows& r){return p->evaluate(r).outputs;};}};
        default:throw std::invalid_argument("range engine");
    }
}
}
