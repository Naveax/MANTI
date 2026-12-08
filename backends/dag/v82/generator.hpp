#pragma once
#include "../v69/simd.hpp"
#include "../v66/exact_dag.hpp"
#include <sstream>
namespace manti::dag82 {
using dag66::Builder;using dag66::Id;using dag66::Op;using dag69::I;
struct Limits {std::size_t max_nodes=512,max_source_bytes=1024u*1024u;};
struct Generated {std::string source;std::size_t inputs=0,outputs=0,nodes=0,operations=0;bool native_constants=true;};
inline Generated generate(const Builder& b,const std::vector<Id>& outputs,unsigned id,Limits limits={}){
    const auto& nodes=b.nodes();
    if(outputs.empty()||!limits.max_nodes||!limits.max_source_bytes)throw std::invalid_argument("generation limits");
    if(nodes.size()>limits.max_nodes||outputs.size()>limits.max_nodes)throw std::range_error("graph budget");
    std::vector<unsigned char> active(nodes.size());
    for(auto i:outputs){if(i>=nodes.size())throw std::invalid_argument("output");active[i]=1;}
    for(Id i=nodes.size();i-->0;)if(active[i]&&nodes[i].op!=Op::input&&nodes[i].op!=Op::constant)active[nodes[i].a]=active[nodes[i].b]=1;
    Generated g;g.outputs=outputs.size();std::vector<I> constants(nodes.size());
    for(Id i=0;i<nodes.size();++i)if(active[i]){
        ++g.nodes;auto& n=nodes[i];
        if(n.op==Op::input)++g.inputs;
        else if(n.op==Op::constant){if(!dag69::native(n.value,constants[i]))g.native_constants=false;}
        else ++g.operations;
    }
    auto opcode=[](Op op){switch(op){case Op::add:return "add";case Op::sub:return "sub";case Op::mul:return "mul";case Op::div:return "div";default:throw std::logic_error("op");}};
    auto var=[](Id i){return "v"+std::to_string(i);};
    std::ostringstream s;
    s<<"template<> struct Kernel<"<<id<<"> {\n"
     <<"static constexpr std::size_t inputs="<<g.inputs<<", outputs="<<g.outputs<<";\n"
     <<"static constexpr bool native_constants="<<(g.native_constants?"true":"false")<<";\n"
     <<"MANTI82_HD static bool run(const I* in,std::size_t rows,std::size_t row,I* out) noexcept {\n";
    if(!g.native_constants)s<<"(void)in;(void)rows;(void)row;(void)out;return false;\n";
    else{
        std::size_t k=0;
        for(Id i=0;i<nodes.size();++i)if(active[i]){
            auto& n=nodes[i];auto v=var(i);
            if(n.op==Op::input)s<<"const I "<<v<<"=in["<<k++<<"*rows+row];\n";
            else if(n.op==Op::constant){s<<"constexpr I "<<v<<"=";if(constants[i]==INT64_MIN)s<<"INT64_MIN";else s<<constants[i]<<"LL";s<<";\n";}
            else s<<"I "<<v<<"=0;if(!dag70::checked(dag70::Code::"<<opcode(n.op)<<','<<var(n.a)<<','<<var(n.b)<<','<<v<<"))return false;\n";
        }
        for(std::size_t i=0;i<outputs.size();++i)s<<"out["<<i<<"*rows+row]="<<var(outputs[i])<<";\n";
        s<<"return true;\n";
    }
    s<<"}\n};\n";g.source=s.str();
    if(g.source.size()>limits.max_source_bytes)throw std::range_error("source budget");
    return g;
}
}
