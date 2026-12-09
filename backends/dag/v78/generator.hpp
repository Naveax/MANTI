#pragma once
#include "kernel_support.hpp"
#include <sstream>
namespace manti::dag78 {
struct Limits {std::size_t max_nodes=512,max_constant_chars=4096,max_source_bytes=1024u*1024u;};
struct Generated {std::string source;std::size_t nodes=0,operations=0,inputs=0;bool native_constants=true;};
inline Generated generate(const Builder& graph,const std::vector<Id>& outputs,unsigned kernel_id,Limits limits={}){
    const auto& nodes=graph.nodes();
    if(outputs.empty()||!limits.max_nodes||!limits.max_constant_chars||!limits.max_source_bytes)throw std::invalid_argument("generation limits");
    // Bound source graph as well as emitted output count before allocating compiler scratch.
    if(nodes.size()>limits.max_nodes||outputs.size()>limits.max_nodes)throw std::range_error("graph budget");
    std::vector<unsigned char> active(nodes.size());for(auto i:outputs){if(i>=nodes.size())throw std::invalid_argument("output");active[i]=1;}
    for(Id i=nodes.size();i-->0;)if(active[i]&&nodes[i].op!=Op::input&&nodes[i].op!=Op::constant)active[nodes[i].a]=active[nodes[i].b]=1;
    Generated g;std::vector<std::string> literals(nodes.size());std::vector<I> integers(nodes.size());
    for(Id i=0;i<nodes.size();++i)if(active[i]){
        ++g.nodes;const auto& n=nodes[i];
        if(n.op==Op::input)++g.inputs;
        else if(n.op==Op::constant){
            // Check estimated decimal length before materializing large literal strings.
            auto num=mpq_numref(n.value.get_mpq_t()),den=mpq_denref(n.value.get_mpq_t());
            if(mpz_sizeinbase(num,10)>limits.max_constant_chars||mpz_sizeinbase(den,10)>limits.max_constant_chars)throw std::range_error("constant budget");
            literals[i]=n.value.get_str(10);if(literals[i].size()>limits.max_constant_chars)throw std::range_error("constant budget");
            if(literals[i].find_first_not_of("-/0123456789")!=std::string::npos)throw std::logic_error("constant literal");
            if(!native(n.value,integers[i]))g.native_constants=false;
        }else ++g.operations;
    }
    auto op=[](Op x){switch(x){case Op::add:return "add";case Op::sub:return "sub";case Op::mul:return "mul";case Op::div:return "div";default:throw std::logic_error("op");}};
    auto var=[](Id i){return "v"+std::to_string(i);};
    std::ostringstream s;
    s<<"#include \"kernel_support.hpp\"\nnamespace manti::generated78::k"<<kernel_id<<" {\nusing namespace manti::dag78;\n";
    s<<"inline constexpr std::size_t input_count="<<g.inputs<<";\n";
    s<<"inline Row exact(const Row& in){\nif(in.size()!=input_count)throw std::invalid_argument(\"input count\");\n";
    std::size_t input=0;
    for(Id i=0;i<nodes.size();++i)if(active[i]){
        const auto& n=nodes[i];auto v=var(i);
        if(n.op==Op::input)s<<"Q "<<v<<"=dag66::canonical(in["<<input++<<"]);\n";
        else if(n.op==Op::constant)s<<"static const Q "<<v<<"=dag66::canonical(Q(\""<<literals[i]<<"\",10));\n";
        else{
            if(n.op==Op::div)s<<"if("<<var(n.b)<<"==0)throw std::domain_error(\"division by zero\");\n";
            const char* sym=n.op==Op::add?"+":n.op==Op::sub?"-":n.op==Op::mul?"*":"/";
            s<<"Q "<<v<<"="<<var(n.a)<<sym<<var(n.b)<<";\n";
        }
    }
    s<<"return Row{";for(std::size_t k=0;k<outputs.size();++k){if(k)s<<',';s<<var(outputs[k]);}s<<"};\n}\n";
    s<<"inline bool try_native(const Row& in,Row& out){\nif(in.size()!=input_count)throw std::invalid_argument(\"input count\");\n";
    if(!g.native_constants)s<<"(void)out;return false;\n";
    else{
        input=0;
        for(Id i=0;i<nodes.size();++i)if(active[i]){
            const auto& n=nodes[i];auto v=var(i);
            if(n.op==Op::input)s<<"I "<<v<<"=0;if(!native(in["<<input++<<"],"<<v<<"))return false;\n";
            else if(n.op==Op::constant){s<<"constexpr I "<<v<<"=";if(integers[i]==INT64_MIN)s<<"INT64_MIN";else s<<integers[i]<<"LL";s<<";\n";}
            else s<<"I "<<v<<"=0;if(!dag70::checked(dag70::Code::"<<op(n.op)<<','<<var(n.a)<<','<<var(n.b)<<','<<v<<"))return false;\n";
        }
        s<<"Row result{";for(std::size_t k=0;k<outputs.size();++k){if(k)s<<',';s<<"rational("<<var(outputs[k])<<")";}s<<"};out.swap(result);return true;\n";
    }
    s<<"}\ninline Row evaluate(const Row& in){Row out;if(try_native(in,out))return out;return exact(in);}\n}\n";
    g.source=s.str();if(g.source.size()>limits.max_source_bytes)throw std::range_error("source budget");return g;
}
}
