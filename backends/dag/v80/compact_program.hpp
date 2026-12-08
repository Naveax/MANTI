#pragma once
#include "../v70/native_program.hpp"
namespace manti::dag80 {
using dag70::I;using dag70::Code;
struct Instruction {Code op;std::uint64_t dst,a,b;I value;};
static_assert(std::is_trivially_copyable<Instruction>::value,"device instruction");
#if defined(__CUDACC__)
#define MANTI80_HD __host__ __device__
#else
#define MANTI80_HD
#endif
// Slots may alias operands; compute into a local temporary before overwriting.
MANTI80_HD inline bool evaluate_row(const Instruction* code,std::size_t nodes,const I* input,
    const std::uint64_t* outputs,std::size_t count,std::size_t rows,std::size_t row,I* scratch,I* result)noexcept{
    for(std::size_t i=0;i<nodes;++i){
        const auto p=code[i];I v=0;
        if(p.op==Code::input)v=input[p.a*rows+row];
        else if(p.op==Code::constant)v=p.value;
        else if(!dag70::checked(p.op,scratch[p.a*rows+row],scratch[p.b*rows+row],v))return false;
        scratch[p.dst*rows+row]=v;
    }
    for(std::size_t i=0;i<count;++i)result[i*rows+row]=scratch[outputs[i]*rows+row];
    return true;
}
#undef MANTI80_HD
}
