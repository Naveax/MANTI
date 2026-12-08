#pragma once
#include <cstdint>
#include <cstddef>
#include <climits>
#include <type_traits>
namespace manti::dag70 {
using I=std::int64_t;
enum class Code:unsigned {input,constant,add,sub,mul,div,unsupported};
struct Instruction {Code op;std::uint64_t a,b;I value;};
static_assert(std::is_trivially_copyable<Instruction>::value,"device instruction");
#if defined(__CUDACC__)
#define MANTI70_HD __host__ __device__
#else
#define MANTI70_HD
#endif
MANTI70_HD inline bool checked(Code op,I a,I b,I& out)noexcept{
    constexpr I lo=INT64_MIN,hi=INT64_MAX;
    switch(op){
    case Code::add:if((b>0&&a>hi-b)||(b<0&&a<lo-b))return false;out=a+b;return true;
    case Code::sub:if((b>0&&a<lo+b)||(b<0&&a>hi+b))return false;out=a-b;return true;
    case Code::mul:
        if(a>0?(b>0?a>hi/b:b<lo/a):a<0?(b>0?a<lo/b:b<0&&a<hi/b):false)return false;
        out=a*b;return true;
    case Code::div:if(!b||(a==lo&&b==-1)||a%b)return false;out=a/b;return true;
    default:return false;
    }
}
// Node-major scratch, each row owned by one thread. No cross-row reads.
MANTI70_HD inline bool evaluate_row(const Instruction* program,std::size_t nodes,const I* inputs,
    const std::uint64_t* outputs,std::size_t out_count,std::size_t rows,std::size_t row,
    I* scratch,I* result)noexcept{
    for(std::size_t i=0;i<nodes;++i){
        auto p=program[i];I value=0;
        if(p.op==Code::input)value=inputs[p.a*rows+row];
        else if(p.op==Code::constant)value=p.value;
        else if(!checked(p.op,scratch[p.a*rows+row],scratch[p.b*rows+row],value))return false;
        scratch[i*rows+row]=value;
    }
    for(std::size_t i=0;i<out_count;++i)result[i*rows+row]=scratch[outputs[i]*rows+row];
    return true;
}
#undef MANTI70_HD
}
