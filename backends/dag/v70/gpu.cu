#include "batch.hpp"
#include "../../cuda/v58/cuda_contact.hpp"
#include <cuda_runtime.h>
#include <string>
namespace manti::dag70::detail {
namespace {
void check(cudaError_t e,const char* op){if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));}
template<class T> class Buffer{
    T* ptr_=nullptr;
public:
    explicit Buffer(std::size_t n){if(n){if(n>std::numeric_limits<std::size_t>::max()/sizeof(T))throw std::range_error("allocation");check(cudaMalloc(reinterpret_cast<void**>(&ptr_),n*sizeof(T)),"allocate");}}
    ~Buffer(){if(ptr_)cudaFree(ptr_);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    T* get()const noexcept{return ptr_;}
    void upload(const std::vector<T>& v){if(!v.empty())check(cudaMemcpy(ptr_,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice),"upload");}
    void download(std::vector<T>& v){if(!v.empty())check(cudaMemcpy(v.data(),ptr_,v.size()*sizeof(T),cudaMemcpyDeviceToHost),"download");}
};
__global__ void execute(const Instruction* p,std::size_t nodes,const I* input,const std::uint64_t* outputs,std::size_t count,
    std::size_t rows,unsigned char* valid,I* scratch,I* result){
    auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<rows&&valid[i])valid[i]=evaluate_row(p,nodes,input,outputs,count,rows,i,scratch,result);
}
}
bool device_available(){return cuda58::gpu_available();}
NativeResult gpu_chunk(const Program& p,const std::vector<I>& input,const std::vector<unsigned char>& flags){
    auto n=flags.size();NativeResult result;result.valid=flags;result.values.resize(n*p.outputs.size());
    if(!n)return result;
    int d=0;cudaDeviceProp prop{};check(cudaGetDevice(&d),"device");check(cudaGetDeviceProperties(&prop,d),"properties");
    constexpr unsigned block=128;auto blocks=(n-1)/block+1;
    if(blocks>static_cast<std::size_t>(prop.maxGridSize[0])||block>static_cast<unsigned>(prop.maxThreadsPerBlock))throw std::range_error("launch dimensions");
    Buffer<Instruction> program(p.code.size());Buffer<std::uint64_t> outputs(p.outputs.size());
    Buffer<I> values(input.size()),scratch(n*p.code.size()),out(result.values.size());Buffer<unsigned char> valid(n);
    program.upload(p.code);outputs.upload(p.outputs);values.upload(input);valid.upload(flags);
    check(cudaMemset(out.get(),0,result.values.size()*sizeof(I)),"initialize output");
    execute<<<static_cast<unsigned>(blocks),block>>>(program.get(),p.code.size(),values.get(),outputs.get(),p.outputs.size(),n,valid.get(),scratch.get(),out.get());
    check(cudaGetLastError(),"launch");check(cudaDeviceSynchronize(),"execute");
    valid.download(result.valid);out.download(result.values);return result;
}
}
