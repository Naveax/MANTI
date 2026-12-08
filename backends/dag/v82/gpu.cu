#include "batch.hpp"
#include "generated.hpp"
#include <cuda_runtime.h>
#include <string>
namespace manti::dag82::detail {
namespace {
void check(cudaError_t e,const char* op){if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));}
template<class T> class Buffer{
    T* p_=nullptr;
public:
    explicit Buffer(std::size_t n){if(n>std::numeric_limits<std::size_t>::max()/sizeof(T))throw std::range_error("allocation");if(n)check(cudaMalloc(reinterpret_cast<void**>(&p_),n*sizeof(T)),"cudaMalloc");}
    ~Buffer(){if(p_)cudaFree(p_);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    T* get()const noexcept{return p_;}
};
template<unsigned K> __global__ void execute(const I* input,std::size_t n,unsigned char* valid,I* output){
    auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n&&valid[i])valid[i]=generated82::Kernel<K>::run(input,n,i,output);
}
template<unsigned K> void launch(unsigned blocks,unsigned threads,const I* input,std::size_t n,unsigned char* valid,I* output){execute<K><<<blocks,threads>>>(input,n,valid,output);}
}
NativeResult gpu_chunk(unsigned id,std::size_t inputs,std::size_t outputs,const std::vector<I>& in,const std::vector<unsigned char>& flags){
    auto n=flags.size();if(!n||!outputs||inputs>std::numeric_limits<std::size_t>::max()/n||outputs>std::numeric_limits<std::size_t>::max()/n||in.size()!=n*inputs)throw std::invalid_argument("chunk shape");
    int device;cudaDeviceProp prop{};check(cudaGetDevice(&device),"device");check(cudaGetDeviceProperties(&prop,device),"properties");
    constexpr unsigned threads=128;auto blocks=(n-1)/threads+1;
    if(blocks>static_cast<std::size_t>(prop.maxGridSize[0])||threads>static_cast<unsigned>(prop.maxThreadsPerBlock))throw std::range_error("launch dimensions");
    NativeResult out;out.valid=flags;out.values.resize(n*outputs);
    Buffer<I> input(in.size()),result(out.values.size());Buffer<unsigned char> valid(n);
    if(!in.empty())check(cudaMemcpy(input.get(),in.data(),in.size()*sizeof(I),cudaMemcpyHostToDevice),"input");
    check(cudaMemcpy(valid.get(),flags.data(),n,cudaMemcpyHostToDevice),"flags");
    check(cudaMemset(result.get(),0,out.values.size()*sizeof(I)),"clear output");
    auto b=static_cast<unsigned>(blocks);
    switch(id){
    case 0:launch<0>(b,threads,input.get(),n,valid.get(),result.get());break;
    case 1:launch<1>(b,threads,input.get(),n,valid.get(),result.get());break;
    case 2:launch<2>(b,threads,input.get(),n,valid.get(),result.get());break;
    case 3:launch<3>(b,threads,input.get(),n,valid.get(),result.get());break;
    case 4:launch<4>(b,threads,input.get(),n,valid.get(),result.get());break;
    default:throw std::invalid_argument("kernel identity");
    }
    check(cudaGetLastError(),"launch");check(cudaDeviceSynchronize(),"execute");
    check(cudaMemcpy(out.valid.data(),valid.get(),n,cudaMemcpyDeviceToHost),"flags result");
    check(cudaMemcpy(out.values.data(),result.get(),out.values.size()*sizeof(I),cudaMemcpyDeviceToHost),"output");return out;
}
}
