#include "persistent.hpp"
#include <cuda_runtime.h>
#include <string>
#include <utility>
namespace manti::dag73::detail {
namespace {
using dag70::Instruction;
void check(cudaError_t e,const char* op){if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));}
template<class T> class Buffer {
    T* p_=nullptr;std::size_t capacity_=0;int device_=-1;
    void release() noexcept {
        if(!p_)return;
        int old=-1;if(cudaGetDevice(&old)!=cudaSuccess)return;
        if(old!=device_&&cudaSetDevice(device_)!=cudaSuccess)return;
        cudaFree(p_);if(old!=device_)cudaSetDevice(old);
    }
public:
    Buffer()=default;
    ~Buffer(){release();}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    void reserve(std::size_t n){
        if(n<=capacity_)return;
        if(n>std::numeric_limits<std::size_t>::max()/sizeof(T))throw std::range_error("allocation size");
        Buffer next;check(cudaGetDevice(&next.device_),"buffer device");
        check(cudaMalloc(reinterpret_cast<void**>(&next.p_),n*sizeof(T)),"cudaMalloc");next.capacity_=n;
        std::swap(p_,next.p_);std::swap(capacity_,next.capacity_);std::swap(device_,next.device_);
    }
    T* get()const noexcept{return p_;}
    std::size_t bytes()const noexcept{return capacity_*sizeof(T);}
};



template<class T> void upload(Buffer<T>& b,const std::vector<T>& v){if(!v.empty())check(cudaMemcpy(b.get(),v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice),"upload");}
template<class T> void download(Buffer<T>& b,std::vector<T>& v){if(!v.empty())check(cudaMemcpy(v.data(),b.get(),v.size()*sizeof(T),cudaMemcpyDeviceToHost),"download");}
__global__ void execute(const Instruction* p,std::size_t nodes,const I* in,const std::uint64_t* outputs,std::size_t count,std::size_t n,unsigned char* valid,I* scratch,I* out){
    auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n&&valid[i])valid[i]=dag70::evaluate_row(p,nodes,in,outputs,count,n,i,scratch,out);
}
class GPU final:public Workspace{
    Buffer<Instruction> program_;Buffer<std::uint64_t> outputs_;
    Buffer<I> input_,scratch_,result_;Buffer<unsigned char> valid_;
    std::size_t capacity_;int device_=-1;cudaDeviceProp prop_{};
public:
    GPU(const Program& p,std::size_t capacity):capacity_(capacity){
        check(cudaGetDevice(&device_),"device");check(cudaGetDeviceProperties(&prop_,device_),"properties");
        constexpr unsigned block=128;
        if((capacity-1)/block+1>static_cast<std::size_t>(prop_.maxGridSize[0])||block>static_cast<unsigned>(prop_.maxThreadsPerBlock))throw std::range_error("launch dimensions");
        // Capacity products already bounded by constructor payload validation.
        program_.reserve(p.code.size());outputs_.reserve(p.outputs.size());
        input_.reserve(capacity*p.inputs);scratch_.reserve(capacity*p.code.size());result_.reserve(capacity*p.outputs.size());valid_.reserve(capacity);
        upload(program_,p.code);upload(outputs_,p.outputs);
    }
    dag70::detail::NativeResult run(const Program& p,const std::vector<I>& in,const std::vector<unsigned char>& flags)override{
        int d=-1;check(cudaGetDevice(&d),"device");if(d!=device_)throw std::logic_error("CUDA device changed");
        auto n=flags.size();if(!n||n>capacity_)throw std::invalid_argument("chunk size");
        dag70::detail::NativeResult out;out.valid=flags;out.values.resize(n*p.outputs.size());
        upload(input_,in);upload(valid_,flags);check(cudaMemset(result_.get(),0,out.values.size()*sizeof(I)),"clear result");
        constexpr unsigned block=128;
        execute<<<static_cast<unsigned>((n-1)/block+1),block>>>(program_.get(),p.code.size(),input_.get(),outputs_.get(),p.outputs.size(),n,valid_.get(),scratch_.get(),result_.get());
        check(cudaGetLastError(),"launch");check(cudaDeviceSynchronize(),"execute");
        download(valid_,out.valid);download(result_,out.values);return out;
    }
};
}
std::unique_ptr<Workspace> make_gpu(const Program& p,std::size_t capacity){return std::make_unique<GPU>(p,capacity);}
}
