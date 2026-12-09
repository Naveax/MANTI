#include "batch.hpp"
#include "generated.hpp"
#include "../v87/launch_policy.hpp"
#include <cuda_runtime.h>
#include <string>
namespace manti::dag86::detail {
namespace {
void check(cudaError_t e,const char* op){if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));}
template<class T> class Buffer{
    T* p_=nullptr;int device_=-1;
public:
    explicit Buffer(std::size_t n){if(n>std::numeric_limits<std::size_t>::max()/sizeof(T))throw std::range_error("allocation");check(cudaGetDevice(&device_),"allocation device");if(n)check(cudaMalloc(reinterpret_cast<void**>(&p_),n*sizeof(T)),"cudaMalloc");}
    ~Buffer(){if(!p_)return;int old=-1;if(cudaGetDevice(&old)!=cudaSuccess)return;if(old!=device_&&cudaSetDevice(device_)!=cudaSuccess)return;cudaFree(p_);if(old!=device_)cudaSetDevice(old);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    T* get()const noexcept{return p_;}
};
template<unsigned K> __global__ void execute(const I* input,std::size_t n,unsigned char* valid,I* output){
    auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n&&valid[i])valid[i]=generated82::Kernel<K>::run(input,n,i,output);
}
template<unsigned K> void launch(unsigned blocks,unsigned threads,const I* input,std::size_t n,unsigned char* valid,I* output){execute<K><<<blocks,threads>>>(input,n,valid,output);}
template<unsigned K> unsigned occupancy(){
 int min_grid=0,block=0;
 if(cudaOccupancyMaxPotentialBlockSize(&min_grid,&block,execute<K>,0,0)!=cudaSuccess)return 0;
 return block>0?static_cast<unsigned>(block):0;
}
unsigned suggested(unsigned id){
 switch(id){case 0:return occupancy<0>();case 1:return occupancy<1>();case 2:return occupancy<2>();case 3:return occupancy<3>();case 4:return occupancy<4>();default:throw std::invalid_argument("kernel identity");}
}
}
class GPU final:public Workspace {
 unsigned id_;std::size_t inputs_,outputs_,capacity_;int device_=-1;cudaDeviceProp prop_{};unsigned threads_=128;
 Buffer<I> input_,result_;Buffer<unsigned char> valid_;
public:
 GPU(unsigned id,std::size_t inputs,std::size_t outputs,std::size_t cap,unsigned requested):id_(id),inputs_(inputs),outputs_(outputs),capacity_(cap),input_(cap*inputs),result_(cap*outputs),valid_(cap){
  check(cudaGetDevice(&device_),"device");check(cudaGetDeviceProperties(&prop_,device_),"properties");
  threads_=dag87::select(requested,requested?0:suggested(id),{static_cast<unsigned>(prop_.warpSize),static_cast<unsigned>(prop_.maxThreadsPerBlock),static_cast<std::size_t>(prop_.maxGridSize[0])},cap);
 }
 unsigned block_threads()const noexcept override{return threads_;}
 NativeResult run(const std::vector<I>& in,const std::vector<unsigned char>& flags) override {
    int d=-1;check(cudaGetDevice(&d),"device");if(d!=device_)throw std::logic_error("device changed");
    auto n=flags.size();if(!n||n>capacity_||in.size()!=n*inputs_)throw std::invalid_argument("chunk shape");
    const unsigned threads=threads_;auto b=static_cast<unsigned>((n-1)/threads+1);
    NativeResult out;out.valid=flags;out.values.resize(n*outputs_);
    if(!in.empty())check(cudaMemcpy(input_.get(),in.data(),in.size()*sizeof(I),cudaMemcpyHostToDevice),"input");
    check(cudaMemcpy(valid_.get(),flags.data(),n,cudaMemcpyHostToDevice),"flags");
    check(cudaMemset(result_.get(),0,out.values.size()*sizeof(I)),"clear output");
    switch(id_){
    case 0:launch<0>(b,threads,input_.get(),n,valid_.get(),result_.get());break;
    case 1:launch<1>(b,threads,input_.get(),n,valid_.get(),result_.get());break;
    case 2:launch<2>(b,threads,input_.get(),n,valid_.get(),result_.get());break;
    case 3:launch<3>(b,threads,input_.get(),n,valid_.get(),result_.get());break;
    case 4:launch<4>(b,threads,input_.get(),n,valid_.get(),result_.get());break;
    default:throw std::invalid_argument("kernel identity");
    }
    check(cudaGetLastError(),"launch");check(cudaDeviceSynchronize(),"execute");
    check(cudaMemcpy(out.valid.data(),valid_.get(),n,cudaMemcpyDeviceToHost),"flags result");
    check(cudaMemcpy(out.values.data(),result_.get(),out.values.size()*sizeof(I),cudaMemcpyDeviceToHost),"output");return out;
 }
};
std::unique_ptr<Workspace> make_gpu(unsigned id,std::size_t inputs,std::size_t outputs,std::size_t capacity,unsigned threads){return std::make_unique<GPU>(id,inputs,outputs,capacity,threads);}
}
