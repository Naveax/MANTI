#include "cuda_contact.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
namespace manti::cuda58 {
namespace {
constexpr unsigned tile_size=128;
void check(cudaError_t e,const char* op){
    if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));
}
template<class T> class DeviceBuffer {
    T* p_=nullptr;
public:
    explicit DeviceBuffer(std::size_t n){check(cudaMalloc(reinterpret_cast<void**>(&p_),n*sizeof(T)),"cudaMalloc");}
    ~DeviceBuffer(){if(p_)cudaFree(p_);}
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    T* get()const noexcept{return p_;}
};
// One output per thread, shared coordinate tile, no atomics.
// Every thread participates in both barriers, including inactive tail lanes.
__global__ void exact_force_kernel(const Point* points,Point* out,std::size_t n,I r){
    __shared__ Point tile[tile_size];
    const auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    const bool active=i<n;Point own{};Point sum{};
    if(active)own=points[i];
    for(std::size_t base=0;base<n;base+=tile_size){
        const auto j=base+threadIdx.x;
        if(j<n)tile[threadIdx.x]=points[j];
        __syncthreads();
        const unsigned count=static_cast<unsigned>(n-base<tile_size?n-base:tile_size);
        if(active)for(unsigned k=0;k<count;++k)add(sum,contribution(own,tile[k],r));
        __syncthreads();
    }
    if(active)out[i]=sum;
}
}
bool gpu_available(){
    int n=0;auto e=cudaGetDeviceCount(&n);
    if(e==cudaErrorNoDevice||e==cudaErrorInsufficientDriver){cudaGetLastError();return false;}
    check(e,"cudaGetDeviceCount");return n>0;
}
std::vector<Point> gpu_force(const std::vector<Point>& points,I radius){
    validate(points,radius);
    if(points.empty())return {};
    if(!gpu_available())throw std::runtime_error("CUDA device unavailable");
    const auto blocks=(points.size()-1)/tile_size+1;
    int device=0;cudaDeviceProp prop{};
    check(cudaGetDevice(&device),"cudaGetDevice");
    check(cudaGetDeviceProperties(&prop,device),"cudaGetDeviceProperties");
    if(blocks>static_cast<std::size_t>(prop.maxGridSize[0])||tile_size>static_cast<unsigned>(prop.maxThreadsPerBlock))
        throw std::range_error("CUDA launch dimensions");
    const auto bytes=points.size()*sizeof(Point);
    DeviceBuffer<Point> input(points.size()),output(points.size());
    std::vector<Point> out(points.size());
    check(cudaMemcpy(input.get(),points.data(),bytes,cudaMemcpyHostToDevice),"upload");
    exact_force_kernel<<<static_cast<unsigned>(blocks),tile_size>>>(input.get(),output.get(),points.size(),radius);
    check(cudaGetLastError(),"kernel launch");
    check(cudaDeviceSynchronize(),"kernel execution");
    check(cudaMemcpy(out.data(),output.get(),bytes,cudaMemcpyDeviceToHost),"download");
    return out;
}
}
