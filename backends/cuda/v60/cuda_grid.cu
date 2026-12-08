#include "cuda_grid.hpp"
#include "../v58/cuda_contact.hpp"
#include <cuda_runtime.h>
#include <string>
namespace manti::cuda60 {
namespace {
constexpr unsigned block_size=128;
void check(cudaError_t e,const char* op){if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));}
template<class T> class Buffer {
    T* p_=nullptr;
public:
    explicit Buffer(std::size_t n){
        if(n>std::numeric_limits<std::size_t>::max()/sizeof(T))throw std::range_error("allocation");
        check(cudaMalloc(reinterpret_cast<void**>(&p_),n*sizeof(T)),"cudaMalloc");
    }
    ~Buffer(){if(p_)cudaFree(p_);}
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    T* get()const noexcept{return p_;}
};
__global__ void spatial_force(const Entry* entries,const Cell* cells,std::uint64_t cell_count,std::uint64_t n,I r,Point* out){
    auto i=static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)out[entries[i].id]=force_at(entries,cells,cell_count,i,r);
}
}
std::vector<Point> gpu_grid_force(const std::vector<Point>& points,I r){
    auto g=build_grid(points,r);if(points.empty())return {};
    if(!cuda58::gpu_available())throw std::runtime_error("CUDA device unavailable");
    int device=0;cudaDeviceProp prop{};check(cudaGetDevice(&device),"device");check(cudaGetDeviceProperties(&prop,device),"properties");
    const auto blocks=(points.size()-1)/block_size+1;
    if(blocks>static_cast<std::size_t>(prop.maxGridSize[0])||block_size>static_cast<unsigned>(prop.maxThreadsPerBlock))throw std::range_error("launch dimensions");
    Buffer<Entry> entries(g.entries.size());Buffer<Cell> cells(g.cells.size());Buffer<Point> forces(points.size());
    check(cudaMemcpy(entries.get(),g.entries.data(),g.entries.size()*sizeof(Entry),cudaMemcpyHostToDevice),"entry upload");
    check(cudaMemcpy(cells.get(),g.cells.data(),g.cells.size()*sizeof(Cell),cudaMemcpyHostToDevice),"cell upload");
    spatial_force<<<static_cast<unsigned>(blocks),block_size>>>(entries.get(),cells.get(),g.cells.size(),points.size(),r,forces.get());
    check(cudaGetLastError(),"grid launch");check(cudaDeviceSynchronize(),"grid execution");
    std::vector<Point> out(points.size());
    check(cudaMemcpy(out.data(),forces.get(),out.size()*sizeof(Point),cudaMemcpyDeviceToHost),"force download");return out;
}
}
