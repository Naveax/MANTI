#include "partition.hpp"
#include "../../cuda/v58/cuda_contact.hpp"
#include <cuda_runtime.h>
#include <string>
namespace manti::hybrid65::detail {
namespace {
using cuda60::Entry;using cuda60::Cell;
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
__global__ void range_force(const Entry* e,const Cell* c,std::uint64_t cells,std::uint64_t begin,std::uint64_t count,I r,Point* f){
    auto i=static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count)f[i]=cuda60::force_at(e,c,cells,begin+i,r);
}
}
bool device_available(){return cuda58::gpu_available();}
std::vector<Point> gpu_range(const Grid& g,I r,std::size_t begin,std::size_t end){
    if(begin>end||end>g.entries.size())throw std::invalid_argument("device range");
    auto n=end-begin;if(!n)return {};
    int d=0;cudaDeviceProp p{};check(cudaGetDevice(&d),"device");check(cudaGetDeviceProperties(&p,d),"properties");
    auto blocks=(n-1)/block_size+1;
    if(blocks>static_cast<std::size_t>(p.maxGridSize[0])||block_size>static_cast<unsigned>(p.maxThreadsPerBlock))throw std::range_error("launch dimensions");
    Buffer<Entry> entries(g.entries.size());Buffer<Cell> cells(g.cells.size());Buffer<Point> out(n);
    check(cudaMemcpy(entries.get(),g.entries.data(),g.entries.size()*sizeof(Entry),cudaMemcpyHostToDevice),"entries upload");
    check(cudaMemcpy(cells.get(),g.cells.data(),g.cells.size()*sizeof(Cell),cudaMemcpyHostToDevice),"cells upload");
    range_force<<<static_cast<unsigned>(blocks),block_size>>>(entries.get(),cells.get(),g.cells.size(),begin,n,r,out.get());
    check(cudaGetLastError(),"range launch");check(cudaDeviceSynchronize(),"range execution");
    std::vector<Point> result(n);check(cudaMemcpy(result.data(),out.get(),n*sizeof(Point),cudaMemcpyDeviceToHost),"range download");return result;
}
}
