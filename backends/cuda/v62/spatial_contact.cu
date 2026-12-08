#include "spatial_contact.hpp"
#include "../v58/cuda_contact.hpp"
#include <cuda_runtime.h>
#include <string>
namespace manti::cuda62 {
namespace {
constexpr unsigned block_size=128;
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

template<class T> void upload(Buffer<T>& b,const std::vector<T>& v){
    b.reserve(v.size());if(!v.empty())check(cudaMemcpy(b.get(),v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice),"upload");
}
__global__ void compute_tasks(const Entry* e,const Cell* c,std::uint64_t cells,const std::uint64_t* tasks,std::uint64_t n,I r,Point* f){
    auto i=static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n){auto j=tasks[i];f[e[j].id]=cuda60::force_at(e,c,cells,j,r);}
}
}
struct SpatialContact::Impl {
    Buffer<Entry> entries;Buffer<Cell> cells;Buffer<std::uint64_t> tasks;Buffer<Point> forces;
    std::vector<Point> positions;Grid grid;I radius=0;int device=-1;bool valid=false;
    DeviceStats stats;
    void require()const{if(!valid)throw std::logic_error("reset required");int d=-1;check(cudaGetDevice(&d),"device");if(d!=device)throw std::logic_error("device changed");}
    void run(const Grid& g,const std::vector<std::uint64_t>& work){
        upload(entries,g.entries);upload(cells,g.cells);upload(tasks,work);
        stats.last_upload_bytes=g.entries.size()*sizeof(Entry)+g.cells.size()*sizeof(Cell)+work.size()*sizeof(std::uint64_t);
        stats.recomputed=work.size();
        if(work.empty())return;
        compute_tasks<<<static_cast<unsigned>((work.size()-1)/block_size+1),block_size>>>(entries.get(),cells.get(),g.cells.size(),tasks.get(),work.size(),radius,forces.get());
        check(cudaGetLastError(),"spatial launch");check(cudaDeviceSynchronize(),"spatial execution");++stats.kernels;
    }
};
SpatialContact::SpatialContact()=default;SpatialContact::~SpatialContact()=default;
void SpatialContact::reset(const std::vector<Point>& points,I r){
    auto grid=cuda60::build_grid(points,r);
    if(!cuda58::gpu_available())throw std::runtime_error("CUDA device unavailable");
    auto next=std::make_unique<Impl>();check(cudaGetDevice(&next->device),"device");
    cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,next->device),"device properties");
    auto n=points.size();if((n&&(n-1)/block_size+1>static_cast<std::size_t>(prop.maxGridSize[0]))||block_size>static_cast<unsigned>(prop.maxThreadsPerBlock))throw std::range_error("launch dimensions");
    next->radius=r;next->positions=points;next->grid=std::move(grid);next->forces.reserve(n);
    std::vector<std::uint64_t> work(n);for(std::size_t i=0;i<n;++i)work[i]=i;
    next->run(next->grid,work);next->valid=true;impl_=std::move(next);
}
void SpatialContact::update(const std::vector<Edit>& changes,bool full){
    if(!impl_)throw std::logic_error("reset required");auto& s=*impl_;s.require();
    auto p=make_plan(s.positions,s.grid,s.radius,changes,full);
    if(!p.moved){s.stats.moved=0;s.stats.recomputed=0;s.stats.last_upload_bytes=0;return;}
    try{s.run(p.grid,p.tasks);s.positions=std::move(p.positions);s.grid=std::move(p.grid);s.stats.moved=p.moved;}
    catch(...){s.valid=false;throw;}
}
std::vector<Point> SpatialContact::download(){
    if(!impl_)throw std::logic_error("reset required");auto& s=*impl_;s.require();
    std::vector<Point> out(s.positions.size());auto bytes=out.size()*sizeof(Point);
    try{if(bytes)check(cudaMemcpy(out.data(),s.forces.get(),bytes,cudaMemcpyDeviceToHost),"download");}
    catch(...){s.valid=false;throw;}s.stats.last_download_bytes=bytes;return out;
}
DeviceStats SpatialContact::stats()const{
    if(!impl_)throw std::logic_error("reset required");const auto& s=*impl_;s.require();
    auto out=s.stats;out.device_capacity_bytes=s.entries.bytes()+s.cells.bytes()+s.tasks.bytes()+s.forces.bytes();return out;
}
}
