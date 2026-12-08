#include "device_grid.hpp"
#include "../v58/cuda_contact.hpp"
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <string>
#include <utility>
namespace manti::cuda64 {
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


unsigned blocks(std::size_t n){return n?static_cast<unsigned>((n-1)/block_size+1):0;}
__global__ void build(const Point* p,Index* index,std::uint64_t n,I r){
    auto i=static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)index[i]={cuda60::key_of(p[i],r),i};
}
__global__ void scatter(Point* p,const Edit* e,std::uint64_t m){
    auto i=static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i<m)p[e[i].id]=e[i].point;
}
__global__ void mark_edits(const Point* p,const Index* index,std::uint64_t n,const Edit* e,std::uint64_t m,I r,unsigned* flags){
    auto i=static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=m)return;
    auto id=e[i].id;atomicExch(flags+id,1u);auto k=cuda60::key_of(p[id],r);
    for(int x=-1;x<=1;++x)for(int y=-1;y<=1;++y)for(int z=-1;z<=1;++z){
        Key key{k.x+x,k.y+y,k.z+z};auto a=lower(index,n,key),b=upper(index,n,key);
        for(auto j=a;j<b;++j)atomicExch(flags+index[j].id,1u);
    }
}
__global__ void calculate(const Point* p,const Index* index,std::uint64_t n,I r,const unsigned* flags,bool full,Point* f){
    auto i=static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n&&(full||flags[i]))f[i]=force(p,index,n,i,r);
}
}
struct DeviceGrid::Impl {
    Buffer<Point> points,forces;Buffer<Index> index;Buffer<Edit> edits;Buffer<unsigned> flags;
    std::size_t n=0;I radius=0;int device=-1;bool valid=false;Stats stats;
    void require()const{if(!valid)throw std::logic_error("reset required");int d=-1;check(cudaGetDevice(&d),"device");if(d!=device)throw std::logic_error("device changed");}
    void sort(){
        if(!n)return;
        build<<<blocks(n),block_size>>>(points.get(),index.get(),n,radius);check(cudaGetLastError(),"index build");
        auto first=thrust::device_pointer_cast(index.get());thrust::sort(first,first+n,Order{});
        check(cudaDeviceSynchronize(),"index sort");++stats.sorts;
    }
    void compute(bool full){
        if(!n)return;
        calculate<<<blocks(n),block_size>>>(points.get(),index.get(),n,radius,flags.get(),full,forces.get());
        check(cudaGetLastError(),"force launch");check(cudaDeviceSynchronize(),"force execution");
        if(full)++stats.full_steps;else ++stats.marked_steps;
    }
};
DeviceGrid::DeviceGrid()=default;DeviceGrid::~DeviceGrid()=default;
void DeviceGrid::reset(const std::vector<Point>& p,I r){
    cuda58::validate(p,r);if(!cuda58::gpu_available())throw std::runtime_error("CUDA device unavailable");
    auto next=std::make_unique<Impl>();check(cudaGetDevice(&next->device),"device");cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,next->device),"properties");
    auto n=p.size();if((n&&(n-1)/block_size+1>static_cast<std::size_t>(prop.maxGridSize[0]))||block_size>static_cast<unsigned>(prop.maxThreadsPerBlock)||
        n>static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()))throw std::range_error("launch dimensions");
    next->n=n;next->radius=r;next->points.reserve(n);next->forces.reserve(n);next->index.reserve(n);next->flags.reserve(n);
    if(n)check(cudaMemcpy(next->points.get(),p.data(),n*sizeof(Point),cudaMemcpyHostToDevice),"reset upload");
    next->sort();next->compute(true);next->stats.last_upload_bytes=n*sizeof(Point);next->valid=true;impl_=std::move(next);
}
void DeviceGrid::update(const std::vector<Edit>& changes,bool full){
    if(!impl_)throw std::logic_error("reset required");auto& s=*impl_;s.require();
    auto edits=cuda59::validated_edits(s.n,changes);
    if(edits.empty()){s.stats.last_upload_bytes=0;return;}
    try{
        s.edits.reserve(edits.size());auto bytes=edits.size()*sizeof(Edit);
        check(cudaMemcpy(s.edits.get(),edits.data(),bytes,cudaMemcpyHostToDevice),"edit upload");
        if(!full){
            check(cudaMemset(s.flags.get(),0,s.n*sizeof(unsigned)),"clear flags");
            mark_edits<<<blocks(edits.size()),block_size>>>(s.points.get(),s.index.get(),s.n,s.edits.get(),edits.size(),s.radius,s.flags.get());
            check(cudaGetLastError(),"old mark");
        }
        scatter<<<blocks(edits.size()),block_size>>>(s.points.get(),s.edits.get(),edits.size());check(cudaGetLastError(),"scatter");
        s.sort();
        if(!full){
            mark_edits<<<blocks(edits.size()),block_size>>>(s.points.get(),s.index.get(),s.n,s.edits.get(),edits.size(),s.radius,s.flags.get());
            check(cudaGetLastError(),"new mark");
        }
        s.compute(full);s.stats.last_upload_bytes=bytes;
    }catch(...){s.valid=false;throw;}
}
std::vector<Point> DeviceGrid::download(){
    if(!impl_)throw std::logic_error("reset required");auto& s=*impl_;s.require();
    std::vector<Point> out(s.n);auto bytes=s.n*sizeof(Point);
    try{if(bytes)check(cudaMemcpy(out.data(),s.forces.get(),bytes,cudaMemcpyDeviceToHost),"download");}
    catch(...){s.valid=false;throw;}s.stats.last_download_bytes=bytes;return out;
}
Stats DeviceGrid::stats()const{
    if(!impl_)throw std::logic_error("reset required");auto& s=*impl_;s.require();auto v=s.stats;
    v.buffer_capacity_bytes=s.points.bytes()+s.forces.bytes()+s.index.bytes()+s.flags.bytes()+s.edits.bytes();return v;
}
}
