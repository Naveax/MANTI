#include "resident_contact.hpp"
#include "../v58/cuda_contact.hpp"
#include <cuda_runtime.h>
#include <string>
#include <utility>
namespace manti::cuda59 {
namespace {
constexpr unsigned tile_size=128;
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
__global__ void scatter(Point* points,const Edit* edits,std::size_t n){
    auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)points[edits[i].id]=edits[i].point;
}
__global__ void resident_force(const Point* points,Point* out,std::size_t n,I r){
    __shared__ Point tile[tile_size];
    auto i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    bool active=i<n;Point own{},sum{};
    if(active)own=points[i];
    for(std::size_t base=0;base<n;base+=tile_size){
        auto j=base+threadIdx.x;if(j<n)tile[threadIdx.x]=points[j];
        __syncthreads();
        unsigned count=static_cast<unsigned>(n-base<tile_size?n-base:tile_size);
        if(active)for(unsigned k=0;k<count;++k)cuda58::add(sum,cuda58::contribution(own,tile[k],r));
        __syncthreads();
    }
    if(active)out[i]=sum;
}
unsigned blocks(std::size_t n){return n?static_cast<unsigned>((n-1)/tile_size+1):0;}
}
struct ResidentContact::Impl {
    Buffer<Point> points,forces;Buffer<Edit> edits;
    std::size_t n=0;I radius=0;int device=-1;bool valid=false,ready=false;
    TransferStats stats;
    void require() const {
        if(!valid)throw std::logic_error("reset required");
        int current=-1;check(cudaGetDevice(&current),"current device");
        if(current!=device)throw std::logic_error("CUDA device changed");
    }
};
ResidentContact::ResidentContact()=default;
ResidentContact::~ResidentContact()=default;
void ResidentContact::reset(const std::vector<Point>& points,I radius){
    cuda58::validate(points,radius);
    if(!cuda58::gpu_available())throw std::runtime_error("CUDA device unavailable");
    auto next=std::make_unique<Impl>();
    check(cudaGetDevice(&next->device),"reset device");
    cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,next->device),"device properties");
    auto n=points.size();if((n&&((n-1)/tile_size+1)>static_cast<std::size_t>(prop.maxGridSize[0]))||tile_size>static_cast<unsigned>(prop.maxThreadsPerBlock))throw std::range_error("launch dimensions");
    next->n=n;next->radius=radius;next->points.reserve(n);next->forces.reserve(n);
    if(n)check(cudaMemcpy(next->points.get(),points.data(),n*sizeof(Point),cudaMemcpyHostToDevice),"reset upload");
    next->stats.last_upload_bytes=n*sizeof(Point);next->valid=true;impl_=std::move(next);
}
void ResidentContact::update(const std::vector<Edit>& edits){
    if(!impl_)throw std::logic_error("reset required");auto& s=*impl_;s.require();
    auto sorted=validated_edits(s.n,edits);
    if(sorted.empty()){s.stats.last_upload_bytes=0;return;}
    s.ready=false;
    try{
        s.edits.reserve(sorted.size());
        auto bytes=sorted.size()*sizeof(Edit);
        check(cudaMemcpy(s.edits.get(),sorted.data(),bytes,cudaMemcpyHostToDevice),"edit upload");
        scatter<<<blocks(sorted.size()),tile_size>>>(s.points.get(),s.edits.get(),sorted.size());
        check(cudaGetLastError(),"scatter launch");check(cudaDeviceSynchronize(),"scatter execution");
        s.stats.last_upload_bytes=bytes;
    }catch(...){s.valid=false;throw;}
}
void ResidentContact::compute(){
    if(!impl_)throw std::logic_error("reset required");auto& s=*impl_;s.require();
    if(s.ready)return;
    try{
        if(s.n){
            resident_force<<<blocks(s.n),tile_size>>>(s.points.get(),s.forces.get(),s.n,s.radius);
            check(cudaGetLastError(),"force launch");check(cudaDeviceSynchronize(),"force execution");
            ++s.stats.completed_kernels;
        }
        s.ready=true;
    }catch(...){s.valid=false;throw;}
}
std::vector<Point> ResidentContact::download(){
    if(!impl_)throw std::logic_error("reset required");auto& s=*impl_;s.require();
    if(!s.ready)throw std::logic_error("compute required");
    std::vector<Point> out(s.n);auto bytes=s.n*sizeof(Point);
    try{if(bytes)check(cudaMemcpy(out.data(),s.forces.get(),bytes,cudaMemcpyDeviceToHost),"force download");}
    catch(...){s.valid=false;s.ready=false;throw;}
    s.stats.last_download_bytes=bytes;return out;
}
TransferStats ResidentContact::stats()const{
    if(!impl_)throw std::logic_error("reset required");const auto& s=*impl_;s.require();
    auto out=s.stats;out.device_capacity_bytes=s.points.bytes()+s.forces.bytes()+s.edits.bytes();return out;
}
bool ResidentContact::force_ready()const noexcept{return impl_&&impl_->valid&&impl_->ready;}
}
