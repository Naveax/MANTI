#pragma once
#include "affected_grid.hpp"
#include <memory>
namespace manti::cuda62 {
struct DeviceStats {
    std::size_t moved=0,recomputed=0,last_upload_bytes=0,last_download_bytes=0;
    std::size_t device_capacity_bytes=0,kernels=0;
};
class SpatialContact {
    struct Impl;std::unique_ptr<Impl> impl_;
public:
    SpatialContact();~SpatialContact();
    SpatialContact(const SpatialContact&)=delete;SpatialContact& operator=(const SpatialContact&)=delete;
    void reset(const std::vector<Point>& points,I r);
    void update(const std::vector<Edit>& changes,bool full=false);
    std::vector<Point> download();
    DeviceStats stats()const;
};
}
