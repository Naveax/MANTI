#pragma once
#include "device_index.hpp"
#include <memory>
namespace manti::cuda64 {
struct Stats {std::size_t last_upload_bytes=0,last_download_bytes=0,buffer_capacity_bytes=0,sorts=0,full_steps=0,marked_steps=0;};
class DeviceGrid {
    struct Impl;std::unique_ptr<Impl> impl_;
public:
    DeviceGrid();~DeviceGrid();
    DeviceGrid(const DeviceGrid&)=delete;DeviceGrid& operator=(const DeviceGrid&)=delete;
    void reset(const std::vector<Point>& p,I r);
    void update(const std::vector<Edit>& edits,bool full=false);
    std::vector<Point> download();
    Stats stats()const;
};
}
