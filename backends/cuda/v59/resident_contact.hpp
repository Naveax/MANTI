#pragma once
#include "edits.hpp"
#include <memory>
namespace manti::cuda59 {
struct TransferStats {
    std::size_t last_upload_bytes=0;
    std::size_t last_download_bytes=0;
    std::size_t device_capacity_bytes=0;
    std::size_t completed_kernels=0;
};
// Single caller, synchronous. Current CUDA device must match reset device.
// Failed device mutation/compute requires reset; invalid host edits do not mutate.
class ResidentContact {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    ResidentContact();
    ~ResidentContact();
    ResidentContact(const ResidentContact&)=delete;
    ResidentContact& operator=(const ResidentContact&)=delete;
    void reset(const std::vector<Point>& points,I radius);
    void update(const std::vector<Edit>& edits);
    void compute();
    std::vector<Point> download();
    TransferStats stats() const;
    bool force_ready() const noexcept;
};
}
