#pragma once
#include "delta_force.hpp"
#include <memory>
namespace manti::cuda61 {
struct TransferStats {
    std::size_t last_upload_bytes=0,last_download_bytes=0,device_capacity_bytes=0;
    std::size_t full_steps=0,delta_steps=0;
};
// Explicit resident exact path. Reset computes full forces; update computes exact new forces.
// Single caller; synchronous; device errors invalidate until reset.
class IncrementalContact {
    struct Impl;std::unique_ptr<Impl> impl_;
public:
    IncrementalContact();~IncrementalContact();
    IncrementalContact(const IncrementalContact&)=delete;
    IncrementalContact& operator=(const IncrementalContact&)=delete;
    void reset(const std::vector<Point>& points,I radius);
    // Explicit full path or incremental path; no automatic performance claims.
    void update(const std::vector<Edit>& edits,bool full=false);
    std::vector<Point> download();
    TransferStats stats()const;
    bool force_ready()const noexcept;
};
}
