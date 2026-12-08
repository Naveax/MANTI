#pragma once
#include "adaptive34.hpp"
namespace u34 {
// Offline measured profiles. Caller must attest matching workload and CPU.
inline Mode measured_mode(int p,int s){if(p<0||p>3||s<0||s>2)return {};static constexpr Mode m[4][3]={
{{1,3,16},{1,4,1},{1,4,64}},
{{1,4,1024},{1,4,64},{1,3,16}},
{{1,4,1},{1,4,64},{0,4,256}},
{{0,4,256},{0,4,16},{0,3,64}},
};return m[p][s];}
}
