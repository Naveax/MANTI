#pragma once
#include "graph46.hpp"
#include "profiles46.hpp"
namespace u46 {
// Explicit measured-profile opt-in. Unknown workloads default to SweepX.
inline Node contact_node(S a,S b,unsigned profile,S count,bool measured=false){
 Node t{Op::Contact,a,b};if(measured)for(auto p:contact46::profiles46)if(p[0]==profile&&p[1]==count){t.contact_mode=static_cast<contact46::Mode>(p[2]);t.depth=unsigned(p[3]);break;}return t;
}
}
