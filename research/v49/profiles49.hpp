#pragma once
#include "lattice49.hpp"
#include <optional>
namespace u49 {
// Opt-in only for matching measured scene, radius, stiffness, CPU and workload.
inline std::optional<Config> measured_config(int scene,S n){
 return std::nullopt;
}
// Fixed-workload profile; recreate/reset when factor changes.
inline std::optional<Config> measured_fixed(int scene,S n,S edits){
 if(scene==0&&n==256&&edits==1)return Config{2,2,SIZE_MAX};
 if(scene==0&&n==256&&edits==8)return Config{1,2,SIZE_MAX};
 if(scene==0&&n==256&&edits==64)return Config{3,2,SIZE_MAX};
 if(scene==0&&n==1024&&edits==8)return Config{1,1,SIZE_MAX};
 if(scene==0&&n==1024&&edits==256)return Config{4,2,SIZE_MAX};
 if(scene==0&&n==1024&&edits==1024)return Config{4,2,1};
 if(scene==1&&n==256&&edits==8)return Config{1,1,SIZE_MAX};
 if(scene==1&&n==256&&edits==64)return Config{4,1,SIZE_MAX};
 if(scene==1&&n==256&&edits==256)return Config{3,1,1};
 if(scene==1&&n==1024&&edits==8)return Config{1,1,SIZE_MAX};
 if(scene==1&&n==1024&&edits==256)return Config{4,1,SIZE_MAX};
 if(scene==1&&n==1024&&edits==1024)return Config{4,1,1};
 if(scene==2&&n==256&&edits==8)return Config{1,1,SIZE_MAX};
 if(scene==2&&n==256&&edits==64)return Config{1,1,SIZE_MAX};
 if(scene==2&&n==256&&edits==256)return Config{1,1,1};
 if(scene==2&&n==1024&&edits==256)return Config{3,2,SIZE_MAX};
 if(scene==2&&n==1024&&edits==1024)return Config{4,4,1};
 if(scene==3&&n==256&&edits==1)return Config{1,4,SIZE_MAX};
 if(scene==3&&n==256&&edits==8)return Config{1,2,SIZE_MAX};
 if(scene==3&&n==256&&edits==64)return Config{4,4,SIZE_MAX};
 if(scene==3&&n==1024&&edits==8)return Config{1,1,SIZE_MAX};
 if(scene==3&&n==1024&&edits==256)return Config{3,2,SIZE_MAX};
 if(scene==3&&n==1024&&edits==1024)return Config{2,1,1};
 return std::nullopt;
}
}
