#pragma once
#include "persistent50.hpp"
#include <optional>
namespace u50 {
// Opt-in for matching CPU, scene, exact lattice and mixed trace. Mode 1=rational in/out, 2=native in/rational out, 3=native in/out.
inline std::optional<Config> measured(int scene,S n,int mode){
 if(scene==0&&n==256&&mode==1)return Config{4,1,75,64};
 if(scene==0&&n==256&&mode==2)return Config{2,2,75,64};
 if(scene==0&&n==256&&mode==3)return Config{4,1,75,64};
 if(scene==0&&n==1024&&mode==1)return Config{2,1,75,64};
 if(scene==0&&n==1024&&mode==2)return Config{2,1,75,64};
 if(scene==0&&n==1024&&mode==3)return Config{4,2,75,64};
 if(scene==1&&n==256&&mode==1)return Config{4,1,75,64};
 if(scene==1&&n==256&&mode==2)return Config{4,1,50,64};
 if(scene==1&&n==256&&mode==3)return Config{4,1,75,64};
 if(scene==1&&n==1024&&mode==2)return Config{4,1,75,64};
 if(scene==1&&n==1024&&mode==3)return Config{4,1,50,64};
 if(scene==2&&n==256&&mode==1)return Config{2,1,50,64};
 if(scene==2&&n==256&&mode==3)return Config{4,2,75,64};
 if(scene==2&&n==1024&&mode==2)return Config{4,4,75,64};
 if(scene==2&&n==1024&&mode==3)return Config{4,4,75,64};
 if(scene==3&&n==1024&&mode==1)return Config{4,1,50,64};
 if(scene==3&&n==1024&&mode==2)return Config{4,1,50,64};
 if(scene==3&&n==1024&&mode==3)return Config{4,1,75,64};
 return std::nullopt;
}
}
