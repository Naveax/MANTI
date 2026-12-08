#pragma once
#include <cstddef>
namespace u48 {
// Explicit opt-in for measured profiles; zero means use existing engine.
inline unsigned batch_factor(unsigned profile,std::size_t n,std::size_t edits){
 if(profile==1 && n==256 && edits==64) return 1;
 if(profile==1 && n==1024 && edits==256) return 1;
 if(profile==2 && n==1024 && edits==8) return 1;
 return 0;
}
}
