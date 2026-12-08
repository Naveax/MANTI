#pragma once
#include <cstddef>
namespace u47 {
// Explicit measured-profile opt-in. Zero means recommend stateless V46.
inline unsigned measured_factor(unsigned profile,std::size_t n,std::size_t edits){
 if(profile==0 && n==256 && edits==1) return 2;
 if(profile==0 && n==256 && edits==8) return 1;
 if(profile==0 && n==256 && edits==64) return 1;
 if(profile==0 && n==1024 && edits==1) return 1;
 if(profile==0 && n==1024 && edits==8) return 1;
 if(profile==0 && n==1024 && edits==256) return 1;
 if(profile==1 && n==256 && edits==1) return 1;
 if(profile==1 && n==256 && edits==8) return 1;
 if(profile==1 && n==1024 && edits==1) return 1;
 if(profile==1 && n==1024 && edits==8) return 1;
 if(profile==2 && n==256 && edits==1) return 2;
 if(profile==2 && n==256 && edits==8) return 1;
 if(profile==2 && n==1024 && edits==1) return 1;
 if(profile==2 && n==1024 && edits==8) return 2;
 if(profile==3 && n==256 && edits==1) return 1;
 if(profile==3 && n==256 && edits==8) return 1;
 if(profile==3 && n==256 && edits==64) return 1;
 if(profile==3 && n==1024 && edits==1) return 1;
 if(profile==3 && n==1024 && edits==8) return 1;
 if(profile==3 && n==1024 && edits==256) return 1;
 return 0;
}
}
