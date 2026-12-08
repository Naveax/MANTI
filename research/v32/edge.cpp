#include "adaptive32.hpp"
#include <iostream>
int main(){int n=0;auto reject=[&](auto fn){try{fn();throw std::runtime_error("accepted invalid");}catch(const std::invalid_argument&){n++;}catch(const std::overflow_error&){n++;}};reject([]{Adaptive32 a({});});reject([]{Adaptive32 a({{'+',0,0}});});reject([]{Adaptive32 a({{'I',8,0},{'?',0,0}});});reject([]{Adaptive32 a({{'I',8,0},{'*',0,2}});});reject([]{Adaptive32 a({{'I',65,0}},-3);});reject([]{Adaptive32 a({{'I',129,0}},-6);});reject([]{Adaptive32 a({{'I',1,0}},129);});reject([]{Adaptive32 a({{'I',1,0}},-9);});reject([]{Adaptive32 a({{'I',SIZE_MAX,0},{'+',0,0}});});
 for(int mode:{-2,-3,-4,-5,-6,-7,0,64,128}){Adaptive32 a({{'I',64,0},{'S',0,64},{'S',0,128},{'S',0,SIZE_MAX},{'D',0,0},{'^',0,0},{'&',0,0}},mode);a.update({Z("18446744073709551615")});for(S i=1;i<=5;i++)if(a.value(i)!=0)return 2;if(a.value(6)!=Z("18446744073709551615"))return 3;}
 std::cout<<n<<" invalid graph/mode PASS; 9 mode boundary PASS\n";}
