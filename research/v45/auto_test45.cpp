#include "auto45.hpp"
#include <iostream>
using namespace u45;
int main(){S checks=0,frames=0,chosen=0;for(unsigned p=0;p<3;p++)for(S n:{64,512,4096}){PhysicsPlan a(p,n,true),b(p,n,false);if(a.compact()!=(p<2)||b.compact())return 1;chosen+=a.compact();V x(2*n),params={Q(1,4),Q(1,16),Q(1,8),Q(1,16)};for(S j=0;j<x.size();j++){x[j]=Q(long(j%17)-8,p?7:1);x[j].canonicalize();if(p==2){Z d=Z(1)<<129;x[j]+=Q(d+1,d);}}for(int f=0;f<3;f++){if(f==1)x[0]+=Q(1,8);if(f==2)params[2]+=Q(1,32);a.run({x,params});b.run({x,params});if(a.output()!=b.output())return 2;checks+=2*n;frames++;}}PhysicsPlan unknown(9,13,true);if(unknown.compact()||unknown.threads()!=1)return 3;std::cout<<"frames="<<frames<<" checks="<<checks<<" selected="<<chosen<<" unknown=PASS\n";}
