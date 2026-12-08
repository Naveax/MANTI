#include "graph46.hpp"
#include <iostream>
#include <random>
using namespace contact46;
int main(){std::mt19937_64 rng(4601);uint64_t checks=0,frames=0,rollbacks=0,fallbacks=0;for(int profile=0;profile<5;profile++){
 S n=49;V p(3*n);Q rad(7,3),k(3,5);for(auto&x:p){x=Q(long(rng()%201)-100,profile==0?1:7);x.canonicalize();}if(profile==2){Z a=Z(1)<<130;for(auto&x:p)x+=Q(a);}
 if(profile==3){for(S i=0;i<n;i++){p[3*i]=Q(long(i%7)*7,3);p[3*i].canonicalize();p[3*i+1]=0;p[3*i+2]=0;}}
 if(profile==4){Z d=Z(1)<<256;for(auto&x:p)x+=Q(1,d);}
 std::vector<u46::Node> ns={{u46::Op::Input},{u46::Op::Input},{u46::Op::Input},{u46::Op::Contact,0,1,1,Mode::Grid},{u46::Op::Add,0,3},{u46::Op::Div,4,2}};u46::Graph<u46::R> g(ns,{3,5},{3*n,2,3*n});V ones(3*n,Q(1));
 for(int f=0;f<12;f++){if(f%2==0)p[rng()%p.size()]+=Q(1,8);else rad+=Q(1,16);auto ref=run(p,rad,k,Mode::Brute,1,true);for(Mode m:{Mode::SweepX,Mode::SweepY,Mode::SweepZ,Mode::Grid})for(unsigned factor=1;factor<=(m==Mode::Grid?8:1);factor++){auto r=run(p,rad,k,m,factor,true);if(r.force!=ref.force||r.pairs!=ref.pairs||r.stats.contacts!=ref.stats.contacts)throw std::runtime_error("mismatch");checks+=r.force.size()+r.pairs.size();fallbacks+=r.stats.fallback;}
 for(S a=0;a<3;a++){Q sum=0;for(S i=0;i<n;i++)sum+=ref.force[3*i+a];if(sum!=0)throw std::runtime_error("momentum");}g.run({p,{rad,k},ones});V z=p;for(S i=0;i<z.size();i++)z[i]+=ref.force[i];if(g.output(0)!=ref.force||g.output(1)!=z)throw std::runtime_error("graph");checks+=z.size()*2;frames++;if(f%3==0){auto bad=ones;bad[0]=0;try{g.run({p,{rad,k},bad});throw std::logic_error("expected failure");}catch(const std::domain_error&){}if(g.output(1)!=z)throw std::runtime_error("rollback");rollbacks++;}}
 }std::cout<<"frames="<<frames<<" comparisons="<<checks<<" rollback="<<rollbacks<<" grid_fallback="<<fallbacks<<"\n";
 // independent fixture: 32 small rational scenes
 for(int f=0;f<32;f++){V p(21);for(auto&x:p){x=Q(long(rng()%31)-15,7);x.canonicalize();}Q r(7,3),k(3,5);auto a=run(p,r,k,Mode::Grid);for(auto&x:p)std::cout<<x<<' ';for(auto&x:a.force)std::cout<<x<<' ';std::cout<<'\n';}
}
