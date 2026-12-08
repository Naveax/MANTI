#include "incremental47.hpp"
#include "batch48.hpp"
#include <random>
#include <chrono>
#include <iostream>
using namespace u47;
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){unsigned seed=argc>1?std::stoul(argv[1]):4802;std::mt19937_64 rng(seed);std::cout<<"profile,n,edits,mode,factor,us,candidates,comparisons,bytes\n";for(int scene=0;scene<4;scene++)for(S n:{256,1024})for(S m:{S(1),S(8),n/4,n}){V p(3*n);for(S i=0;i<n;i++)for(S a=0;a<3;a++){long lim=scene==0?320:scene==1?40:scene==2?(a==0?1600:10):160;long v=long(rng()%(2*lim+1))-lim;if(scene==3)v+=long(i%4)*800;p[3*i+a]=Q(v,8);p[3*i+a].canonicalize();}std::vector<V> frames;std::vector<std::vector<Edit>> edits;V x=p;std::vector<S> ids(n);std::iota(ids.begin(),ids.end(),0);for(int frame=0;frame<3;frame++){std::shuffle(ids.begin(),ids.end(),rng);std::vector<Edit> e;for(S j=0;j<m;j++){S i=ids[j];Point a;for(S t=0;t<3;t++){Q d(long(rng()%33)-16,8);d.canonicalize();a[t]=x[3*i+t]+d;x[3*i+t]=a[t];}e.push_back({i,a});}edits.push_back(std::move(e));frames.push_back(x);}std::vector<V> refs;for(auto& a:frames)refs.push_back(run(a,Q(2),Q(3,5),Mode::SweepX).force);
 auto emit=[&](int mode,unsigned fac,std::vector<double> times,uint64_t cand,S bytes){std::sort(times.begin(),times.end());std::cout<<scene<<','<<n<<','<<m<<','<<mode<<','<<fac<<','<<times[1]<<','<<cand<<','<<3*n*3<<','<<bytes<<std::endl;};
 for(Mode mode:{Mode::SweepX,Mode::SweepY,Mode::SweepZ,Mode::Grid}){std::vector<double> t;uint64_t cand=0;for(S j=0;j<frames.size();j++){auto s=Clock::now();auto r=run(frames[j],Q(2),Q(3,5),mode);auto e=Clock::now();if(r.force!=refs[j])throw std::runtime_error("baseline");cand+=r.stats.candidates;t.push_back(std::chrono::duration<double,std::micro>(e-s).count());}emit(int(mode),1,t,cand,0);}
 for(unsigned fac:{1,2,4}){auto evaluate=[&](auto& c,int mode){c.reset(p);std::vector<double> t;uint64_t cand=0;for(S j=0;j<frames.size();j++){auto s=Clock::now();auto st=c.update(edits[j]);V output=c.force();auto e=Clock::now();if(output!=refs[j])throw std::runtime_error("incremental");cand+=st.candidates;t.push_back(std::chrono::duration<double,std::micro>(e-s).count());}emit(mode,fac,t,cand,c.inline_bytes());};u47::Contact a(Q(2),Q(3,5),fac);u48::Contact b(Q(2),Q(3,5),fac);if(seed%2){evaluate(b,6);evaluate(a,5);}else{evaluate(a,5);evaluate(b,6);}}

 }}
