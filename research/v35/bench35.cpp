#define main oldmain
#include "graph_test.cpp"
#undef main
#include "frontier35.hpp"
#include <chrono>
using Clock=std::chrono::steady_clock;
struct Mode{int t;S c;};
int main(int argc,char**argv){std::mt19937_64 r(std::stoull(argv[1]));std::cout<<"profile,shape,edits,threads,cutoff,ns,checks\n";for(int p=0;p<4;p++)for(int sh=0;sh<3;sh++){S n=8195,ni=256;Graph g(graph(n,ni,sh));Engine<Rat> base(g);u35::Frontier<Rat> a(g);Engine<Q> ref(g);std::vector<Q> in(ni);for(auto&x:in)x=gen(r,p);in[0]=Q(3,7);auto h=convert(in);for(S k:{1,16,64,255}){std::vector<S>ix;for(S j=1;j<ni;++j)ix.push_back(j);std::shuffle(ix.begin(),ix.end(),r);ix.resize(k);std::sort(ix.begin(),ix.end());auto next=in;std::vector<std::pair<S,Rat>> e[2];for(S i:ix){next[i]=gen(r,p);e[0].emplace_back(i,Rat::from(next[i]));e[1].emplace_back(i,h[i]);}ref.full(next);std::vector<Q> expected(n);for(S i=0;i<n;++i)expected[i]=ref.value(i);ref.full(in);std::vector<Mode> modes={{0,0},{1,64}};for(int t=2;t<=4;++t)for(S c:{16,64,256})modes.push_back({t,c});std::shuffle(modes.begin(),modes.end(),r);for(auto m:modes){base.full(h);a.full(h);std::vector<double>ts;for(int rep=0;rep<6;++rep){auto start=Clock::now();if(m.t)a.update(e[rep%2],m.t,m.c);else base.update(e[rep%2]);auto end=Clock::now();if(rep)ts.push_back(std::chrono::duration<double,std::nano>(end-start).count());for(S i=0;i<n;++i){auto q=m.t?a.value(i).exact():base.value(i).exact();assert(q==(rep%2?ref.value(i):expected[i]));}}std::sort(ts.begin(),ts.end());std::cout<<p<<','<<sh<<','<<k<<','<<m.t<<','<<m.c<<','<<ts[ts.size()/2]<<','<<6*n<<'\n';}}}}
