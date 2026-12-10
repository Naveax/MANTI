#include "coverage.hpp"
#include <random>
#include <iostream>
using namespace manti::geometry153;
using manti::geometry140::ByteRows;using manti::geometry140::scalar;using manti::geometry140::summarize_bytes;
void ck(bool b){if(!b)throw std::runtime_error("V153 parity");}
int main(){
    std::mt19937_64 rng(1500101);std::size_t checks=0,rejects=0;
    for(unsigned n:{0u,1u,7u,8u,9u,15u,16u,17u,31u,32u,33u,63u,64u,65u,257u,1025u})
        for(unsigned k:{0u,1u,2u,8u,32u})for(unsigned profile=0;profile<7;++profile){
            ByteRows rows(k,Bytes(n));Summary ref;ref.rows.resize(k);
            std::vector<bool> covered(n,false);
            for(unsigned i=0;i<k;++i)for(unsigned j=0;j<n;++j){
                unsigned c=profile<4?profile:profile==4?unsigned(rng()%4):profile==5?(i+j)%4:(j%17?0:2);
                rows[i][j]=static_cast<std::uint8_t>(c);++ref.rows[i][c];covered[j]=covered[j]||c==1||c==2;
            }
            for(bool v:covered)ref.covered+=v;
            ck(summarize_resident(manti::geometry139::encode_rows(rows),n)==ref);
            ck(summarize_bytes(rows,n)==ref);ck(scalar(rows,n)==ref);checks+=3*(4*k+1);
        }
    // All ordered two-row code pairs, including degenerate exclusion.
    for(unsigned x=0;x<4;++x)for(unsigned y=0;y<4;++y){
        ByteRows rows{{static_cast<std::uint8_t>(x)},{static_cast<std::uint8_t>(y)}};
        ck(summarize_resident(manti::geometry139::encode_rows(rows),1).covered==unsigned(x==1||x==2||y==1||y==2));++checks;
    }
    for(Point lo:{Point{INT64_MIN,INT64_MAX-16384},Point{0,0},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        for(unsigned n:{0u,1u,7u,8u,9u,31u,255u,256u,257u,513u,1025u})
            for(unsigned count:{0u,1u,2u,8u,32u}){
                Queries q;
                for(unsigned j=0;j<n;++j){
                    unsigned g=j/256;
                    if(g==0)q.push_back({lo[0]+10+I(j%64),lo[1]+10+I(j%64)});
                    else if(g==1)q.push_back({hi[0]-I(j%64),hi[1]-I(j%64)});
                    else if(g==2)q.push_back({lo[0]+I(j%256),lo[1]});
                    else q.push_back(j%3?Point{lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)}:Point{INT64_MAX,INT64_MAX});
                }
                std::vector<Triangle> ts;ByteRows ref;
                for(unsigned k=0;k<count;++k){
                    Triangle t;for(auto& p:t)p={lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)};
                    if(k%4==0)t[2]=t[1];
                    if(k%4==1)t={{{lo[0],lo[1]},{hi[0],lo[1]},{lo[0],hi[1]}}};
                    ts.push_back(t);ref.emplace_back();
                    for(auto p:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));
                }
                const auto expected=scalar(ref,n);for(auto policy:{CachePolicy::off,CachePolicy::prepared})for(auto single:{SinglePolicy::off,SinglePolicy::direct,SinglePolicy::early,SinglePolicy::accumulate}){
                Batch b(lo,hi,ts,policy,single);
                ck(b.cached_triangles()==((policy==CachePolicy::prepared&&native_available()&&count>1)?count:0));
                for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                    if(mode==Mode::avx2&&!native_available())continue;
                    ck(b.summarize(q,mode)==expected);checks+=4*count+1;
                    ck(b.summarize(q,mode)==expected);checks+=4*count+1;
                    ck(b.summarize({},mode)==scalar(ByteRows(count),0));checks+=4*count+1;
                }
                }
            }
    }
    // Single active triangle at every possible row, surrounded by degenerate
    // triangles. Exercise both windings, full-width rejection and all tails.
    for(Point lo:{Point{INT64_MIN,INT64_MAX-16384},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        Triangle a{{lo,{hi[0],lo[1]},{lo[0],hi[1]}}},d{{lo,lo,hi}};
        for(unsigned pos=0;pos<8;++pos)for(unsigned n:{0u,1u,7u,8u,9u,15u,16u,17u,255u,256u,257u,513u}){
            std::vector<Triangle> ts(8,d);ts[pos]=a;if(pos%2)std::swap(ts[pos][0],ts[pos][1]);
            Queries q;for(unsigned j=0;j<n;++j)switch(j%5){
                case 0:q.push_back(lo);break;
                case 1:q.push_back({lo[0]+1,lo[1]+1});break;
                case 2:q.push_back(hi);break;
                case 3:q.push_back({INT64_MAX,INT64_MAX});break;
                default:q.push_back({lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)});break;
            }
            ByteRows ref;for(auto t:ts){ref.emplace_back();for(auto p:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));}
            for(auto cache:{CachePolicy::off,CachePolicy::prepared})for(auto single:{SinglePolicy::off,SinglePolicy::direct,SinglePolicy::early,SinglePolicy::accumulate}){
                Batch b(lo,hi,ts,cache,single);
                for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                    if(mode==Mode::avx2&&!native_available())continue;
                    ck(b.summarize(q,mode)==scalar(ref,n));checks+=33;
                }
            }
        }
    }
    // Exhaust every eight-lane pattern of four representative exact codes.
    {
        Point lo{0,0},hi{16384,16384};
        Triangle a{{lo,{16384,0},{0,16384}}};
        const std::array<Point,4> points{{Point{1,1},Point{8192,8192},hi,Point{INT64_MAX,INT64_MIN}}};
        std::sort(a.begin(),a.end());
        do{
            std::vector<Triangle> ts{a};
            Batch early(lo,hi,ts,CachePolicy::prepared,SinglePolicy::accumulate);
            std::array<unsigned,4> code{};
            for(unsigned k=0;k<4;++k)code[k]=static_cast<unsigned>(manti::geometry71::locate(a[0],a[1],a[2],points[k],manti::geometry71::Mode::gmp));
            for(unsigned pattern=0;pattern<65536;++pattern){
                Queries q;Summary ref;ref.rows.resize(1);
                for(unsigned j=0;j<8;++j){
                    unsigned k=(pattern>>(2*j))&3;q.push_back(points[k]);++ref.rows[0][code[k]];
                }
                ref.covered=ref.rows[0][1]+ref.rows[0][2];
                ck(early.summarize(q)==ref);checks+=5;
            }
        }while(std::next_permutation(a.begin(),a.end()));
    }
    // Flush boundaries: all accepted, all boundary, all rejected and mixed
    // counts including scalar tails and multiple flushes.
    for(Point lo:{Point{INT64_MIN,INT64_MAX-16384},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        Triangle t{{lo,{hi[0],lo[1]},{lo[0],hi[1]}}},d{{lo,lo,hi}};
        std::vector<Triangle> ts{d,t,d};
        for(unsigned n:{2047u,2048u,2049u,4095u,4096u,4097u,65539u})for(unsigned profile=0;profile<4;++profile){
            Queries q; q.reserve(n);
            for(unsigned j=0;j<n;++j){
                unsigned c=profile==3?j%3:profile;
                if(c==0)q.push_back({lo[0]+1,lo[1]+1});
                else if(c==1)q.push_back(lo);
                else q.push_back(j%2?hi:Point{INT64_MAX,INT64_MAX});
            }
            ByteRows ref;for(auto a:ts){ref.emplace_back();for(auto p:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(a[0],a[1],a[2],p,manti::geometry71::Mode::gmp)));}
            const auto expected=scalar(ref,n);
            for(auto cache:{CachePolicy::off,CachePolicy::prepared}){
                Batch b(lo,hi,ts,cache,SinglePolicy::accumulate);
                for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                    if(mode==Mode::avx2&&!native_available())continue;
                    ck(b.summarize(q,mode)==expected);checks+=13;
                }
            }
        }
    }
    // Multiple active triangles: disjoint, overlapping, contained,
    // opposite winding and degenerate rows. Compare exact row and union
    // counts at every block boundary and for all representative lane mixes.
    for(Point lo:{Point{INT64_MIN,INT64_MAX-16384},Point{0,0},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384},mid{lo[0]+8192,lo[1]+8192};
        Triangle a{{lo,{hi[0],lo[1]},{lo[0],hi[1]}}};
        Triangle b{{hi,{lo[0],hi[1]},{hi[0],lo[1]}}};
        Triangle c{{lo,{mid[0],lo[1]},{lo[0],mid[1]}}};
        Triangle d{{lo,lo,hi}};
        for(auto ts:{std::vector<Triangle>{a,b},std::vector<Triangle>{d,a,c,b,d},std::vector<Triangle>{a,a,b,c}}){
            for(unsigned n:{0u,1u,7u,8u,9u,31u,32u,33u,255u,256u,257u,511u,512u,513u,4097u}){
                Queries q;for(unsigned j=0;j<n;++j){
                    switch((j/256+j%7)%7){
                        case 0:q.push_back(lo);break;
                        case 1:q.push_back(mid);break;
                        case 2:q.push_back(hi);break;
                        case 3:q.push_back({lo[0]+1,lo[1]+1});break;
                        case 4:q.push_back({hi[0]-1,hi[1]-1});break;
                        case 5:q.push_back({INT64_MAX,INT64_MAX});break;
                        default:q.push_back({lo[0]+I(rng()%16385),lo[1]+I(rng()%16385)});break;
                    }
                }
                ByteRows ref;for(auto t:ts){ref.emplace_back();for(auto p:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));}
                const auto expected=scalar(ref,n);
                for(auto cache:{CachePolicy::off,CachePolicy::prepared})for(auto multi:{MultiPolicy::off,MultiPolicy::accumulate,MultiPolicy::compact,MultiPolicy::saturated,MultiPolicy::shared,MultiPolicy::partial}){
                    Batch b(lo,hi,ts,cache,SinglePolicy::off,multi);
                    for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                        if(mode==Mode::avx2&&!native_available())continue;
                        ck(b.summarize(q,mode)==expected);checks+=4*ts.size()+1;
                    }
                }
            }
        }
        // Exhaust all combinations of four representative lane points for
        // two complementary triangles. GMP classifications precomputed once.
        const std::array<Point,4> points{{lo,mid,hi,Point{INT64_MAX,INT64_MAX}}};
        std::vector<Triangle> ts{a,b,c,d};ByteRows codes;
        for(auto t:ts){codes.emplace_back();for(auto p:points)codes.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));}
        Batch batch(lo,hi,ts,CachePolicy::prepared,SinglePolicy::off,MultiPolicy::compact);
        for(unsigned pattern=0;pattern<65536;++pattern){
            Queries q;ByteRows ref(ts.size());
            for(unsigned j=0;j<8;++j){unsigned x=(pattern>>(2*j))&3;q.push_back(points[x]);for(unsigned k=0;k<ts.size();++k)ref[k].push_back(codes[k][x]);}
            ck(batch.summarize(q)==scalar(ref,8));checks+=4*ts.size()+1;
        }
    }
    // Exercise each packed byte position, each lane, zero padded partial
    // blocks, overlapping union and disjoint coverage independently.
    {
        Point lo{0,0},hi{16384,16384};
        Triangle a{{lo,{8192,0},{0,8192}}},b{{hi,{8192,16384},{16384,8192}}};
        std::vector<Triangle> ts{a,b,a};
        Batch batch(lo,hi,ts,CachePolicy::prepared,SinglePolicy::off,MultiPolicy::compact);
        const Point outside{INT64_MAX,INT64_MIN};
        for(unsigned n:{8u,9u,63u,64u,65u,127u,128u,129u,191u,192u,193u,255u,256u,257u,511u,513u}){
            for(unsigned pos=0;pos<n;++pos){
                Queries q(n,outside);q[pos]=(pos%2)?Point{1,1}:Point{16383,16383};
                Summary ref;ref.rows.resize(3);ref.covered=1;
                for(unsigned k=0;k<3;++k){const bool accept=(k==1)==(pos%2==0);ref.rows[k][0]=n-unsigned(accept);ref.rows[k][2]=unsigned(accept);}
                ck(batch.summarize(q)==ref);checks+=13;
            }
        }
        // All-exterior block must not carry state from a previous block.
        Queries q(769,outside);q[0]={1,1};q[512]={16383,16383};q.back()={0,0};
        ByteRows ref;for(auto t:ts){ref.emplace_back();for(auto p:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(t[0],t[1],t[2],p,manti::geometry71::Mode::gmp)));}
        ck(batch.summarize(q)==scalar(ref,q.size()));checks+=13;
    }
    // Saturation before/after ambiguous triangles, degenerate rows, block reset,
    // mixed exterior points, all tails and translated extreme domains.
    for(Point lo:{Point{0,0},Point{INT64_MIN,INT64_MAX-16384},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        auto p=[&](I x,I y){return Point{lo[0]+x,lo[1]+y};};
        Triangle cover{{p(0,0),p(16384,0),p(0,16384)}};
        Triangle partial{{p(0,0),p(1024,0),p(0,1024)}};
        Triangle far{{p(16384,16384),p(8192,16384),p(16384,8192)}};
        Triangle deg{{p(1,1),p(1,1),p(2,2)}};
        for(auto ts:{std::vector<Triangle>{cover,partial,far,deg},std::vector<Triangle>{partial,far,deg,cover},std::vector<Triangle>{deg,cover,cover,partial}}){
            for(unsigned n:{8u,9u,255u,256u,257u,511u,512u,513u,769u}){
                Queries q;for(unsigned j=0;j<n;++j){
                    unsigned block=j/256;
                    if(block==0)q.push_back(p(500+j%64,500+j%64));
                    else if(block==1)q.push_back(j%3?p(16000+j%64,16000):Point{INT64_MAX,INT64_MAX});
                    else if(block==2)q.push_back(j%2?p(1,1):Point{INT64_MAX,INT64_MAX});
                    else q.push_back(p(0,0));
                }
                ByteRows ref;for(auto tr:ts){ref.emplace_back();for(auto pt:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(tr[0],tr[1],tr[2],pt,manti::geometry71::Mode::gmp)));}
                auto expected=scalar(ref,n);
                for(auto cache:{CachePolicy::off,CachePolicy::prepared}){
                    Batch b(lo,hi,ts,cache,SinglePolicy::accumulate,MultiPolicy::saturated);
                    for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                        if(mode==Mode::avx2&&!native_available())continue;
                        ck(b.summarize(q,mode)==expected);checks+=4*ts.size()+1;
                    }
                }
            }
        }
    }
    // Shared edge identity: same orientation, opposite orientation, reversed
    // vertex order, duplicate and degenerate rows; >8 shared candidates.
    for(Point lo:{Point{0,0},Point{INT64_MIN,INT64_MAX-16384},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        auto p=[&](I x,I y){return Point{lo[0]+x,lo[1]+y};};
        Triangle a{{p(0,0),p(16384,16384),p(0,16384)}};
        Triangle b{{p(0,0),p(16384,16384),p(16384,0)}};
        Triangle rev{{a[2],a[1],a[0]}};
        Triangle d{{a[0],a[0],a[1]}};
        std::vector<Triangle> many;
        for(unsigned j=0;j<12;++j){I x=I(j)*1024;Triangle t{{p(x,0),p(x+512,0),p(x,16384)}};many.push_back(t);many.push_back(t);}
        for(auto ts:{std::vector<Triangle>{a,b,rev,d},std::vector<Triangle>{a,b},many}){
            for(unsigned n:{0u,7u,8u,9u,255u,256u,257u,511u,512u,513u,1025u}){
                Queries q;for(unsigned j=0;j<n;++j){
                    I x=I(rng()%16385),y=I(rng()%16385);
                    if(j%9==0)q.push_back(Point{INT64_MAX,INT64_MAX});
                    else if(j%9==1)q.push_back(p(x,x));
                    else if(j%9==2)q.push_back(p(0,0));
                    else if(j%9==3)q.push_back(p(16384,16384));
                    else q.push_back(p(x,y));
                }
                ByteRows ref;for(auto tr:ts){ref.emplace_back();for(auto pt:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(tr[0],tr[1],tr[2],pt,manti::geometry71::Mode::gmp)));}
                auto expected=scalar(ref,n);
                for(auto cache:{CachePolicy::off,CachePolicy::prepared}){
                    Batch batch(lo,hi,ts,cache,SinglePolicy::accumulate,MultiPolicy::shared);
                    ck(batch.shared_edges()==(native_available()?(ts.size()==24?8u:ts.size()==2?1u:3u):0u));++checks;
                    for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                        if(mode==Mode::avx2&&!native_available())continue;
                        ck(batch.summarize(q,mode)==expected);checks+=4*ts.size()+1;
                        ck(batch.summarize(q,mode)==expected);checks+=4*ts.size()+1;
                    }
                }
            }
        }
    }
    // One, two and three unresolved affine edges. Boundary (low == 0)
    // must never be omitted. Rotate/reverse vertices to exercise edge slots.
    for(Point lo:{Point{0,0},Point{INT64_MIN,INT64_MAX-16384},Point{INT64_MAX-16384,INT64_MIN}}){
        Point hi{lo[0]+16384,lo[1]+16384};
        auto p=[&](I x,I y){return Point{lo[0]+x,lo[1]+y};};
        Triangle base{{p(2048,2048),p(14336,2048),p(2048,14336)}};
        Triangle other{{p(1024,1024),p(15360,1024),p(1024,15360)}};
        Triangle deg{{base[0],base[0],base[1]}};
        for(unsigned perm=0;perm<6;++perm){
            Triangle a{{base[perm%3],base[(perm+1)%3],base[(perm+2)%3]}};
            if(perm>=3)std::swap(a[1],a[2]);
            std::vector<Triangle> ts{a,other,deg};
            for(unsigned profile=0;profile<6;++profile)for(unsigned n:{0u,7u,8u,9u,255u,256u,257u,511u,512u,513u,1025u}){
                Queries q;
                for(unsigned j=0;j<n;++j){
                    I x=I(j%33)-16,y=I((j/33)%33)-16;
                    switch(profile){
                    case 0:q.push_back(p(8192+x,8192+y));break;
                    case 1:q.push_back(p(2048+x,2048+y));break;
                    case 2:q.push_back(p(8192+x,2048+y));break;
                    case 3:q.push_back(p(2048+x,8192+y));break;
                    case 4:q.push_back(p(I(rng()%16385),I(rng()%16385)));break;
                    default:q.push_back(j%9==0?Point{INT64_MAX,INT64_MAX}:p(8192+x,8192+y));break;
                    }
                }
                ByteRows ref;for(auto tr:ts){ref.emplace_back();for(auto pt:q)ref.back().push_back(static_cast<std::uint8_t>(manti::geometry71::locate(tr[0],tr[1],tr[2],pt,manti::geometry71::Mode::gmp)));}
                auto expected=scalar(ref,n);
                for(auto cache:{CachePolicy::off,CachePolicy::prepared}){
                    Batch batch(lo,hi,ts,cache,SinglePolicy::accumulate,MultiPolicy::partial);
                    for(auto mode:{Mode::scalar,Mode::adaptive,Mode::avx2}){
                        if(mode==Mode::avx2&&!native_available())continue;
                        ck(batch.summarize(q,mode)==expected);checks+=4*ts.size()+1;
                    }
                }
            }
        }
    }
    auto invalid=[&](auto fn){try{fn();throw std::logic_error("accepted");}catch(const std::invalid_argument&){++rejects;}};
    invalid([&]{summarize_resident(Planes{manti::geometry139::PlaneRow(1)},2);});
    invalid([&]{summarize_bytes({Bytes(1)},2);});
    for(unsigned v=4;v<256;++v)for(unsigned j:{0u,31u,32u}){
        ByteRows rows(2,Bytes(33));rows[1][j]=static_cast<std::uint8_t>(v);
        invalid([&]{summarize_bytes(rows,33);});
    }
    invalid([&]{Batch bad({0,0},{16385,1},{});});
    Batch b({0,0},{1,1},{});invalid([&]{b.summarize({},static_cast<Mode>(99));});
    invalid([&]{Batch bad({0,0},{1,1},{},static_cast<CachePolicy>(99));});
    invalid([&]{Batch bad({0,0},{1,1},{},CachePolicy::off,static_cast<SinglePolicy>(99));});
    invalid([&]{Batch bad({0,0},{1,1},{},CachePolicy::off,SinglePolicy::off,static_cast<MultiPolicy>(99));});
    std::cout<<"checks="<<checks<<" rejects="<<rejects<<"\n";
}
