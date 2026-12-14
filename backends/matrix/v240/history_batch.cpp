#include "full_matrix.hpp"
#include "../v203/matrix.hpp"
#include "../v204/matrix.hpp"
#include "../v205/matrix.hpp"
#include "../v206/matrix.hpp"
#include "../v207/matrix.hpp"
#include "../v208/matrix.hpp"
#include "../v209/matrix.hpp"
#include "../v210/matrix.hpp"
#include "../v211/matrix.hpp"
#include "../v212/matrix.hpp"
#include "../v213/matrix.hpp"
#include "../v214/matrix.hpp"
#include "../v215/matrix.hpp"
#include "../v216/matrix.hpp"
#include "../v217/matrix.hpp"
#include "../v218/matrix.hpp"
#include "../v219/matrix.hpp"
#include "../v220/matrix.hpp"
#include "../v221/matrix.hpp"
#include "../v174/market.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace manti;
using namespace manti::matrix240full;
using Clock=std::chrono::steady_clock;
static std::int64_t nanos(Clock::time_point a,Clock::time_point b){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
}

// Each batch instantiates exactly ONE selected route, includes its B
// preparation and first output allocation inside total_ns, then performs
// calls with a pre-generated sequence of different A matrices. Input
// generation and reference computations are excluded from timing.
struct Context {
    Shape shape{};
    const Values* b=nullptr;
    std::unique_ptr<PreparedRight> v240;
    std::unique_ptr<matrix203::PreparedRight> v203;
    matrix203::Workspace w203;
    matrix203::Stats s203;
    std::unique_ptr<matrix204::PreparedRight> v204;
    matrix204::Workspace w204;matrix204::Stats s204;
    std::unique_ptr<matrix205::PreparedRight> v205;
    matrix205::Workspace w205;matrix205::Stats s205;
    std::unique_ptr<matrix206::PreparedRight> v206;
    matrix206::Workspace w206;matrix206::Stats s206;
    std::unique_ptr<matrix207::PreparedRight> v207;
    matrix207::Workspace w207;matrix207::Stats s207;
    std::unique_ptr<matrix208::PreparedRight> v208;
    matrix208::Workspace w208;matrix208::Stats s208;
    std::unique_ptr<matrix209::PreparedRight> v209;
    matrix209::Workspace w209;matrix209::Stats s209;
    std::unique_ptr<matrix210::PreparedRight> v210;
    matrix210::Workspace w210;matrix210::Stats s210;
    std::unique_ptr<matrix211::PreparedRight> v211;
    matrix211::Workspace w211;matrix211::Stats s211;
    std::unique_ptr<matrix212::PreparedRight> v212;
    matrix212::Workspace w212;matrix212::Stats s212;
    std::unique_ptr<matrix213::PreparedRight> v213;
    matrix213::Workspace w213;matrix213::Stats s213;
    std::unique_ptr<matrix214::PreparedRight> v214;
    matrix214::Workspace w214;matrix214::Stats s214;
    std::unique_ptr<matrix215::PreparedRight> v215;
    matrix215::Workspace w215;matrix215::Stats s215;
    std::unique_ptr<matrix216::PreparedRight> v216;
    matrix216::Workspace w216;matrix216::Stats s216;
    std::unique_ptr<matrix217::PreparedRight> v217;
    matrix217::Workspace w217;matrix217::Stats s217;
    std::unique_ptr<matrix218::PreparedRight> v218;
    matrix218::Workspace w218;matrix218::Stats s218;
    std::unique_ptr<matrix219::PreparedRight> v219;
    matrix219::Workspace w219;matrix219::Stats s219;
    std::unique_ptr<matrix220::PreparedRight> v220;
    matrix220::Workspace w220;matrix220::Stats s220;
    std::unique_ptr<matrix227::PreparedRight> v227;
    matrix227::Workspace w227;matrix227::Stats s227;
    std::unique_ptr<matrix228::PreparedRight> v228;
    std::unique_ptr<matrix229::PreparedRight> v229;
    std::unique_ptr<matrix230::PreparedRight> v230;
    std::unique_ptr<matrix231::PreparedRight> v231;
    std::unique_ptr<matrix232::PreparedRight> v232;
    std::unique_ptr<matrix233::PreparedRight> v233;
    std::unique_ptr<matrix234::PreparedRight> v234;
    std::unique_ptr<matrix235::PreparedRight> v235;
    std::unique_ptr<matrix236::PreparedRight> v236;
    std::unique_ptr<matrix237::PreparedRight> v237;
    std::unique_ptr<matrix238::PreparedRight> v238;
    std::unique_ptr<matrix239::PreparedRight> v239;
    matrix239::Workspace w239;matrix239::Stats s239;
    matrix238::Workspace w238;matrix238::Stats s238;
    matrix228::Workspace w228;matrix228::Stats s228;
    matrix229::Workspace w229;matrix229::Stats s229;
    matrix230::Workspace w230;matrix230::Stats s230;
    matrix231::Workspace w231;matrix231::Stats s231;
    matrix232::Workspace w232;matrix232::Stats s232;
    matrix233::Workspace w233;matrix233::Stats s233;
    matrix234::Workspace w234;matrix234::Stats s234;
    matrix235::Workspace w235;matrix235::Stats s235;
    matrix236::Workspace w236;matrix236::Stats s236;
    matrix237::Workspace w237;matrix237::Stats s237;
    std::unique_ptr<matrix226::PreparedRight> v226;
    matrix226::Workspace w226;matrix226::Stats s226;
    std::unique_ptr<matrix225::PreparedRight> v225;
    matrix225::Workspace w225;matrix225::Stats s225;
    std::unique_ptr<matrix224::PreparedRight> v224;
    matrix224::Workspace w224;matrix224::Stats s224;
    std::unique_ptr<matrix223::PreparedRight> v223;
    matrix223::Workspace w223;matrix223::Stats s223;
    std::unique_ptr<matrix222::PreparedRight> v222;
    matrix222::Workspace w222;matrix222::Stats s222;
    std::unique_ptr<matrix221::PreparedRight> v221;
    matrix221::Workspace w221;matrix221::Stats s221;
    std::unique_ptr<matrix202::PreparedRight> v202;
    std::unique_ptr<matrix201::PreparedRight> v201;
    std::unique_ptr<matrix200::PreparedRight> v200;
    std::unique_ptr<matrix199::PreparedRight> v199;
    std::unique_ptr<matrix198::PreparedRight> v198;
    std::unique_ptr<matrix194::PreparedRight> v194;
    std::unique_ptr<matrix191::PreparedRight> v191;
    std::unique_ptr<matrix190::PreparedRight> v190;
    Workspace w240;
    matrix202::Workspace w202;
    matrix201::Workspace w201;
    matrix200::Workspace w200;
    matrix199::Workspace w199;
    matrix198::Workspace w198;
    matrix194::Workspace w194;
    matrix191::Workspace w191;
    matrix190::Workspace w190;
    Stats s240;
    matrix202::Stats s202;
    matrix201::Stats s201;
    matrix200::Stats s200;
    matrix199::Stats s199;
    matrix198::Stats s198;
    matrix194::Stats s194;
    matrix191::Stats s191;
    matrix190::Stats s190;
    Values external;

    void prepare(unsigned route,Shape s,const Values& rhs){
        shape=s;b=&rhs;
        switch(route){
        case 0:v240=std::make_unique<PreparedRight>(s,rhs);break;
        case 1:v202=std::make_unique<matrix202::PreparedRight>(s,rhs);break;
        case 2:v201=std::make_unique<matrix201::PreparedRight>(s,rhs);break;
        case 3:v200=std::make_unique<matrix200::PreparedRight>(s,rhs);break;
        case 4:v199=std::make_unique<matrix199::PreparedRight>(s,rhs);break;
        case 5:v198=std::make_unique<matrix198::PreparedRight>(s,rhs);break;
        case 6:v194=std::make_unique<matrix194::PreparedRight>(s,rhs);break;
        case 7:v191=std::make_unique<matrix191::PreparedRight>(s,rhs);break;
        case 8:v190=std::make_unique<matrix190::PreparedRight>(s,rhs);break;
        case 23:v214=std::make_unique<matrix214::PreparedRight>(s,rhs);break;
        case 24:v215=std::make_unique<matrix215::PreparedRight>(s,rhs);break;
        case 25:v216=std::make_unique<matrix216::PreparedRight>(s,rhs);break;
        case 26:v217=std::make_unique<matrix217::PreparedRight>(s,rhs);break;
        case 27:v218=std::make_unique<matrix218::PreparedRight>(s,rhs);break;
        case 28:v219=std::make_unique<matrix219::PreparedRight>(s,rhs);break;
        case 29:v220=std::make_unique<matrix220::PreparedRight>(s,rhs);break;
        case 30:v221=std::make_unique<matrix221::PreparedRight>(s,rhs);break;
        case 31:v222=std::make_unique<matrix222::PreparedRight>(s,rhs);break;
        case 32:v223=std::make_unique<matrix223::PreparedRight>(s,rhs);break;
        case 33:v224=std::make_unique<matrix224::PreparedRight>(s,rhs);break;
        case 34:v225=std::make_unique<matrix225::PreparedRight>(s,rhs);break;
        case 35:v226=std::make_unique<matrix226::PreparedRight>(s,rhs);break;
        case 36:v227=std::make_unique<matrix227::PreparedRight>(s,rhs);break;
        case 37:v228=std::make_unique<matrix228::PreparedRight>(s,rhs);break;
        case 38:v229=std::make_unique<matrix229::PreparedRight>(s,rhs);break;
        case 39:v230=std::make_unique<matrix230::PreparedRight>(s,rhs);break;
        case 40:v231=std::make_unique<matrix231::PreparedRight>(s,rhs);break;
        case 41:v232=std::make_unique<matrix232::PreparedRight>(s,rhs);break;
        case 42:v233=std::make_unique<matrix233::PreparedRight>(s,rhs);break;
        case 43:v234=std::make_unique<matrix234::PreparedRight>(s,rhs);break;
        case 44:v235=std::make_unique<matrix235::PreparedRight>(s,rhs);break;
        case 45:v236=std::make_unique<matrix236::PreparedRight>(s,rhs);break;
        case 46:v237=std::make_unique<matrix237::PreparedRight>(s,rhs);break;
        case 47:v238=std::make_unique<matrix238::PreparedRight>(s,rhs);break;
        case 48:v239=std::make_unique<matrix239::PreparedRight>(s,rhs);break;
        case 22:v213=std::make_unique<matrix213::PreparedRight>(s,rhs);break;
        case 21:v212=std::make_unique<matrix212::PreparedRight>(s,rhs);break;
        case 20:v211=std::make_unique<matrix211::PreparedRight>(s,rhs);break;
        case 19:v210=std::make_unique<matrix210::PreparedRight>(s,rhs);break;
        case 18:v209=std::make_unique<matrix209::PreparedRight>(s,rhs);break;
        case 17:v208=std::make_unique<matrix208::PreparedRight>(s,rhs);break;
        case 16:v207=std::make_unique<matrix207::PreparedRight>(s,rhs);break;
        case 15:v206=std::make_unique<matrix206::PreparedRight>(s,rhs);break;
        case 14:v205=std::make_unique<matrix205::PreparedRight>(s,rhs);break;
        case 13:v204=std::make_unique<matrix204::PreparedRight>(s,rhs);break;
        case 12:v203=std::make_unique<matrix203::PreparedRight>(s,rhs);break;
        case 9:case 10:case 11:break; // unprepared external controls
        default:throw std::logic_error("unknown V240 batch route");
        }
    }
    const Values& invoke(unsigned route,const Values& a){
        switch(route){
        case 0:
            v240->multiply_into(a,w240,s240);
            return v240->output(w240);
        case 1:
            v202->multiply_into(a,w202,s202);
            return v202->output(w202);
        case 2:
            v201->multiply_into(a,w201,s201);
            return v201->output(w201);
        case 3:
            v200->multiply_into(a,w200,s200);
            return v200->output(w200);
        case 4:
            v199->multiply_into(a,w199,s199);
            return v199->output(w199);
        case 5:
            v198->multiply_into(a,w198,s198);
            return v198->output(w198);
        case 6:
            v194->multiply_into(a,w194,s194);
            return v194->output(w194);
        case 7:
            v191->multiply_into(a,w191,s191);
            return w191.output;
        case 8:
            v190->multiply_auto_into(a,w190,s190);
            return w190.output;
        case 23:v214->multiply_into(a,w214,s214);return v214->output(w214);
        case 24:v215->multiply_into(a,w215,s215);return v215->output(w215);
        case 25:v216->multiply_into(a,w216,s216);return v216->output(w216);
        case 26:v217->multiply_into(a,w217,s217);return v217->output(w217);
        case 27:v218->multiply_into(a,w218,s218);return v218->output(w218);
        case 28:v219->multiply_into(a,w219,s219);return v219->output(w219);
        case 29:v220->multiply_into(a,w220,s220);return v220->output(w220);
        case 30:v221->multiply_into(a,w221,s221);return v221->output(w221);
        case 31:v222->multiply_into(a,w222,s222);return v222->output(w222);
        case 32:v223->multiply_into(a,w223,s223);return v223->output(w223);
        case 33:v224->multiply_into(a,w224,s224);return v224->output(w224);
        case 34:v225->multiply_into(a,w225,s225);return v225->output(w225);
        case 35:v226->multiply_into(a,w226,s226);return v226->output(w226);
        case 36:v227->multiply_into(a,w227,s227);return v227->output(w227);
        case 37:v228->multiply_into(a,w228,s228);return v228->output(w228);
        case 38:v229->multiply_into(a,w229,s229);return v229->output(w229);
        case 39:v230->multiply_into(a,w230,s230);return v230->output(w230);
        case 40:v231->multiply_into(a,w231,s231);return v231->output(w231);
        case 41:v232->multiply_into(a,w232,s232);return v232->output(w232);
        case 42:v233->multiply_into(a,w233,s233);return v233->output(w233);
        case 43:v234->multiply_into(a,w234,s234);return v234->output(w234);
        case 44:v235->multiply_into(a,w235,s235);return v235->output(w235);
        case 45:v236->multiply_into(a,w236,s236);return v236->output(w236);
        case 46:v237->multiply_into(a,w237,s237);return v237->output(w237);
        case 47:v238->multiply_into(a,w238,s238);return v238->output(w238);
        case 48:v239->multiply_into(a,w239,s239);return v239->output(w239);
        case 22:v213->multiply_into(a,w213,s213);return v213->output(w213);
        case 21:v212->multiply_into(a,w212,s212);return v212->output(w212);
        case 20:v211->multiply_into(a,w211,s211);return v211->output(w211);
        case 19:v210->multiply_into(a,w210,s210);return v210->output(w210);
        case 18:v209->multiply_into(a,w209,s209);return v209->output(w209);
        case 17:v208->multiply_into(a,w208,s208);return v208->output(w208);
        case 16:v207->multiply_into(a,w207,s207);return v207->output(w207);
        case 15:v206->multiply_into(a,w206,s206);return v206->output(w206);
        case 14:v205->multiply_into(a,w205,s205);return v205->output(w205);
        case 13:v204->multiply_into(a,w204,s204);return v204->output(w204);
        case 12:v203->multiply_into(a,w203,s203);return v203->output(w203);
        case 9:
            external=matrix174::eigen_full(shape,a,*b);
            return external;
        case 10:
            external=matrix174::flint_full(shape,a,*b);
            return external;
        case 11:
            external=matrix174::blas_full(shape,a,*b);
            return external;
        }
        throw std::logic_error("unknown V240 batch route");
    }
};

int main(){
    Eigen::setNbThreads(1);
    flint_set_num_threads(1);
    std::mt19937_64 rng(203801),schedule_rng(203802),rng_signed16(205801),rng_half(206801),rng_period8(209801),rng_combined(211801),rng_wide_period(212801);
    constexpr std::array<unsigned,4> calls{1,4,16,64};
    constexpr std::array<unsigned,12> profiles{0,2,3,4,5,7,10,1,6,8,9,11};
    constexpr std::array<unsigned,49> routes{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48};
    constexpr unsigned repeats=3;
    std::size_t verified_calls=0;
    std::cout<<"n,profile,route,calls,rep,total_ns,prep_ns,checksum\n";
    for(std::size_t n:{16u,64u,128u,256u})
    for(const unsigned profile:profiles){
        Shape s{n,n,n};
        auto& fixture_rng=profile==1?rng_signed16:profile==6?rng_half:profile==8?rng_period8:profile==9?rng_combined:profile==11?rng_wide_period:rng;
        const I mag=profile==1?32767:(profile==2||profile==11)?(I(1)<<20):63;
        Values b(n*n);
        for(auto& x:b)x=I(fixture_rng()%(2*mag+1))-mag;
        if(profile==3)std::fill(b.begin(),b.end(),I{0});
        if(profile==4){
            std::fill(b.begin(),b.end(),I{0});
            b[(n-1)*n]=mag; // one exact nonzero B inner row
        }
        if(profile==5){
            for(std::size_t k=n/4;k<n;++k)
                std::fill_n(b.begin()+k*n,n,I{0});
        }
        if(profile==6){
            for(std::size_t k=n/2;k<n;++k)
                std::fill_n(b.begin()+k*n,n,I{0});
        }
        if(profile==9){
            for(std::size_t k=n/2;k<n;++k)
                std::fill_n(b.begin()+k*n,n,I{0});
            for(std::size_t j=4;j<n;++j)
                for(std::size_t k=0;k<n;++k)b[k*n+j]=b[k*n+j%4];
        }
        if(profile==8){
            for(std::size_t j=8;j<n;++j)
                for(std::size_t k=0;k<n;++k)b[k*n+j]=b[k*n+j%8];
        }
        if(profile==7||profile==11){
            for(std::size_t j=4;j<n;++j)
                for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+j%4];
        }
        if(profile==10){
            for(std::size_t k=7;k<n;k+=8)
                std::fill_n(b.begin()+k*n,n,I{0});
        }
        std::vector<Values> a_seq;
        std::vector<Values> expected;
        a_seq.reserve(64);
        expected.reserve(64);
        for(unsigned q=0;q<64;++q){
            Values a(n*n);
            for(auto& x:a)x=I(fixture_rng()%(2*mag+1))-mag;
            expected.push_back(matrix166::full({n,n,n},a,b));
            a_seq.push_back(std::move(a));
        }
        // Full untimed independent parity preflight for all 64 *distinct*
        // A inputs and all 49 routes, not only the final batch result.
        // Each timed batch also verifies its final result outside timing.
        for(unsigned route:routes){
            Context check;
            check.prepare(route,s,b);
            for(unsigned q=0;q<64;++q){
                if(check.invoke(route,a_seq[q])!=expected[q])
                    throw std::runtime_error(
                        "V240 batch full preflight exact parity");
                ++verified_calls;
            }
        }
        std::vector<std::pair<unsigned,unsigned>> jobs;
        for(unsigned q:calls)
            for(unsigned rep=0;rep<repeats;++rep)
                jobs.emplace_back(q,rep);
        std::shuffle(jobs.begin(),jobs.end(),schedule_rng);
        for(const auto [count,rep]:jobs){
            auto randomized_routes=routes;
            std::shuffle(randomized_routes.begin(),randomized_routes.end(),
                         schedule_rng);
            for(unsigned route:randomized_routes){
                Context ctx;
                const auto start=Clock::now();
                ctx.prepare(route,s,b);
                const auto after_prep=Clock::now();
                const Values* out=nullptr;
                for(unsigned q=0;q<count;++q)
                    out=&ctx.invoke(route,a_seq[q]);
                const auto end=Clock::now();
                if(!out||*out!=expected[count-1])
                    throw std::runtime_error(
                        "V240 timed batch final-call exact parity");
                const auto total=nanos(start,end);
                const auto prep=(route<=8||route>=12)?nanos(start,after_prep):0;
                if(total<=0||prep<0||prep>total)
                    throw std::runtime_error(
                        "V240 invalid monotonic batch timestamps");
                const std::uint64_t check=static_cast<std::uint64_t>(
                    (*out)[(n+profile+count)%out->size()]);
                std::cout<<n<<','<<profile<<','<<route<<','
                         <<count<<','<<rep<<','<<total<<','<<prep
                         <<','<<check<<'\n';
            }
        }
    }
    std::cerr<<"ALL_BATCH_PRECHECK_PARITY_PASS verified_calls="
             <<verified_calls<<"\n";
    std::cout<<"ALL_BATCH_PARITY_PASS\n";
}
