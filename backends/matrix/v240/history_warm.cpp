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
#include "../v188/matrix.hpp"
#include "../v174/market.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace manti;
using namespace manti::matrix240full;
using Clock=std::chrono::steady_clock;
static std::int64_t nanos(Clock::time_point a,Clock::time_point b){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
}
int main(){
    Eigen::setNbThreads(1);
    flint_set_num_threads(1);
    std::mt19937_64 rng(203501),order_rng(203502);
    std::uint64_t checksum=0;
    std::cout<<"n,profile,route,rep,ns,prep240_ns,prep202_ns,prep201_ns,prep200_ns,"
                "prep199_ns,prep198_ns,prep197_ns,prep196_ns,"
                "prep195_ns,prep194_ns,prep193_ns,prep192_ns,"
                "prep191_ns,prep190_ns,first240_ns,chosen,"
                "bytes_right,bytes_workspace,stage,prep203_control_ns,first_isa,prep204_control_ns,prep205_control_ns,prep206_control_ns,prep207_control_ns,prep208_control_ns,prep209_control_ns,prep210_control_ns,prep211_control_ns,prep212_control_ns,prep213_control_ns,prep214_control_ns,prep215_control_ns,prep216_control_ns,prep217_control_ns,prep218_control_ns,prep219_control_ns,prep220_control_ns,prep221_control_ns,prep222_control_ns,prep223_control_ns,prep224_control_ns,prep225_control_ns,prep226_control_ns,prep227_control_ns,prep228_control_ns,prep229_control_ns,prep230_control_ns,prep231_control_ns,prep232_control_ns,prep233_control_ns,prep234_control_ns,prep235_control_ns,prep236_control_ns,prep237_control_ns,prep238_control_ns,prep239_control_ns\n";
    for(std::size_t n:{16u,64u,128u,256u})
    for(unsigned profile=0;profile<12;++profile){
        Shape s{n,n,n};
        const I mag=profile==1?32767:
                    (profile==2||profile==11)?(I(1)<<20):63;
        Values b(n*n);
        for(auto& x:b)x=I(rng()%(2*mag+1))-mag;
        if(profile==3)std::fill(b.begin(),b.end(),0);
        if(profile==4){
            std::fill(b.begin(),b.end(),0);
            b[0]=mag;
        }
        if(profile==5||profile==6){
            const std::size_t active=profile==5?n/4:n/2;
            for(std::size_t k=active;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
        }
        if(profile==7||profile==8||profile==11){
            const auto unique=profile==7?4u:
                              profile==8?8u:4u;
            for(std::size_t j=unique;j<n;++j)
                for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+(j%unique)];
        }
        if(profile==9){
            for(std::size_t k=n/2;k<n;++k)
                std::fill_n(b.begin()+k*n,n,0);
            for(std::size_t j=4;j<n;++j)
                for(std::size_t k=0;k<n;++k)
                    b[k*n+j]=b[k*n+(j%4)];
        }
        if(profile==10)
            for(std::size_t k=7;k<n;k+=8)
                std::fill_n(b.begin()+k*n,n,0);

        Values first_a(n*n);
        for(auto& x:first_a)x=I(rng()%(2*mag+1))-mag;
        const auto first_expected=matrix166::full({n,n,n},first_a,b);

        const auto p0=Clock::now();
        PreparedRight current(s,b);
        const auto p1=Clock::now();
        Workspace current_ws;Stats current_st;
        const auto f0=Clock::now();
        current.multiply_into(first_a,current_ws,current_st);
        const auto f1=Clock::now();
        if(current.output(current_ws)!=first_expected)
            throw std::runtime_error("V240 actual first call parity");

        matrix202::PreparedRight old202(s,b);
        const auto p202=Clock::now();
        matrix201::PreparedRight old201(s,b);
        const auto p201=Clock::now();
        matrix200::PreparedRight old200(s,b);
        const auto p2=Clock::now();
        matrix199::PreparedRight old199(s,b);
        const auto p3=Clock::now();
        matrix198::PreparedRight old198(s,b);
        const auto p4=Clock::now();
        matrix197::PreparedRight old197(s,b);
        const auto p5=Clock::now();
        matrix196::PreparedRight old196(s,b);
        const auto p6=Clock::now();
        matrix195::PreparedRight old195(s,b);
        const auto p7=Clock::now();
        matrix194::PreparedRight old194(s,b);
        const auto p8=Clock::now();
        matrix193::PreparedRight old193(s,b);
        const auto p9=Clock::now();
        matrix192::PreparedRight old192(s,b);
        const auto p10=Clock::now();
        matrix191::PreparedRight old191(s,b);
        const auto p11=Clock::now();
        matrix190::PreparedRight old190(s,b);
        const auto p12=Clock::now();
        matrix189::PreparedRight old189(s,b);
        const auto p203c0=Clock::now();
        matrix203::PreparedRight old203(s,b);
        const auto prep203_control=nanos(p203c0,Clock::now());
        matrix203::Workspace w203;
        matrix203::Stats s203;
        const auto p204c0=Clock::now();
        matrix204::PreparedRight old204(s,b);
        const auto prep204_control=nanos(p204c0,Clock::now());
        matrix204::Workspace w204;matrix204::Stats s204;
        const auto p205c0=Clock::now();
        matrix205::PreparedRight old205(s,b);
        const auto prep205_control=nanos(p205c0,Clock::now());
        matrix205::Workspace w205;matrix205::Stats s205;
        const auto p206c0=Clock::now();
        matrix206::PreparedRight old206(s,b);
        const auto prep206_control=nanos(p206c0,Clock::now());
        matrix206::Workspace w206;matrix206::Stats s206;
        const auto p207c0=Clock::now();
        matrix207::PreparedRight old207(s,b);
        const auto prep207_control=nanos(p207c0,Clock::now());
        matrix207::Workspace w207;matrix207::Stats s207;
        const auto p208c0=Clock::now();
        matrix208::PreparedRight old208(s,b);
        const auto prep208_control=nanos(p208c0,Clock::now());
        matrix208::Workspace w208;matrix208::Stats s208;
        const auto p209c0=Clock::now();
        matrix209::PreparedRight old209(s,b);
        const auto prep209_control=nanos(p209c0,Clock::now());
        matrix209::Workspace w209;matrix209::Stats s209;
        const auto p210c0=Clock::now();
        matrix210::PreparedRight old210(s,b);
        const auto prep210_control=nanos(p210c0,Clock::now());
        matrix210::Workspace w210;matrix210::Stats s210;
        const auto p211c0=Clock::now();
        matrix211::PreparedRight old211(s,b);
        const auto prep211_control=nanos(p211c0,Clock::now());
        matrix211::Workspace w211;matrix211::Stats s211;
        const auto p212c0=Clock::now();
        matrix212::PreparedRight old212(s,b);
        const auto prep212_control=nanos(p212c0,Clock::now());
        matrix212::Workspace w212;matrix212::Stats s212;
        const auto p213c0=Clock::now();
        matrix213::PreparedRight old213(s,b);
        const auto prep213_control=nanos(p213c0,Clock::now());
        matrix213::Workspace w213;matrix213::Stats s213;
        const auto p214c0=Clock::now();
        matrix214::PreparedRight old214(s,b);
        const auto prep214_control=nanos(p214c0,Clock::now());
        matrix214::Workspace w214;matrix214::Stats s214;
        const auto p215c0=Clock::now();
        matrix215::PreparedRight old215(s,b);
        const auto prep215_control=nanos(p215c0,Clock::now());
        matrix215::Workspace w215;matrix215::Stats s215;
        const auto p216c0=Clock::now();
        matrix216::PreparedRight old216(s,b);
        const auto prep216_control=nanos(p216c0,Clock::now());
        matrix216::Workspace w216;matrix216::Stats s216;
        const auto p217c0=Clock::now();
        matrix217::PreparedRight old217(s,b);
        const auto prep217_control=nanos(p217c0,Clock::now());
        matrix217::Workspace w217;matrix217::Stats s217;
        const auto p218c0=Clock::now();
        matrix218::PreparedRight old218(s,b);
        const auto prep218_control=nanos(p218c0,Clock::now());
        matrix218::Workspace w218;matrix218::Stats s218;
        const auto p219c0=Clock::now();
        matrix219::PreparedRight old219(s,b);
        const auto prep219_control=nanos(p219c0,Clock::now());
        matrix219::Workspace w219;matrix219::Stats s219;
        const auto p220c0=Clock::now();
        matrix220::PreparedRight old220(s,b);
        const auto prep220_control=nanos(p220c0,Clock::now());
        matrix220::Workspace w220;matrix220::Stats s220;
        const auto p221c0=Clock::now();
        matrix221::PreparedRight old221(s,b);
        const auto prep221_control=nanos(p221c0,Clock::now());
        matrix221::Workspace w221;matrix221::Stats s221;
        const auto p222c0=Clock::now();
        matrix222::PreparedRight old222(s,b);
        const auto prep222_control=nanos(p222c0,Clock::now());
        matrix222::Workspace w222;matrix222::Stats s222;
        const auto p223c0=Clock::now();
        matrix223::PreparedRight old223(s,b);
        const auto prep223_control=nanos(p223c0,Clock::now());
        matrix223::Workspace w223;matrix223::Stats s223;
        const auto p224c0=Clock::now();
        matrix224::PreparedRight old224(s,b);
        const auto prep224_control=nanos(p224c0,Clock::now());
        matrix224::Workspace w224;matrix224::Stats s224;
        const auto p225c0=Clock::now();
        matrix225::PreparedRight old225(s,b);
        const auto prep225_control=nanos(p225c0,Clock::now());
        matrix225::Workspace w225;matrix225::Stats s225;
        const auto p226c0=Clock::now();
        matrix226::PreparedRight old226(s,b);
        const auto prep226_control=nanos(p226c0,Clock::now());
        matrix226::Workspace w226;matrix226::Stats s226;
        const auto p227c0=Clock::now();
        matrix227::PreparedRight old227(s,b);
        const auto prep227_control=nanos(p227c0,Clock::now());
        matrix227::Workspace w227;matrix227::Stats s227;
        const auto p228c0=Clock::now();
        matrix228::PreparedRight old228(s,b);
        const auto prep228_control=nanos(p228c0,Clock::now());
        matrix228::Workspace w228;matrix228::Stats s228;
        const auto p229c0=Clock::now();
        matrix229::PreparedRight old229(s,b);
        const auto prep229_control=nanos(p229c0,Clock::now());
        matrix229::Workspace w229;matrix229::Stats s229;
        const auto p230c0=Clock::now();
        matrix230::PreparedRight old230(s,b);
        const auto prep230_control=nanos(p230c0,Clock::now());
        matrix230::Workspace w230;matrix230::Stats s230;
        const auto p231c0=Clock::now();
        matrix231::PreparedRight old231(s,b);
        const auto prep231_control=nanos(p231c0,Clock::now());
        matrix231::Workspace w231;matrix231::Stats s231;
        const auto p232c0=Clock::now();
        matrix232::PreparedRight old232(s,b);
        const auto prep232_control=nanos(p232c0,Clock::now());
        matrix232::Workspace w232;matrix232::Stats s232;
        const auto p233c0=Clock::now();
        matrix233::PreparedRight old233(s,b);
        const auto prep233_control=nanos(p233c0,Clock::now());
        matrix233::Workspace w233;matrix233::Stats s233;
        const auto p234c0=Clock::now();
        matrix234::PreparedRight old234(s,b);
        const auto prep234_control=nanos(p234c0,Clock::now());
        matrix234::Workspace w234;matrix234::Stats s234;
        const auto p235c0=Clock::now();
        matrix235::PreparedRight old235(s,b);
        const auto prep235_control=nanos(p235c0,Clock::now());
        matrix235::Workspace w235;matrix235::Stats s235;
        const auto p236c0=Clock::now();
        matrix236::PreparedRight old236(s,b);
        const auto prep236_control=nanos(p236c0,Clock::now());
        matrix236::Workspace w236;matrix236::Stats s236;
        const auto p237c0=Clock::now();
        matrix237::PreparedRight old237(s,b);
        const auto prep237_control=nanos(p237c0,Clock::now());
        matrix237::Workspace w237;matrix237::Stats s237;
        const auto p238c0=Clock::now();
        matrix238::PreparedRight old238(s,b);
        const auto prep238_control=nanos(p238c0,Clock::now());
        matrix238::Workspace w238;matrix238::Stats s238;
        const auto p239c0=Clock::now();
        matrix239::PreparedRight old239(s,b);
        const auto prep239_control=nanos(p239c0,Clock::now());
        matrix239::Workspace w239;matrix239::Stats s239;
        const auto first_isa=current_st.isa;
        matrix202::Workspace w202;
        matrix201::Workspace w201;
        matrix200::Workspace w200;
        matrix199::Workspace w199;
        matrix198::Workspace w198;
        matrix197::Workspace w197;
        matrix196::Workspace w196;
        matrix195::Workspace w195;
        matrix194::Workspace w194;
        matrix193::Workspace w193;
        matrix192::Workspace w192;
        matrix191::Workspace w191;
        matrix190::Workspace w190;
        const auto prep240=nanos(p0,p1),prep202=nanos(f1,p202),prep201=nanos(p202,p201),prep200=nanos(p201,p2),
                   prep199=nanos(p2,p3),prep198=nanos(p3,p4),
                   prep197=nanos(p4,p5),prep196=nanos(p5,p6),
                   prep195=nanos(p6,p7),prep194=nanos(p7,p8),
                   prep193=nanos(p8,p9),prep192=nanos(p9,p10),
                   prep191=nanos(p10,p11),prep190=nanos(p11,p12),
                   first240=nanos(f0,f1);
        const auto chosen=unsigned(current.route());
        const auto bytes_right=current.right_payload_bytes();
        {
            current.multiply_into(first_a,current_ws,current_st);
            (void)current.multiply(first_a,current_st);
            current.multiply_into(first_a,current_ws,current_st,false);
            matrix202::Stats s202;
            matrix201::Stats s201;
            matrix200::Stats s200;
            matrix199::Stats s199;
            matrix198::Stats s198;
            matrix197::Stats s197;
            matrix196::Stats s196;
            matrix195::Stats s195;
            matrix194::Stats s194;
            matrix193::Stats s193;
            matrix192::Stats s192;
            matrix191::Stats s191;
            matrix190::Stats s190;
            matrix189::Stats s189;
            old214.multiply_into(first_a,w214,s214);
            old215.multiply_into(first_a,w215,s215);
            old216.multiply_into(first_a,w216,s216);
            old217.multiply_into(first_a,w217,s217);
            old218.multiply_into(first_a,w218,s218);
            old219.multiply_into(first_a,w219,s219);
            old220.multiply_into(first_a,w220,s220);
            old221.multiply_into(first_a,w221,s221);
            old232.multiply_into(first_a,w232,s232);
            old233.multiply_into(first_a,w233,s233);
            old234.multiply_into(first_a,w234,s234);
            old235.multiply_into(first_a,w235,s235);
            old236.multiply_into(first_a,w236,s236);
            old237.multiply_into(first_a,w237,s237);
            old238.multiply_into(first_a,w238,s238);
            old239.multiply_into(first_a,w239,s239);
            old213.multiply_into(first_a,w213,s213);
            old212.multiply_into(first_a,w212,s212);
            old211.multiply_into(first_a,w211,s211);
            old210.multiply_into(first_a,w210,s210);
            old209.multiply_into(first_a,w209,s209);
            old208.multiply_into(first_a,w208,s208);
            old207.multiply_into(first_a,w207,s207);
            old206.multiply_into(first_a,w206,s206);
            old205.multiply_into(first_a,w205,s205);
            old204.multiply_into(first_a,w204,s204);
            old203.multiply_into(first_a,w203,s203);
            old202.multiply_into(first_a,w202,s202);
            old201.multiply_into(first_a,w201,s201);
            old200.multiply_into(first_a,w200,s200);
            old199.multiply_into(first_a,w199,s199);
            old198.multiply_into(first_a,w198,s198);
            old197.multiply_into(first_a,w197,s197);
            old196.multiply_into(first_a,w196,s196);
            old195.multiply_into(first_a,w195,s195);
            old194.multiply_into(first_a,w194,s194);
            old193.multiply_into(first_a,w193,s193);
            old192.multiply_into(first_a,w192,s192);
            old191.multiply_into(first_a,w191,s191);
            old190.multiply_auto_into(first_a,w190,s190);
            (void)old189.multiply(first_a,s189);
            unsigned isa=0;
            const auto bounds=matrix176::validate(s,first_a,b);
            (void)matrix176::dense(s,first_a,b,bounds,true,isa);
            matrix178::Stats r178;matrix184::Stats r184;
            matrix186::Stats r186;matrix188::Stats r188;
            (void)matrix178::multiply(s,first_a,b,r178);
            (void)matrix184::multiply(s,first_a,b,r184);
            (void)matrix186::multiply(s,first_a,b,r186);
            (void)matrix188::multiply(s,first_a,b,r188);
            (void)matrix174::eigen_full(s,first_a,b);
            (void)matrix174::flint_full(s,first_a,b);
            (void)matrix174::blas_full(s,first_a,b);
        }
        const auto workspace_bytes=
            PreparedRight::workspace_capacity_bytes(current_ws);
        for(unsigned rep=0;rep<9;++rep){
            Values a(n*n);
            for(auto& x:a)x=I(rng()%(2*mag+1))-mag;
            const auto exact=matrix166::full({n,n,n},a,b);
            std::array<unsigned,62> order{
                0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61
            };
            std::shuffle(order.begin(),order.end(),order_rng);
            for(unsigned route:order){
                Values owned;
                const Values* answer=&owned;
                unsigned isa=0;
                Stats st240;
                matrix202::Stats st202;
                matrix201::Stats st201;
                matrix200::Stats st200;
                matrix199::Stats st199;
                matrix198::Stats st198;
                matrix197::Stats st197;
                matrix196::Stats st196;
                matrix195::Stats st195;
                matrix194::Stats st194;
                matrix193::Stats st193;
                matrix192::Stats st192;
                matrix191::Stats st191;
                matrix190::Stats st190;
                matrix189::Stats st189;
                const auto begin=Clock::now();
                switch(route){
                case 0:
                    current.multiply_into(a,current_ws,st240);
                    answer=&current.output(current_ws);break;
                case 1:
                    owned=current.multiply(a,st240);break;
                case 2:
                    current.multiply_into(a,current_ws,st240,false);
                    answer=&current.output(current_ws);break;
                case 3:
                    old202.multiply_into(a,w202,st202);
                    answer=&old202.output(w202);break;
                case 4:
                    old201.multiply_into(a,w201,st201);
                    answer=&old201.output(w201);break;
                case 5:
                    old200.multiply_into(a,w200,st200);
                    answer=&old200.output(w200);break;
                case 6:
                    old199.multiply_into(a,w199,st199);
                    answer=&old199.output(w199);break;
                case 7:
                    old198.multiply_into(a,w198,st198);
                    answer=&old198.output(w198);break;
                case 8:
                    old197.multiply_into(a,w197,st197);
                    answer=&old197.output(w197);break;
                case 9:
                    old196.multiply_into(a,w196,st196);
                    answer=&old196.output(w196);break;
                case 10:
                    old195.multiply_into(a,w195,st195);
                    answer=&old195.output(w195);break;
                case 11:
                    old194.multiply_into(a,w194,st194);
                    answer=&old194.output(w194);break;
                case 12:
                    old193.multiply_into(a,w193,st193);
                    answer=&w193.output;break;
                case 13:
                    old192.multiply_into(a,w192,st192);
                    answer=&old192.output(w192);break;
                case 14:
                    old191.multiply_into(a,w191,st191);
                    answer=&w191.output;break;
                case 15:
                    old190.multiply_auto_into(a,w190,st190);
                    answer=&w190.output;break;
                case 16:owned=old189.multiply(a,st189);break;
                case 17:{
                    const auto bounds=matrix176::validate(s,a,b);
                    owned=matrix176::dense(s,a,b,bounds,true,isa);
                    break;
                }
                case 18:{matrix178::Stats st;
                    owned=matrix178::multiply(s,a,b,st);break;}
                case 19:{matrix184::Stats st;
                    owned=matrix184::multiply(s,a,b,st);break;}
                case 20:{matrix186::Stats st;
                    owned=matrix186::multiply(s,a,b,st);break;}
                case 21:{matrix188::Stats st;
                    owned=matrix188::multiply(s,a,b,st);break;}
                case 22:owned=matrix174::eigen_full(s,a,b);break;
                case 23:owned=matrix174::flint_full(s,a,b);break;
                case 24:owned=matrix174::blas_full(s,a,b);break;
                case 25:old203.multiply_into(a,w203,s203);answer=&old203.output(w203);break;
                case 26:old204.multiply_into(a,w204,s204);answer=&old204.output(w204);break;
                case 27:old205.multiply_into(a,w205,s205);answer=&old205.output(w205);break;
                case 28:old206.multiply_into(a,w206,s206);answer=&old206.output(w206);break;
                case 29:old207.multiply_into(a,w207,s207);answer=&old207.output(w207);break;
                case 30:old208.multiply_into(a,w208,s208);answer=&old208.output(w208);break;
                case 31:old209.multiply_into(a,w209,s209);answer=&old209.output(w209);break;
                case 32:old210.multiply_into(a,w210,s210);answer=&old210.output(w210);break;
                case 33:old211.multiply_into(a,w211,s211);answer=&old211.output(w211);break;
                case 34:old212.multiply_into(a,w212,s212);answer=&old212.output(w212);break;
                case 35:old213.multiply_into(a,w213,s213);answer=&old213.output(w213);break;
                case 36:old214.multiply_into(a,w214,s214);answer=&old214.output(w214);break;
                case 37:old215.multiply_into(a,w215,s215);answer=&old215.output(w215);break;
                case 38:old216.multiply_into(a,w216,s216);answer=&old216.output(w216);break;
                case 39:old217.multiply_into(a,w217,s217);answer=&old217.output(w217);break;
                case 40:old218.multiply_into(a,w218,s218);answer=&old218.output(w218);break;
                case 41:old219.multiply_into(a,w219,s219);answer=&old219.output(w219);break;
                case 42:old220.multiply_into(a,w220,s220);answer=&old220.output(w220);break;
                case 43:old221.multiply_into(a,w221,s221);answer=&old221.output(w221);break;
                case 44:old222.multiply_into(a,w222,s222);answer=&old222.output(w222);break;
                case 45:old223.multiply_into(a,w223,s223);answer=&old223.output(w223);break;
                case 46:old224.multiply_into(a,w224,s224);answer=&old224.output(w224);break;
                case 47:old225.multiply_into(a,w225,s225);answer=&old225.output(w225);break;
                case 48:old226.multiply_into(a,w226,s226);answer=&old226.output(w226);break;
                case 49:old227.multiply_into(a,w227,s227);answer=&old227.output(w227);break;
                case 50:old228.multiply_into(a,w228,s228);answer=&old228.output(w228);break;
                case 51:old229.multiply_into(a,w229,s229);answer=&old229.output(w229);break;
                case 52:old230.multiply_into(a,w230,s230);answer=&old230.output(w230);break;
                case 53:old231.multiply_into(a,w231,s231);answer=&old231.output(w231);break;
                case 54:old232.multiply_into(a,w232,s232);answer=&old232.output(w232);break;
                case 55:old233.multiply_into(a,w233,s233);answer=&old233.output(w233);break;
                case 56:old234.multiply_into(a,w234,s234);answer=&old234.output(w234);break;
                case 57:old235.multiply_into(a,w235,s235);answer=&old235.output(w235);break;
                case 58:old236.multiply_into(a,w236,s236);answer=&old236.output(w236);break;
                case 59:old237.multiply_into(a,w237,s237);answer=&old237.output(w237);break;
                case 60:old238.multiply_into(a,w238,s238);answer=&old238.output(w238);break;
                case 61:old239.multiply_into(a,w239,s239);answer=&old239.output(w239);break;
                default:throw std::logic_error("unknown V240 benchmark route");
                }
                const auto end=Clock::now();
                if(*answer!=exact)
                    throw std::runtime_error("V240 same-run exact parity");
                checksum^=std::uint64_t(
                    (*answer)[(profile+rep)%answer->size()])
                    +std::uint64_t(route+1)*233;
                std::cout<<n<<','<<profile<<','<<route<<','<<rep<<','
                         <<nanos(begin,end)<<','<<prep240<<','<<prep202<<','<<prep201<<','
                         <<prep200<<','<<prep199<<','<<prep198<<','
                         <<prep197<<','<<prep196<<','<<prep195<<','
                         <<prep194<<','<<prep193<<','<<prep192<<','
                         <<prep191<<','<<prep190<<','<<first240<<','
                         <<chosen<<','<<bytes_right<<','
                         <<workspace_bytes<<','
                         <<(profile<4?0:profile<8?1:2)<<','<<prep203_control<<','<<first_isa<<','<<prep204_control<<','<<prep205_control<<','<<prep206_control<<','<<prep207_control<<','<<prep208_control<<','<<prep209_control<<','<<prep210_control<<','<<prep211_control<<','<<prep212_control<<','<<prep213_control<<','<<prep214_control<<','<<prep215_control<<','<<prep216_control<<','<<prep217_control<<','<<prep218_control<<','<<prep219_control<<','<<prep220_control<<','<<prep221_control<<','<<prep222_control<<','<<prep223_control<<','<<prep224_control<<','<<prep225_control<<','<<prep226_control<<','<<prep227_control<<','<<prep228_control<<','<<prep229_control<<','<<prep230_control<<','<<prep231_control<<','<<prep232_control<<','<<prep233_control<<','<<prep234_control<<','<<prep235_control<<','<<prep236_control<<','<<prep237_control<<','<<prep238_control<<','<<prep239_control
                         <<'\n';
            }
        }
    }
    std::cerr<<"checksum "<<checksum<<"\n";
    std::cout<<"ALL_PARITY_PASS\n";
}
