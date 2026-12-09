#pragma once
#include "../v74/selector.hpp"
#include "../v80/persistent.hpp"
#include "../v81/regional.hpp"
#include "../../runtime/v75/calibration.hpp"
namespace manti::dag83 {
using dag66::Builder;using dag66::Id;using dag66::Q;using dag66::Op;using dag74::Rows;
enum class Route {gmp,adaptive,native4,native8,avx2,avx512,regional4,regional8,regional_avx2,regional_avx512,compact_host,compact_cuda};
struct Region {Builder graph;std::vector<Id> inputs,outputs,local_outputs;std::size_t operations=0;};
struct Plan {
    std::vector<Id> inputs,outputs;
    std::vector<Region> regions;
    std::map<Id,Q> constants;
    std::map<Id,std::size_t> consumers;
    std::size_t arithmetic_ops=0;
};
Plan partition(const Builder&,const std::vector<Id>&,std::size_t max_ops);
struct Stats {std::size_t regions=0,arithmetic_ops=0,boundary_values=0,peak_live_values=0;};
struct Result {Rows outputs;Stats stats;};
class Session {
    Plan plan_;std::vector<runtime75::Call<Rows,Rows>> executors_;
public:
    Session(Plan,std::vector<Route>,dag74::Options={});
    const Plan& plan()const noexcept{return plan_;}
    Result evaluate(const Rows&);
};
std::vector<Route> available(const dag74::Options& = {});
using Candidate=runtime75::Candidate<Rows,Rows>;
Candidate candidate(std::string id,const Plan&,std::vector<Route>,dag74::Options={});
}
