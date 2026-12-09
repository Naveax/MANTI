#pragma once
#include "../v77/liveness.hpp"
#include "../v69/batch.hpp"
namespace manti::dag97 {
using dag66::Q;using dag66::Id;using dag66::Op;using dag66::Builder;using dag69::Rows;
struct Stats{std::size_t integer_ops=0,rational_ops=0,exact_divisions=0,slots=0,rows=0;};
struct Result{Rows outputs;Stats stats;};
// All slots hold canonical rationals. GMP permits destination aliasing operands
// for the arithmetic primitives below. Set denominator only AFTER numerator
// arithmetic has finished, including when the destination reuses a dead operand.
inline bool integer(mpq_srcptr q)noexcept{return mpz_cmp_ui(mpq_denref(q),1)==0;}
inline void assign(mpq_ptr dst,mpq_srcptr src){
    if(mpz_sgn(mpq_denref(src))==0)throw std::domain_error("zero denominator");
    if(dst!=src){mpz_set(mpq_numref(dst),mpq_numref(src));mpz_set(mpq_denref(dst),mpq_denref(src));}
    if(!integer(dst))mpq_canonicalize(dst);
}
inline void operate(Op op,mpq_ptr dst,mpq_srcptr a,mpq_srcptr b,Stats& s){
    if(op==Op::div&&mpz_sgn(mpq_numref(b))==0)throw std::domain_error("division by zero");
    if(integer(a)&&integer(b)){
        auto d=mpq_numref(dst);auto x=mpq_numref(a),y=mpq_numref(b);
        switch(op){
            case Op::add:mpz_add(d,x,y);break;
            case Op::sub:mpz_sub(d,x,y);break;
            case Op::mul:mpz_mul(d,x,y);break;
            case Op::div:
                if(!mpz_divisible_p(x,y)){mpq_div(dst,a,b);++s.rational_ops;return;}
                mpz_divexact(d,x,y);++s.exact_divisions;break;
            default:throw std::logic_error("arithmetic");
        }
        mpz_set_ui(mpq_denref(dst),1);++s.integer_ops;return;
    }
    switch(op){
        case Op::add:mpq_add(dst,a,b);break;
        case Op::sub:mpq_sub(dst,a,b);break;
        case Op::mul:mpq_mul(dst,a,b);break;
        case Op::div:mpq_div(dst,a,b);break;
        default:throw std::logic_error("arithmetic");
    }
    ++s.rational_ops;
}
// Persistent slots retain GMP allocation across instructions and calls.
// No whole-row replay on nonintegral division. After exceptions, the next
// evaluation overwrites every reachable input/constant/operation in topo order.
class Batch{
    dag77::Plan plan_;
    std::vector<Q> slots_;
public:
    Batch(const Builder& b,const std::vector<Id>& outputs):plan_(b,outputs),slots_(plan_.stats().slots){}
    const auto& inputs()const noexcept{return plan_.inputs();}
    const auto& plan_stats()const noexcept{return plan_.stats();}
    // Explicitly release retained peak limb capacity between workloads.
    void release_workspace(){std::vector<Q> fresh(plan_.stats().slots);slots_.swap(fresh);}
private:
    template<class Emit> Stats execute(const Rows& rows,std::size_t lo,std::size_t hi,Emit emit){
        if(lo>hi||hi>rows.size())throw std::out_of_range("row range");
        for(auto i=lo;i<hi;++i)if(rows[i].size()!=inputs().size())throw std::invalid_argument("input count");
        Stats s;s.slots=slots_.size();
        for(auto row_index=lo;row_index<hi;++row_index){
            const auto& row=rows[row_index];
            for(auto& n:plan_.instructions()){
                auto dst=slots_[n.dst].get_mpq_t();
                if(n.op==Op::input)assign(dst,row[n.a].get_mpq_t());
                else if(n.op==Op::constant)mpq_set(dst,n.value.get_mpq_t());
                else operate(n.op,dst,slots_[n.a].get_mpq_t(),slots_[n.b].get_mpq_t(),s);
            }
            std::vector<Q> out;out.reserve(plan_.output_slots().size());
            for(auto i:plan_.output_slots())out.push_back(slots_[i]);

            emit(row_index,std::move(out));++s.rows;
        }return s;
    }
public:
    Result evaluate(const Rows& rows){
        Result result;result.outputs.reserve(rows.size());
        result.stats=execute(rows,0,rows.size(),[&](std::size_t,std::vector<Q>&& row){result.outputs.push_back(std::move(row));});
        return result;
    }
    // The caller must provide a separate pre-sized output batch and exclusive
    // ownership of [lo,hi). On failure that range may be partially written.
    // A transactional caller publishes results only after all workers succeed.
    Stats evaluate_into(const Rows& rows,std::size_t lo,std::size_t hi,Rows& dst){
        if(&rows==&dst||dst.size()!=rows.size())throw std::invalid_argument("output storage");
        return execute(rows,lo,hi,[&](std::size_t i,std::vector<Q>&& row){dst[i]=std::move(row);});
    }
};
}
