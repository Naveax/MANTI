#pragma once
#include "../v68/number.hpp"
#include "../v69/batch.hpp"
#include "../v77/liveness.hpp"
namespace manti::dag81 {
using dag66::Q;using dag66::Id;using dag66::Op;using dag66::Builder;
using dag69::Rows;using dag69::Mode;using dag69::I;using dag68::Number;
struct Stats {
    Mode actual=Mode::native4;
    std::size_t native_ops=0,extended_ops=0,wide_results=0,gmp_results=0,renarrowed=0,vector_blocks=0,slots=0;
};
struct Result {Rows outputs;Stats stats;};
class Batch {
    struct Slot {
        dag69::Lanes native{};
        std::array<Number,8> extended{};
        unsigned mask=0;
        bool small(unsigned i)const noexcept{return (mask&(1u<<i))!=0;}
        Number number(unsigned i)const{return small(i)?Number::from(dag69::rational(native[i])):extended[i];}
        Q rational(unsigned i)const{return small(i)?dag69::rational(native[i]):extended[i].rational();}
        void set(unsigned i,Number n){
            auto w=n.width();
            if(w&&w<=64){
                I v=0;if(!dag69::native(n.rational(),v))throw std::logic_error("native width");
                native[i]=v;mask|=1u<<i;extended[i]=Number{};
            }else{native[i]=0;mask&=~(1u<<i);extended[i]=std::move(n);}
        }
    };
    dag77::Plan plan_;
    std::vector<Slot> slots_;
    struct Constant {bool small=false;I value=0;Number extended;};
    std::vector<Constant> constants_;
public:
    Batch(const Builder& b,const std::vector<Id>& outputs):plan_(b,outputs),slots_(plan_.stats().slots),constants_(plan_.instructions().size()){
        for(std::size_t j=0;j<constants_.size();++j){
            const auto& n=plan_.instructions()[j];if(n.op!=Op::constant)continue;
            auto& c=constants_[j];c.small=dag69::native(n.value,c.value);
            if(!c.small)c.extended=Number::from(n.value);
        }
    }
    const auto& inputs()const noexcept{return plan_.inputs();}
    const auto& plan_stats()const noexcept{return plan_.stats();}
    Result evaluate(const Rows& rows,Mode mode=Mode::native4,bool allow_isa_fallback=false){
        if(mode!=Mode::native4&&mode!=Mode::native8&&mode!=Mode::avx2&&mode!=Mode::avx512)throw std::invalid_argument("regional mode");
        auto actual=dag69::resolved(mode);
        if(actual!=mode&&!allow_isa_fallback)throw std::runtime_error("requested ISA unavailable");
        for(auto& r:rows)if(r.size()!=inputs().size())throw std::invalid_argument("input count");
        Result result;result.stats.actual=actual;result.stats.slots=slots_.size();result.outputs.resize(rows.size());
        const auto w=dag69::width(actual);
        for(std::size_t base=0;base<rows.size();){
            auto count=static_cast<unsigned>(std::min<std::size_t>(w,rows.size()-base));
            unsigned active=(1u<<count)-1;
            for(std::size_t j=0;j<plan_.instructions().size();++j){
                const auto& n=plan_.instructions()[j];Slot next;
                if(n.op==Op::input){
                    for(unsigned i=0;i<count;++i){
                        auto q=dag66::canonical(rows[base+i][n.a]);I v=0;
                        if(dag69::native(q,v)){next.native[i]=v;next.mask|=1u<<i;}
                        else next.extended[i]=Number::from(std::move(q));
                    }
                }else if(n.op==Op::constant){
                    const auto& c=constants_[j];
                    if(c.small){next.native.fill(c.value);next.mask=active;}
                    else for(unsigned i=0;i<count;++i)next.extended[i]=c.extended;
                }else{
                    const auto& a=slots_[n.a];const auto& b=slots_[n.b];
                    unsigned eligible=active&a.mask&b.mask;
                    if(eligible){
                        // Mask out nonnative and tail operands before vector arithmetic.
                        dag69::Lanes x{},y{};
                        for(unsigned i=0;i<count;++i)if(eligible&(1u<<i)){x[i]=a.native[i];y[i]=b.native[i];}
                        auto mask=dag69::block(actual,n.op,x,y,next.native);
                        next.mask=eligible&mask.valid;result.stats.vector_blocks+=mask.vectorized;
                    }
                    for(unsigned i=0;i<count;++i){
                        if(next.small(i)){++result.stats.native_ops;continue;}
                        auto v=calculate(n.op,a.number(i),b.number(i));auto width=v.width();
                        ++result.stats.extended_ops;
                        if(!width)++result.stats.gmp_results;
                        else if(width==128)++result.stats.wide_results;
                        else ++result.stats.renarrowed;
                        next.set(i,std::move(v));
                    }
                }
                // The destination can alias either operand; commit only after all lanes read.
                slots_[n.dst]=std::move(next);
            }
            for(unsigned i=0;i<count;++i){
                auto& out=result.outputs[base+i];out.reserve(plan_.output_slots().size());
                for(auto s:plan_.output_slots())out.push_back(slots_[s].rational(i));
            }
            base+=count;
        }return result;
    }
};
}
