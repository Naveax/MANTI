#include "liveness.hpp"
#include <iostream>
#include <random>
using namespace manti::dag175;
using manti::dag66::Op;
void check(bool b,int line){if(!b)throw std::runtime_error("V175 parity line "+std::to_string(line));}
#define ck(expr) check((expr),__LINE__)
int main(){
    std::mt19937_64 rng(1020102);std::size_t checks=0,plans=0,rejects=0,native=0,gmp=0;
    mpz_class huge=1;huge<<=240;
    for(unsigned g=0;g<72;++g){
        Builder b;auto x=b.input(),y=b.input(),z=b.input(),v=b.binary(Op::mul,x,y),c=b.constant(Q(1+g%7,3+g%5)),two=b.constant(2);
        for(unsigned j=0;j<12;++j){v=b.binary(Op::add,v,c);v=b.binary(Op::div,v,two);v=b.binary(Op::sub,v,y);}
        auto xy=b.binary(Op::mul,x,y),xx=b.binary(Op::mul,x,x),cancelled=b.binary(Op::sub,z,z);
        v=b.binary(Op::add,v,cancelled);
        if(g%2)v=b.binary(Op::add,v,xx);
        if(g%3==0)v=b.binary(Op::mul,v,b.binary(Op::add,x,y));
        if(g%5==0)v=b.binary(Op::add,v,b.binary(Op::mul,xy,xy));
        auto other=b.binary(Op::add,v,xy);std::vector<Id> out=g%2?std::vector<Id>{v}:std::vector<Id>{v,other,v};
        auto p=Plan::compile(b,out);ck(bool(p));Session session(p);auto strict=Plan::compile(b,out,{},true,true,true,false);ck(bool(strict));Session control(strict);auto old=manti::dag96::Plan::compile(b,out);ck(bool(old));
        manti::dag66::Engine e(b,out);ck(p->inputs()==e.inputs());Rows rows,expected;
        for(unsigned i=0;i<128;++i){
            Q a(long(rng()%127)-63,1+i%7),d(long(rng()%127)-63,1+i%11);
            if(i%7==0)a+=Q(huge);if(i%13==0)d=manti::dag69::rational(INT64_MIN);
            if(i%17==0){a=3;d=7;}
            rows.push_back({a,d,1});e.reset(rows.back());expected.push_back(e.outputs());
            if(i%11==0){auto q=rows.back()[1].get_mpq_t();mpz_mul_si(mpq_numref(q),mpq_numref(q),-2);mpz_mul_si(mpq_denref(q),mpq_denref(q),-2);}
        }
        Stats s;ck(session.evaluate(rows,&s)==expected);ck(control.evaluate(rows)==expected);auto matched=strict->stats();ck(s.integer_slots==matched.integer_slots&&s.fraction_slots==matched.fraction_slots&&s.integer_native_slots==matched.integer_native_slots&&s.fraction_native_slots==matched.fraction_native_slots);ck(s.native_rows+s.gmp_rows==rows.size());native+=s.native_rows;gmp+=s.gmp_rows;
        checks+=rows.size()*out.size();++plans;
        Rows bad{{1,2,3}};mpz_set_ui(mpq_denref(bad[0][2].get_mpq_t()),0);
        try{session.evaluate(bad);throw std::logic_error("cancelled invalid input");}catch(const std::domain_error&){++rejects;}
        ck(session.evaluate(rows)==expected);
        std::vector<Candidate> routes;manti::dag175::append(routes,b,out);ck(routes.size()==1&&routes[0].factory()(rows)==expected);
    }
    Builder b;auto x=b.input(),y=b.input(),a=b.binary(Op::add,x,y),v=b.binary(Op::mul,a,a);
    for(unsigned i=0;i<16;++i)v=b.binary(Op::add,v,b.binary(Op::mul,x,y));
    auto p=Plan::compile(b,{v});ck(bool(p));Session session(p);ck(session.evaluate({{2,3}})==Rows{{121}});
    try{session.evaluate({{1}});throw std::logic_error("shape");}catch(const std::invalid_argument&){++rejects;}
    auto bad=b.binary(Op::div,x,y);ck(!Plan::compile(b,{b.binary(Op::mul,bad,b.constant(0))}));ck(!Plan::compile(b,{v},{1,64,4096,4,32,1000000}));
    ck(session.evaluate({}).empty());ck(native&&gmp);
    Program prog;auto x0=prog.input(0),v0=x0;
    for(unsigned i=0;i<64;++i)v0=prog.binary(Code::add,v0,prog.constant(Z(i+1)));
    prog.outputs.push_back({v0,prog.constant(Z(1))});
    Layout layout(std::move(prog));ck(layout.slots==1&&layout.aliases==63&&layout.program.arithmetic==64);
    // Explicit GMP execution: same operand twice, output pinning, stale
    // retirement records, constants, and multiple dependent branches.
    Program direct;
    auto input=direct.input(0),one=direct.constant(Z(1));
    auto first=direct.binary(Code::add,input,one);
    auto square=direct.binary(Code::mul,first,first);
    auto side=direct.binary(Code::add,square,one);
    auto combined=direct.binary(Code::mul,square,side);
    auto tail=direct.binary(Code::add,combined,one);
    direct.outputs={{square,one},{tail,one},{input,one}};
    Layout aliased(direct,true),strict_layout(direct,false);
    ck(aliased.slot[first]==aliased.slot[square]);
    ck(aliased.slot[square]!=aliased.slot[side]&&aliased.slot[square]!=aliased.slot[combined]&&aliased.slot[square]!=aliased.slot[tail]);
    ck(aliased.slots<=strict_layout.slots&&aliased.aliases>0&&strict_layout.aliases==0);
    Workspace w(aliased),control_w(strict_layout);w.prepare_inputs();control_w.prepare_inputs();
    for(unsigned i=0;i<40;++i){
        Z big=huge+i;Q q(big);std::vector<Q> row{q};
        w.gmp(row);control_w.gmp(row);
        Z sq=(big+1)*(big+1),expected=sq*(sq+1)+1;
        ck(w.output(0,false)==Q(sq)&&w.output(1,false)==Q(expected)&&w.output(2,false)==q);
        for(unsigned j=0;j<3;++j)ck(w.output(j,false)==control_w.output(j,false));
        w.clear_inputs();control_w.clear_inputs();checks+=6;
    }
    // Native output pinning, repeated operand alias, overflow followed by
    // fresh small row, and large noncanonical rationals.
    Layout native_full(direct,true,false);
    ck(aliased.native_slots<native_full.native_slots);
    Workspace nw(aliased),fw(native_full);
    nw.prepare_inputs();fw.prepare_inputs();
#if defined(__SIZEOF_INT128__)
    for(unsigned i=0;i<100;++i){
        Q q=long(i)-50;std::vector<Q> row{q};
        ck(nw.native(row)&&fw.native(row));
        Z z=q.get_num(),sq=(z+1)*(z+1),expect=sq*(sq+1)+1;
        ck(nw.output(0,true)==Q(sq)&&nw.output(1,true)==Q(expect)&&nw.output(2,true)==q);
        for(unsigned j=0;j<3;++j)ck(nw.output(j,true)==fw.output(j,true));
        // This fits signed64 input but overflows signed128 in combined.
        Q large=manti::dag69::rational(INT64_MAX);std::vector<Q> over{large};
        ck(!nw.native(over)&&!fw.native(over));
        nw.gmp(over);fw.gmp(over);
        for(unsigned j=0;j<3;++j)ck(nw.output(j,false)==fw.output(j,false));
        nw.clear_inputs();fw.clear_inputs();checks+=9;
    }
#endif
    // The denominator constant 1 remains pinned while the accumulator
    // and the current addend are live: three slots, not two.
    ck(layout.native_slots==3);
#if defined(__SIZEOF_INT128__)
    Workspace chain(layout);chain.prepare_inputs();
    ck(chain.native({Q(7)}));ck(chain.output(0,true)==Q(2087));
#endif
    std::cout<<"chain_native_slots="<<layout.native_slots<<" chain_native_nodes="<<layout.program.nodes.size()<<"\n";
    // Explicit decoded GMP and matched interpreter tests. Negative small
    // constants, wide constants, input rebinding, aliased square and output.
    Program gp;auto a0=gp.input(0),b0=gp.input(2),neg=gp.constant(Z(-17)),wide=gp.constant(huge),unit=gp.constant(Z(1));
    auto a1=gp.binary(Code::mul,a0,neg),a2=gp.binary(Code::add,a1,b0);
    auto a3=gp.binary(Code::mul,a2,wide),a4=gp.binary(Code::mul,a3,a3);
    gp.outputs={{a2,unit},{a4,unit},{b0,unit}};
    Layout decoded(gp,true,true,true),plain(gp,true,true,false);
    Workspace dws(decoded),pws(plain);dws.prepare_inputs();pws.prepare_inputs();
    for(unsigned i=0;i<64;++i){
        // Fresh row allocation at each iteration; poison previous storage
        // via normal destruction and replace inputs, including 4096-bit.
        Z aa=1;aa<<=(i%2?4096:1024);aa+=i;
        Z bb=Z(i)-32;std::vector<Q> row{Q(aa),Q(bb)};
        dws.gmp(row);pws.gmp(row);
        Z av=aa*(-17)+bb,prod=av*huge,expect=prod*prod;
        ck(dws.output(0,false)==Q(av)&&dws.output(1,false)==Q(expect)&&dws.output(2,false)==Q(bb));
        for(unsigned j=0;j<3;++j)ck(dws.output(j,false)==pws.output(j,false));
        dws.clear_inputs();pws.clear_inputs();checks+=6;
    }
#if defined(__SIZEOF_INT128__)
    // Independent GMP canonicalization, unsigned-word boundary, signs,
    // zero numerator and signed128 minimum. Rejected fast-path outputs
    // must remain unchanged (caller uses existing wide fallback).
    using W=manti::dag102::W;using U=manti::dag102::U;
    const W low=-(W(1)<<126)-(W(1)<<126),high=(W(1)<<126)-1+(W(1)<<126);
    const W word=static_cast<W>(std::numeric_limits<unsigned long>::max());
    const std::vector<W> vals{0,1,-1,2,-2,63,-63,word,-word,word+1,-word-1,low,high};
    std::size_t word_checks=0,word_fallback=0;
    auto verify_fraction=[&](W n,W d){
        Q actual(7,11);
        const bool used=manti::dag160::reduce_word_fraction(actual.get_mpq_t(),n,d);
        const U an=n<0?U(0)-static_cast<U>(n):static_cast<U>(n);
        const U ad=d<0?U(0)-static_cast<U>(d):static_cast<U>(d);
        const bool eligible=d!=0&&an<=static_cast<U>(word)&&ad<=static_cast<U>(word);
        ck(used==eligible);
        if(used){
            Q expected;
            manti::dag102::set_w(mpq_numref(expected.get_mpq_t()),n);
            manti::dag102::set_w(mpq_denref(expected.get_mpq_t()),d);
            expected.canonicalize();
            ck(actual==expected&&mpz_sgn(mpq_denref(actual.get_mpq_t()))>0);++word_checks;
        }else{ck(actual==Q(7,11));++word_fallback;}
    };
    for(auto n:vals)for(auto d:vals)verify_fraction(n,d);
    std::mt19937_64 fraction_rng(1600101);
    for(unsigned i=0;i<8192;++i){
        W n=static_cast<W>(fraction_rng()),d=static_cast<W>(fraction_rng());
        if(i&1)n=-n;if(i&2)d=-d;
        verify_fraction(n,d);
    }
    ck(word_checks>0&&word_fallback>0);
    std::cout<<"word_checks="<<word_checks<<" word_fallback="<<word_fallback<<"\n";
    // End-to-end word path used, disabled path never counted, native
    // wide overflow continues through exact GMP as in previous tests.
    Builder rb;auto rx=rb.input(),ry=rb.input();
    // V96 requires a strict arithmetic-count reduction; a single
    // (x+y)/6 is correctly rejected (estimated 3 >= original 2).
    auto rv=rb.binary(Op::add,rx,ry);
    const auto six=rb.constant(6);
    for(unsigned j=0;j<4;++j)rv=rb.binary(Op::div,rv,six);
    auto rp=Plan::compile(rb,{rv}),rc=Plan::compile(rb,{rv},{},true,true,true,false);
    ck(bool(rp)&&bool(rc));Session rw(rp),cw(rc);
    Rows rr{{2,4},{-7,3},{Q(1,3),Q(-1,5)},{0,0}};
    Stats re,ce;
    auto actual_rows=rw.evaluate(rr,&re);ck(actual_rows==cw.evaluate(rr,&ce));
    manti::dag66::Engine reference(rb,{rv});
    for(std::size_t i=0;i<rr.size();++i){reference.reset(rr[i]);ck(actual_rows[i]==reference.outputs());}
    ck(re.native_reduced==rr.size()&&ce.native_reduced==0);
#endif

    // Wide/word native and GMP word denominator: exact independent oracle.
    std::size_t norm_cases=0,wide_cases=0,gmp_cases=0;
    std::mt19937_64 norm_rng(1750101);
    for(unsigned i=0;i<4096;++i){
        Z num=1;num<<=(i%3==0?4096:i%3==1?128:63);
        num+=norm_rng();if(i&1)num=-num;
        Z den=Z(static_cast<unsigned long>(norm_rng()));if(i%7==0)den=1;
        if(den==0)den=1;if(i&2)den=-den;
        Q actual(num,den),expected(num,den);expected.canonicalize();
        ck(reduce_gmp_word(actual.get_mpq_t()));ck(actual==expected);++gmp_cases;
        Q reject(num,den);mpz_mul_2exp(mpq_denref(reject.get_mpq_t()),mpq_denref(reject.get_mpq_t()),129);
        Z oldn=reject.get_num(),oldd=reject.get_den();ck(!reduce_gmp_word(reject.get_mpq_t()));
        ck(reject.get_num()==oldn&&reject.get_den()==oldd);
    }
#if defined(__SIZEOF_INT128__)
    using W=manti::dag102::W;using U=manti::dag102::U;
    const W low175=-(W(1)<<126)-(W(1)<<126);
    for(unsigned i=0;i<4096;++i){
        W num=(W(1)<<96)+W(norm_rng());if(i&1)num=-num;if(i%11==0)num=low175;
        W den=W(norm_rng());if(i%7==0)den=1;if(den==0)den=1;if(i&2)den=-den;
        Q actual(7,11),expected;manti::dag102::set_w(mpq_numref(expected.get_mpq_t()),num);manti::dag102::set_w(mpq_denref(expected.get_mpq_t()),den);expected.canonicalize();
        const bool eligible=magnitude(num)>std::numeric_limits<unsigned long>::max()&&magnitude(den)<=std::numeric_limits<unsigned long>::max();
        ck(reduce_wide_word(actual.get_mpq_t(),num,den)==eligible);
        if(eligible){ck(actual==expected);++wide_cases;}else ck(actual==Q(7,11));
    }
    Q untouched(7,11);ck(!reduce_wide_word(untouched.get_mpq_t(),low175,0)&&untouched==Q(7,11));
#endif
    for(unsigned kind=0;kind<3;++kind)for(unsigned i=0;i<128;++i){
        Q x(long(i)-64,1+i%7),y(2-long(i),1+i%11);
        x.canonicalize();y.canonicalize();
        if(i%2==0)x+=Q(huge);Q expected=(x*y+4095*(Q(1,3)-2*y))/4096;
        if(kind==1)expected*=x+y;if(kind==2)expected+=x*x*y*y;
        auto actual=direct_integer_formula(x,y,kind);
        if(actual!=expected){std::cerr<<"formula kind="<<kind<<" case="<<i<<" x="<<x<<" y="<<y<<" got="<<actual<<" expected="<<expected<<'\n';}
        ck(actual==expected);
        Q rx=x,ry=y;
        mpz_mul_si(mpq_numref(rx.get_mpq_t()),mpq_numref(rx.get_mpq_t()),-6);
        mpz_mul_si(mpq_denref(rx.get_mpq_t()),mpq_denref(rx.get_mpq_t()),-6);
        mpz_mul_ui(mpq_numref(ry.get_mpq_t()),mpq_numref(ry.get_mpq_t()),10);
        mpz_mul_ui(mpq_denref(ry.get_mpq_t()),mpq_denref(ry.get_mpq_t()),10);
        ck(direct_integer_formula(rx,ry,kind)==expected);++norm_cases;
    }
    Q zero_den(7,11);mpz_set_ui(mpq_denref(zero_den.get_mpq_t()),0);ck(!reduce_gmp_word(zero_den.get_mpq_t()));
    std::cout<<"wide_word_cases="<<wide_cases<<" gmp_word_cases="<<gmp_cases<<" direct_formula_cases="<<norm_cases<<"\n";
    auto st=p->stats();ck(st.integer_slots<=st.integer_ops&&st.fraction_slots<=st.fraction_ops);
    std::cout<<"chain_slots="<<layout.slots<<" chain_ops=64\n";
    std::cout<<"checks="<<checks<<" plans="<<plans<<" native_rows="<<native<<" gmp_rows="<<gmp<<" rejects="<<rejects<<"\n";
}
