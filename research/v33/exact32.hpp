#pragma once
#include <gmpxx.h>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <cstdint>
#include <limits>
#include <string>
using U=__uint128_t;
using Z=mpz_class;
using S=size_t;
struct Node{char op; S a,b;}; // I= input bound a; S=shift right b; +,* ,^,&,D=abs difference
inline S addbound(S a,S b){if(a>std::numeric_limits<S>::max()-b)throw std::overflow_error("bound");return a+b;}
inline S bits(const Z& z){return z==0?0:mpz_sizeinbase(z.get_mpz_t(),2);}
inline U narrow(const Z&z){U r=0;S n=0;if(z<0||bits(z)>128)throw std::overflow_error("narrow");mpz_export(&r,&n,-1,sizeof(r),0,0,z.get_mpz_t());return r;}
inline void widen(Z&z,U r){mpz_import(z.get_mpz_t(),1,-1,sizeof(r),0,0,&r);}
struct Graph{
 std::vector<Node> nodes;std::vector<S> bounds,inputs;
 explicit Graph(std::vector<Node> ns):nodes(std::move(ns)){
 for(S i=0;i<nodes.size();i++){auto n=nodes[i];S b=0;if(n.op=='I'){b=n.a;inputs.push_back(i);}else{if(n.a>=i||(n.op!='S'&&n.b>=i))throw std::invalid_argument("dependency");S x=bounds[n.a],y=n.op=='S'?0:bounds[n.b];switch(n.op){case '+':b=x&&y?addbound(std::max(x,y),1):std::max(x,y);break;case '*':b=x&&y?addbound(x,y):0;break;case '^':case 'D':b=std::max(x,y);break;case '&':b=std::min(x,y);break;case 'S':b=x>n.b?x-n.b:0;break;default:throw std::invalid_argument("operation");}}bounds.push_back(b);}}
 void validate(const std::vector<Z>&v)const{if(v.size()!=inputs.size())throw std::invalid_argument("input count");for(S j=0;j<v.size();j++)if(v[j]<0||bits(v[j])>bounds[inputs[j]])throw std::invalid_argument("input bound");}
};
template<class T>inline T calc(char op,T a,T b,S shift){switch(op){case '+':return a+b;case '*':return a*b;case '^':return a^b;case '&':return a&b;case 'D':return a>=b?a-b:b-a;case 'S':return shift>=sizeof(T)*8?0:a>>shift;default:throw std::logic_error("op");}}
inline void calcZ(Z& o,char op,const Z&a,const Z&b,S shift){switch(op){case '+':mpz_add(o.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());break;case '*':mpz_mul(o.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());break;case '^':mpz_xor(o.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());break;case '&':mpz_and(o.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());break;case 'D':mpz_sub(o.get_mpz_t(),a.get_mpz_t(),b.get_mpz_t());mpz_abs(o.get_mpz_t(),o.get_mpz_t());break;case 'S':mpz_fdiv_q_2exp(o.get_mpz_t(),a.get_mpz_t(),shift);break;default:throw std::logic_error("op");}}
struct Engine{
 const Graph&g;struct Slot{unsigned kind;S idx;};std::vector<Slot>slots;std::vector<uint64_t>v64;std::vector<U>v128;std::vector<Z>big;std::vector<unsigned>exec;Z ta,tb,tr;int threshold;
 Engine(const Graph& gg,int t):g(gg),threshold(t){if(t< -1||t>128)throw std::invalid_argument("threshold");for(S b:g.bounds){if(t>=0&&!b)slots.push_back({0,0});else if(t>=0&&b<=S(t)&&b<=64){slots.push_back({1,v64.size()});v64.push_back(0);}else if(t>=0&&b<=S(t)){slots.push_back({2,v128.size()});v128.push_back(0);}else{slots.push_back({3,big.size()});big.emplace_back(0);}}
 for(S i=0;i<g.nodes.size();i++){auto n=g.nodes[i];unsigned k=slots[i].kind;if(n.op!='I'&&k){k=std::max(k,slots[n.a].kind);if(n.op!='S')k=std::max(k,slots[n.b].kind);}exec.push_back(k);}}
 U get(S i)const{auto s=slots[i];return s.kind==0?0:s.kind==1?U(v64[s.idx]):v128[s.idx];} // only native
 const Z& getz(S i,Z& tmp)const{auto s=slots[i];if(s.kind==3)return big[s.idx];widen(tmp,get(i));return tmp;}
 void put(S i,U x){auto s=slots[i];if(s.kind==1)v64[s.idx]=uint64_t(x);else if(s.kind==2)v128[s.idx]=x;}
 void setz(S i,const Z&x){auto s=slots[i];if(s.kind==3)big[s.idx]=x;else if(s.kind)put(i,narrow(x));}
 void run(const std::vector<Z>&in){g.validate(in);run_prevalidated(in);}
 void run_prevalidated(const std::vector<Z>&in){S j=0;for(S i=0;i<g.nodes.size();i++){auto n=g.nodes[i];auto s=slots[i];if(n.op=='I'){setz(i,in[j++]);continue;}unsigned k=exec[i];if(!k)continue;if(k==1)put(i,calc<uint64_t>(n.op,uint64_t(get(n.a)),n.op=='S'?0:uint64_t(get(n.b)),n.b));else if(k==2)put(i,calc<U>(n.op,get(n.a),n.op=='S'?0:get(n.b),n.b));else{const Z&a=getz(n.a,ta);const Z&b=n.op=='S'?tb:getz(n.b,tb);if(s.kind==3)calcZ(big[s.idx],n.op,a,b,n.b);else{calcZ(tr,n.op,a,b,n.b);put(i,narrow(tr));}}}}
 Z value(S i)const{auto s=slots.at(i);if(s.kind==3)return big[s.idx];Z z;widen(z,get(i));return z;}
 S payload()const{return v64.size()*8+v128.size()*16+big.size()*sizeof(Z);} // excludes GMP limbs and metadata
};
