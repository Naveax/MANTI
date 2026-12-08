#include "manti/calibration_policy.hpp"
#include <stdexcept>
#include <limits>
#include <iostream>
int main(){
 using namespace manti;CalibrationPolicy p{0.05,1000,5};
 auto ck=[](bool v){if(!v)throw std::runtime_error("policy");};
 ck(calibration_accept(10,8,100,10,p));ck(!calibration_accept(10,9.8,0,10,p));ck(!calibration_accept(10,8,200,10,p));
 ck(!calibration_accept(10,8,201,10,p));ck(!calibration_accept(0,0,0,10,p));ck(!calibration_accept(10,11,0,10,p));
 ck(!calibration_accept(10,8,0,0,p));ck(!calibration_accept(10,std::numeric_limits<double>::quiet_NaN(),0,10,p));
 p.expected_frames=0;ck(!calibration_accept(10,8,0,10,p));p.expected_frames=1000;p.min_gain=-1;ck(!calibration_accept(10,8,0,10,p));
 std::cout<<"policy_checks=10\n";
}
