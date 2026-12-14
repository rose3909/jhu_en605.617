#include "entity.hpp"
#include <stdexcept>
Result gpu_match(const Dataset&,const Candidates&,const Options&,bool){throw std::runtime_error("CPU-only build: use --mode cpu or build with nvcc");}
std::string gpu_info(){return "CPU-only development build";}
