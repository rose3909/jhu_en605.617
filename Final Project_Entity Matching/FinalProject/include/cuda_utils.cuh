#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
inline void check(cudaError_t e,const char* what){if(e!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));}
#define CUDA(x) check((x),#x)
template<class T> struct Device {
 T* p=nullptr; explicit Device(size_t n=0){if(n)CUDA(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));} ~Device(){if(p)cudaFree(p);} Device(const Device&)=delete;Device& operator=(const Device&)=delete;
};
template<class T> struct Pinned {T* p=nullptr;explicit Pinned(size_t n=0){if(n)CUDA(cudaMallocHost(reinterpret_cast<void**>(&p),n*sizeof(T)));}~Pinned(){if(p)cudaFreeHost(p);}Pinned(const Pinned&)=delete;};
struct Stream {cudaStream_t s{};Stream(){CUDA(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}~Stream(){cudaStreamDestroy(s);}Stream(const Stream&)=delete;};
struct Event {cudaEvent_t e{};Event(){CUDA(cudaEventCreate(&e));}~Event(){cudaEventDestroy(e);}Event(const Event&)=delete;void mark(cudaStream_t s=0){CUDA(cudaEventRecord(e,s));} };
inline double elapsed(Event& a,Event& b){CUDA(cudaEventSynchronize(b.e));float x;CUDA(cudaEventElapsedTime(&x,a.e,b.e));return x;}
