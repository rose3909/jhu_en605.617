// cl_utils.hpp — small helpers around the OpenCL C API
#pragma once

#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <string>
#include <vector>

// Abort with a readable message if an OpenCL call fails.
#define CL_CHECK(expr)                                                        \
    do {                                                                      \
        cl_int err_ = (expr);                                                 \
        if (err_ != CL_SUCCESS) clutil::fail(err_, #expr, __FILE__, __LINE__); \
    } while (0)

// For calls that return an object and report errors through an out-param.
#define CL_CHECK_ERR(err)                                                     \
    do {                                                                      \
        if ((err) != CL_SUCCESS) clutil::fail((err), "errcode_ret", __FILE__, __LINE__); \
    } while (0)

namespace clutil {

const char* errorString(cl_int err);
[[noreturn]] void fail(cl_int err, const char* what, const char* file, int line);

// ---- Platform / device queries -------------------------------------------
std::vector<cl_platform_id> platforms();
std::vector<cl_device_id> devices(cl_platform_id p, cl_device_type type);
std::string platformInfo(cl_platform_id p, cl_platform_info what);
std::string deviceInfoStr(cl_device_id d, cl_device_info what);

template <typename T>
T deviceInfo(cl_device_id d, cl_device_info what)
{
    T v{};
    CL_CHECK(clGetDeviceInfo(d, what, sizeof(T), &v, nullptr));
    return v;
}

std::string deviceTypeName(cl_device_type t);
void printPlatformsAndDevices();               // --list
void printDeviceSummary(cl_device_id d);

// ---- Programs -------------------------------------------------------------
struct BuildResult {
    cl_program program = nullptr;
    bool fromCache = false;
    double buildMs = 0.0;
    std::string log;
};

std::string readTextFile(const std::string& path);
std::string buildLog(cl_program prog, cl_device_id dev);

// Builds from a cached binary when useCache is set and a matching binary
// exists; otherwise builds from source (and stores the binary if useCache).
BuildResult buildProgram(cl_context ctx, cl_device_id dev,
                         const std::string& source, const std::string& options,
                         bool useCache, const std::string& cacheDir, bool verbose);

// ---- Kernels / memory -----------------------------------------------------
std::string kernelName(cl_kernel k);
void printKernelInfo(cl_kernel k, cl_device_id dev);
void printMemObjectInfo(const char* label, cl_mem m);

// Profiling time of an event in milliseconds (needs CL_QUEUE_PROFILING_ENABLE).
double eventMs(cl_event e);

}  // namespace clutil
