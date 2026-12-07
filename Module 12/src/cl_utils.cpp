// cl_utils.cpp — OpenCL helper implementations
#include "cl_utils.hpp"

#include <sys/stat.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

namespace clutil {

const char* errorString(cl_int err)
{
    switch (err) {
#define E(x) case x: return #x;
        E(CL_SUCCESS) E(CL_DEVICE_NOT_FOUND) E(CL_DEVICE_NOT_AVAILABLE)
        E(CL_COMPILER_NOT_AVAILABLE) E(CL_MEM_OBJECT_ALLOCATION_FAILURE)
        E(CL_OUT_OF_RESOURCES) E(CL_OUT_OF_HOST_MEMORY)
        E(CL_PROFILING_INFO_NOT_AVAILABLE) E(CL_MEM_COPY_OVERLAP)
        E(CL_IMAGE_FORMAT_MISMATCH) E(CL_IMAGE_FORMAT_NOT_SUPPORTED)
        E(CL_BUILD_PROGRAM_FAILURE) E(CL_MAP_FAILURE)
        E(CL_MISALIGNED_SUB_BUFFER_OFFSET)
        E(CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST)
        E(CL_COMPILE_PROGRAM_FAILURE) E(CL_LINKER_NOT_AVAILABLE)
        E(CL_LINK_PROGRAM_FAILURE) E(CL_DEVICE_PARTITION_FAILED)
        E(CL_KERNEL_ARG_INFO_NOT_AVAILABLE)
        E(CL_INVALID_VALUE) E(CL_INVALID_DEVICE_TYPE) E(CL_INVALID_PLATFORM)
        E(CL_INVALID_DEVICE) E(CL_INVALID_CONTEXT) E(CL_INVALID_QUEUE_PROPERTIES)
        E(CL_INVALID_COMMAND_QUEUE) E(CL_INVALID_HOST_PTR) E(CL_INVALID_MEM_OBJECT)
        E(CL_INVALID_IMAGE_FORMAT_DESCRIPTOR) E(CL_INVALID_IMAGE_SIZE)
        E(CL_INVALID_SAMPLER) E(CL_INVALID_BINARY) E(CL_INVALID_BUILD_OPTIONS)
        E(CL_INVALID_PROGRAM) E(CL_INVALID_PROGRAM_EXECUTABLE)
        E(CL_INVALID_KERNEL_NAME) E(CL_INVALID_KERNEL_DEFINITION)
        E(CL_INVALID_KERNEL) E(CL_INVALID_ARG_INDEX) E(CL_INVALID_ARG_VALUE)
        E(CL_INVALID_ARG_SIZE) E(CL_INVALID_KERNEL_ARGS)
        E(CL_INVALID_WORK_DIMENSION) E(CL_INVALID_WORK_GROUP_SIZE)
        E(CL_INVALID_WORK_ITEM_SIZE) E(CL_INVALID_GLOBAL_OFFSET)
        E(CL_INVALID_EVENT_WAIT_LIST) E(CL_INVALID_EVENT) E(CL_INVALID_OPERATION)
        E(CL_INVALID_GL_OBJECT) E(CL_INVALID_BUFFER_SIZE) E(CL_INVALID_MIP_LEVEL)
        E(CL_INVALID_GLOBAL_WORK_SIZE) E(CL_INVALID_PROPERTY)
        E(CL_INVALID_IMAGE_DESCRIPTOR) E(CL_INVALID_COMPILER_OPTIONS)
        E(CL_INVALID_LINKER_OPTIONS) E(CL_INVALID_DEVICE_PARTITION_COUNT)
#undef E
        case -1001: return "CL_PLATFORM_NOT_FOUND_KHR (no OpenCL driver/ICD installed)";
        default: return "UNKNOWN_CL_ERROR";
    }
}

void fail(cl_int err, const char* what, const char* file, int line)
{
    std::fprintf(stderr, "\n[OpenCL error] %s (%d)\n  in: %s\n  at: %s:%d\n",
                 errorString(err), err, what, file, line);
    std::exit(EXIT_FAILURE);
}

// ---------------------------------------------------------------------------
// Platforms and devices
// ---------------------------------------------------------------------------
std::vector<cl_platform_id> platforms()
{
    cl_uint count = 0;
    cl_int err = clGetPlatformIDs(0, nullptr, &count);  // first call: just the count
    if (err == -1001 || count == 0) return {};
    CL_CHECK(err);
    std::vector<cl_platform_id> ids(count);
    CL_CHECK(clGetPlatformIDs(count, ids.data(), nullptr));
    return ids;
}

std::vector<cl_device_id> devices(cl_platform_id p, cl_device_type type)
{
    cl_uint count = 0;
    cl_int err = clGetDeviceIDs(p, type, 0, nullptr, &count);  // devices == NULL -> count
    if (err == CL_DEVICE_NOT_FOUND || count == 0) return {};
    CL_CHECK(err);
    std::vector<cl_device_id> ids(count);
    CL_CHECK(clGetDeviceIDs(p, type, count, ids.data(), nullptr));
    return ids;
}

std::string platformInfo(cl_platform_id p, cl_platform_info what)
{
    size_t size = 0;
    CL_CHECK(clGetPlatformInfo(p, what, 0, nullptr, &size));  // size query first
    std::string s(size, '\0');
    CL_CHECK(clGetPlatformInfo(p, what, size, &s[0], nullptr));
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

std::string deviceInfoStr(cl_device_id d, cl_device_info what)
{
    size_t size = 0;
    CL_CHECK(clGetDeviceInfo(d, what, 0, nullptr, &size));
    std::string s(size, '\0');
    CL_CHECK(clGetDeviceInfo(d, what, size, &s[0], nullptr));
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

std::string deviceTypeName(cl_device_type t)
{
    std::string s;
    if (t & CL_DEVICE_TYPE_CPU) s += "CPU ";
    if (t & CL_DEVICE_TYPE_GPU) s += "GPU ";
    if (t & CL_DEVICE_TYPE_ACCELERATOR) s += "ACCELERATOR ";
    if (t & CL_DEVICE_TYPE_DEFAULT) s += "DEFAULT ";
    if (s.empty()) s = "OTHER ";
    s.pop_back();
    return s;
}

static int countWords(const std::string& s)
{
    std::istringstream in(s);
    std::string w;
    int n = 0;
    while (in >> w) ++n;
    return n;
}

void printDeviceSummary(cl_device_id d)
{
    const auto mb = [](cl_ulong b) { return (unsigned long long)(b / (1024 * 1024)); };
    std::printf("      Name                 : %s\n", deviceInfoStr(d, CL_DEVICE_NAME).c_str());
    std::printf("      Type                 : %s\n",
                deviceTypeName(deviceInfo<cl_device_type>(d, CL_DEVICE_TYPE)).c_str());
    std::printf("      Vendor               : %s\n", deviceInfoStr(d, CL_DEVICE_VENDOR).c_str());
    std::printf("      Device version       : %s\n", deviceInfoStr(d, CL_DEVICE_VERSION).c_str());
    std::printf("      Driver version       : %s\n", deviceInfoStr(d, CL_DRIVER_VERSION).c_str());
    std::printf("      OpenCL C version     : %s\n",
                deviceInfoStr(d, CL_DEVICE_OPENCL_C_VERSION).c_str());
    std::printf("      Compute units        : %u @ %u MHz\n",
                deviceInfo<cl_uint>(d, CL_DEVICE_MAX_COMPUTE_UNITS),
                deviceInfo<cl_uint>(d, CL_DEVICE_MAX_CLOCK_FREQUENCY));
    std::printf("      Global memory        : %llu MB (max single alloc %llu MB)\n",
                mb(deviceInfo<cl_ulong>(d, CL_DEVICE_GLOBAL_MEM_SIZE)),
                mb(deviceInfo<cl_ulong>(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE)));
    std::printf("      Local memory         : %llu KB\n",
                (unsigned long long)(deviceInfo<cl_ulong>(d, CL_DEVICE_LOCAL_MEM_SIZE) / 1024));
    std::printf("      Constant buffer max  : %llu KB\n",
                (unsigned long long)(deviceInfo<cl_ulong>(d, CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE) / 1024));
    std::printf("      Max work-group size  : %zu\n",
                deviceInfo<size_t>(d, CL_DEVICE_MAX_WORK_GROUP_SIZE));
    std::printf("      Mem base addr align  : %u bits (%u bytes) <- sub-buffer origin alignment\n",
                deviceInfo<cl_uint>(d, CL_DEVICE_MEM_BASE_ADDR_ALIGN),
                deviceInfo<cl_uint>(d, CL_DEVICE_MEM_BASE_ADDR_ALIGN) / 8);
    std::printf("      Preferred vec width  : float%u  half%u  int%u\n",
                deviceInfo<cl_uint>(d, CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT),
                deviceInfo<cl_uint>(d, CL_DEVICE_PREFERRED_VECTOR_WIDTH_HALF),
                deviceInfo<cl_uint>(d, CL_DEVICE_PREFERRED_VECTOR_WIDTH_INT));
    const std::string ext = deviceInfoStr(d, CL_DEVICE_EXTENSIONS);
    std::printf("      Extensions           : %d (cl_khr_fp16 %s, cl_khr_fp64 %s)\n",
                countWords(ext),
                ext.find("cl_khr_fp16") != std::string::npos ? "yes" : "no",
                ext.find("cl_khr_fp64") != std::string::npos ? "yes" : "no");
}

void printPlatformsAndDevices()
{
    const auto plats = platforms();
    if (plats.empty()) {
        std::printf("No OpenCL platforms found (is an OpenCL driver / ICD installed?)\n");
        return;
    }
    std::printf("Found %zu OpenCL platform(s)\n", plats.size());
    for (size_t p = 0; p < plats.size(); ++p) {
        std::printf("\n[platform %zu] %s\n", p, platformInfo(plats[p], CL_PLATFORM_NAME).c_str());
        std::printf("  Vendor     : %s\n", platformInfo(plats[p], CL_PLATFORM_VENDOR).c_str());
        std::printf("  Version    : %s\n", platformInfo(plats[p], CL_PLATFORM_VERSION).c_str());
        std::printf("  Profile    : %s\n", platformInfo(plats[p], CL_PLATFORM_PROFILE).c_str());
        std::printf("  Extensions : %d\n",
                    countWords(platformInfo(plats[p], CL_PLATFORM_EXTENSIONS)));
        const auto devs = devices(plats[p], CL_DEVICE_TYPE_ALL);
        for (size_t d = 0; d < devs.size(); ++d) {
            std::printf("    [device %zu]\n", d);
            printDeviceSummary(devs[d]);
        }
    }
}

// ---------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------
std::string readTextFile(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "error: cannot open kernel source '%s'\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string buildLog(cl_program prog, cl_device_id dev)
{
    size_t size = 0;
    clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
    if (size <= 1) return "";
    std::string log(size, '\0');
    clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, size, &log[0], nullptr);
    while (!log.empty() && (log.back() == '\0' || log.back() == '\n')) log.pop_back();
    return log;
}

// FNV-1a: cache key = source + build options + exact device/driver.
// Binaries are device- and driver-specific, so any change must miss the cache.
static uint64_t fnv1a(const std::string& s, uint64_t h = 1469598103934665603ULL)
{
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static double msSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

BuildResult buildProgram(cl_context ctx, cl_device_id dev,
                         const std::string& source, const std::string& options,
                         bool useCache, const std::string& cacheDir, bool verbose)
{
    BuildResult r;
    const auto t0 = std::chrono::steady_clock::now();

    uint64_t key = fnv1a(source);
    key = fnv1a(options, key);
    key = fnv1a(deviceInfoStr(dev, CL_DEVICE_NAME), key);
    key = fnv1a(deviceInfoStr(dev, CL_DRIVER_VERSION), key);
    char keyHex[32];
    std::snprintf(keyHex, sizeof keyHex, "%016llx", (unsigned long long)key);
    const std::string cachePath = cacheDir + "/hrv_" + keyHex + ".bin";

    // 1) Try the binary cache: clCreateProgramWithBinary + clBuildProgram
    if (useCache) {
        std::ifstream in(cachePath, std::ios::binary);
        if (in) {
            std::vector<unsigned char> bin((std::istreambuf_iterator<char>(in)),
                                           std::istreambuf_iterator<char>());
            const unsigned char* ptr = bin.data();
            const size_t len = bin.size();
            cl_int binStatus = CL_SUCCESS, err = CL_SUCCESS;
            cl_program p = clCreateProgramWithBinary(ctx, 1, &dev, &len, &ptr, &binStatus, &err);
            if (err == CL_SUCCESS && binStatus == CL_SUCCESS &&
                clBuildProgram(p, 1, &dev, options.c_str(), nullptr, nullptr) == CL_SUCCESS) {
                r.program = p;
                r.fromCache = true;
                r.log = buildLog(p, dev);
                r.buildMs = msSince(t0);
                return r;
            }
            if (p) clReleaseProgram(p);
            std::printf("  (cached binary %s rejected, rebuilding from source)\n", cachePath.c_str());
        }
    }

    // 2) Build from source: clCreateProgramWithSource + clBuildProgram
    cl_int err = CL_SUCCESS;
    const char* src = source.c_str();
    const size_t srcLen = source.size();
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, &srcLen, &err);
    CL_CHECK_ERR(err);
    err = clBuildProgram(p, 1, &dev, options.c_str(), nullptr, nullptr);
    r.log = buildLog(p, dev);
    if (err != CL_SUCCESS) {
        std::fprintf(stderr, "\n==== clBuildProgram failed: %s ====\n%s\n==== end of build log ====\n",
                     errorString(err), r.log.c_str());
        std::exit(EXIT_FAILURE);
    }
    r.program = p;
    r.buildMs = msSince(t0);

    // 3) Save the binary: clGetProgramInfo(CL_PROGRAM_BINARY_SIZES / BINARIES)
    if (useCache) {
        size_t binSize = 0;
        CL_CHECK(clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof binSize, &binSize, nullptr));
        if (binSize > 0) {
            std::vector<unsigned char> bin(binSize);
            unsigned char* ptr = bin.data();
            CL_CHECK(clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof ptr, &ptr, nullptr));
            mkdir(cacheDir.c_str(), 0755);
            std::ofstream out(cachePath, std::ios::binary);
            if (out) {
                out.write(reinterpret_cast<const char*>(bin.data()), (std::streamsize)bin.size());
                if (verbose) std::printf("  Saved program binary (%zu bytes) -> %s\n", binSize, cachePath.c_str());
            }
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// Kernels and memory objects
// ---------------------------------------------------------------------------
std::string kernelName(cl_kernel k)
{
    size_t size = 0;
    CL_CHECK(clGetKernelInfo(k, CL_KERNEL_FUNCTION_NAME, 0, nullptr, &size));
    std::string s(size, '\0');
    CL_CHECK(clGetKernelInfo(k, CL_KERNEL_FUNCTION_NAME, size, &s[0], nullptr));
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

void printKernelInfo(cl_kernel k, cl_device_id dev)
{
    cl_uint nargs = 0;
    CL_CHECK(clGetKernelInfo(k, CL_KERNEL_NUM_ARGS, sizeof nargs, &nargs, nullptr));
    size_t wg = 0, mult = 0, compiled[3] = {0, 0, 0};
    cl_ulong lmem = 0, pmem = 0;
    CL_CHECK(clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, nullptr));
    CL_CHECK(clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                                      sizeof mult, &mult, nullptr));
    CL_CHECK(clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_COMPILE_WORK_GROUP_SIZE,
                                      sizeof compiled, compiled, nullptr));
    CL_CHECK(clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_LOCAL_MEM_SIZE, sizeof lmem, &lmem, nullptr));
    CL_CHECK(clGetKernelWorkGroupInfo(k, dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pmem, &pmem, nullptr));
    std::printf("    %-22s args=%u  maxWG=%-5zu prefMultiple=%-3zu reqdWG=(%zu,%zu,%zu)  local=%lluB private=%lluB\n",
                kernelName(k).c_str(), nargs, wg, mult, compiled[0], compiled[1], compiled[2],
                (unsigned long long)lmem, (unsigned long long)pmem);
}

void printMemObjectInfo(const char* label, cl_mem m)
{
    size_t size = 0, offset = 0;
    cl_mem_flags flags = 0;
    cl_mem parent = nullptr;
    cl_uint refs = 0;
    CL_CHECK(clGetMemObjectInfo(m, CL_MEM_SIZE, sizeof size, &size, nullptr));
    CL_CHECK(clGetMemObjectInfo(m, CL_MEM_FLAGS, sizeof flags, &flags, nullptr));
    CL_CHECK(clGetMemObjectInfo(m, CL_MEM_OFFSET, sizeof offset, &offset, nullptr));
    CL_CHECK(clGetMemObjectInfo(m, CL_MEM_ASSOCIATED_MEMOBJECT, sizeof parent, &parent, nullptr));
    CL_CHECK(clGetMemObjectInfo(m, CL_MEM_REFERENCE_COUNT, sizeof refs, &refs, nullptr));

    std::string f;
    if (flags & CL_MEM_READ_WRITE) f += "READ_WRITE|";
    if (flags & CL_MEM_READ_ONLY) f += "READ_ONLY|";
    if (flags & CL_MEM_WRITE_ONLY) f += "WRITE_ONLY|";
    if (flags & CL_MEM_ALLOC_HOST_PTR) f += "ALLOC_HOST_PTR|";
    if (flags & CL_MEM_COPY_HOST_PTR) f += "COPY_HOST_PTR|";
    if (flags & CL_MEM_USE_HOST_PTR) f += "USE_HOST_PTR|";
    if (!f.empty()) f.pop_back();

    std::printf("    %-18s size=%10zu B  offset=%9zu  %s  refs=%u  flags=%s\n", label, size, offset,
                parent ? "sub-buffer" : "buffer    ", refs, f.c_str());
}

double eventMs(cl_event e)
{
    cl_ulong start = 0, end = 0;
    CL_CHECK(clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_START, sizeof start, &start, nullptr));
    CL_CHECK(clGetEventProfilingInfo(e, CL_PROFILING_COMMAND_END, sizeof end, &end, nullptr));
    return (double)(end - start) * 1e-6;
}

}  // namespace clutil
