// main.cpp — Adding Years HRV Engine
//
// Generates N nights of synthetic overnight RR-interval data, then uses OpenCL
// to (1) correct ectopic-beat artifacts, (2) reduce each night to HRV metrics
// (RMSSD, SDNN, pNN50, resting HR) with scalar / float4 / float16 / half-storage
// kernels, and (3) score each night against a rolling personal baseline as
// RECOVERED / normal / STRAINED. Each night lives in its own sub-buffer of one
// big parent buffer; the same kernels can also run batched over the parent.
//
// Run with --help for options.

#include "cl_utils.hpp"
#include "hrv_model.hpp"

#include <limits.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using clutil::eventMs;

namespace {

// ---------------------------------------------------------------------------
// Command-line options
// ---------------------------------------------------------------------------
struct Options {
    bool list = false, help = false, verify = false, verbose = false, cache = false;
    int platform = -1, device = -1;
    std::string type = "gpu";
    bool typeExplicit = false;

    hrv::GenConfig gen;
    int window = 7;
    float zRecover = 0.5f, zStrain = -1.0f, hrStrain = 3.0f;
    float pnnMs = 50.0f, artifactTol = 0.20f;

    std::vector<std::string> variants{"vec4"};
    std::vector<std::string> modes{"subbuffer"};
    int wg = 256;
    int repeat = 1;

    std::string buildOpts, kernelFile, cacheDir, csvPath, tracePath;
    int traceSamples = 64;
    int show = 14;
};

void usage(const char* prog)
{
    std::printf(
        "Adding Years HRV Engine — OpenCL heart-rate-variability analyzer\n\n"
        "Usage: %s [options]\n\n"
        "Device selection\n"
        "  --list                 list all OpenCL platforms/devices and exit\n"
        "  --platform N           platform index (default: first with a matching device)\n"
        "  --device N             device index within the platform (default 0)\n"
        "  --type T               gpu | cpu | accel | all   (default gpu, falls back to any)\n\n"
        "Synthetic data\n"
        "  --days N               nights to simulate (default 90)\n"
        "  --samples N            RR intervals (beats) per night (default 8192)\n"
        "  --seed N               RNG seed (default 42)\n"
        "  --artifact-rate F      ectopic-beat probability per beat (default 0.002)\n"
        "  --strain-prob F        probability of a strain day (default 0.08)\n\n"
        "Analysis\n"
        "  --window N             rolling baseline length in nights (default 7)\n"
        "  --z-recover F          z-score above which a night is RECOVERED (default 0.5)\n"
        "  --z-strain F           z-score below which a night is STRAINED (default -1.0)\n"
        "  --hr-strain F          resting-HR rise (bpm) that flags strain (default 3.0)\n"
        "  --pnn-ms F             pNN threshold in ms, compiled in with -D (default 50)\n"
        "  --artifact-tol F       artifact tolerance vs median, compiled in with -D (default 0.20)\n\n"
        "Execution\n"
        "  --variant LIST         scalar,vec4,vec16,half4 or 'all' (default vec4)\n"
        "  --mode LIST            subbuffer,batched or 'both' (default subbuffer)\n"
        "  --wg N                 work-group size for the stats kernels, power of 2 (default 256)\n"
        "  --repeat N             repeat each run N times and average timings (default 1)\n"
        "  --build-opts \"...\"     extra clBuildProgram options, e.g. \"-cl-fast-relaxed-math\"\n"
        "  --kernel-file PATH     OpenCL C source (default: hrv.cl next to the executable)\n"
        "  --cache                load/save the compiled program binary (clCreateProgramWithBinary)\n"
        "  --cache-dir PATH       binary cache directory (default: cache/ next to the executable)\n\n"
        "Output\n"
        "  --verify               compare every run against the CPU reference\n"
        "  --show N               nights to print in the report (default 14, 0 = none)\n"
        "  --csv PATH             write per-night metrics as CSV\n"
        "  --trace PATH           write the first K cleaned beats of every night as CSV\n"
        "                         (read back with clEnqueueReadBufferRect)\n"
        "  --trace-samples K      beats per night for --trace (default 64)\n"
        "  --verbose              print build log, kernel and memory-object details\n"
        "  --help                 show this help\n",
        prog);
}

std::vector<std::string> splitList(const std::string& s)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}

[[noreturn]] void argError(const std::string& msg)
{
    std::fprintf(stderr, "error: %s (see --help)\n", msg.c_str());
    std::exit(2);
}

bool isPow2(int v) { return v > 0 && (v & (v - 1)) == 0; }

Options parseArgs(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) argError("missing value for " + a);
            return argv[++i];
        };
        auto nextInt = [&]() {
            const std::string value = next();
            errno = 0;
            char* end = nullptr;
            const long parsed = std::strtol(value.c_str(), &end, 10);
            if (errno || end == value.c_str() || *end != '\0' || parsed < INT_MIN || parsed > INT_MAX)
                argError(a + " requires a valid integer, got '" + value + "'");
            return static_cast<int>(parsed);
        };
        auto nextF = [&]() {
            const std::string value = next();
            errno = 0;
            char* end = nullptr;
            const float parsed = std::strtof(value.c_str(), &end);
            if (errno || end == value.c_str() || *end != '\0' || !std::isfinite(parsed))
                argError(a + " requires a finite number, got '" + value + "'");
            return parsed;
        };

        if (a == "--help" || a == "-h") o.help = true;
        else if (a == "--list") o.list = true;
        else if (a == "--verify") o.verify = true;
        else if (a == "--verbose" || a == "-v") o.verbose = true;
        else if (a == "--cache") o.cache = true;
        else if (a == "--platform") o.platform = nextInt();
        else if (a == "--device") o.device = nextInt();
        else if (a == "--type") { o.type = next(); o.typeExplicit = true; }
        else if (a == "--days") o.gen.days = nextInt();
        else if (a == "--samples") o.gen.samples = nextInt();
        else if (a == "--seed") {
            const std::string value = next();
            errno = 0;
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(value.c_str(), &end, 10);
            if (errno || value.empty() || value[0] == '-' || end == value.c_str() || *end != '\0' || parsed > UINT32_MAX)
                argError("--seed must be an unsigned 32-bit integer");
            o.gen.seed = static_cast<uint32_t>(parsed);
        }
        else if (a == "--artifact-rate") o.gen.artifactRate = nextF();
        else if (a == "--strain-prob") o.gen.strainProb = nextF();
        else if (a == "--window") o.window = nextInt();
        else if (a == "--z-recover") o.zRecover = nextF();
        else if (a == "--z-strain") o.zStrain = nextF();
        else if (a == "--hr-strain") o.hrStrain = nextF();
        else if (a == "--pnn-ms") o.pnnMs = nextF();
        else if (a == "--artifact-tol") o.artifactTol = nextF();
        else if (a == "--variant") {
            const std::string v = next();
            o.variants = (v == "all") ? std::vector<std::string>{"scalar", "vec4", "vec16", "half4"}
                                      : splitList(v);
        } else if (a == "--mode") {
            const std::string v = next();
            o.modes = (v == "both") ? std::vector<std::string>{"subbuffer", "batched"} : splitList(v);
        }
        else if (a == "--wg") o.wg = nextInt();
        else if (a == "--repeat") o.repeat = nextInt();
        else if (a == "--build-opts") o.buildOpts = next();
        else if (a == "--kernel-file") o.kernelFile = next();
        else if (a == "--cache-dir") o.cacheDir = next();
        else if (a == "--csv") o.csvPath = next();
        else if (a == "--trace") o.tracePath = next();
        else if (a == "--trace-samples") o.traceSamples = nextInt();
        else if (a == "--show") o.show = nextInt();
        else argError("unknown option '" + a + "'");
    }

    if (o.gen.days < 1 || o.gen.days > 20000) argError("--days must be in [1, 20000]");
    if (o.gen.samples < 64) argError("--samples must be >= 64");
    if (o.window < 1) argError("--window must be >= 1");
    if (o.platform < -1 || o.device < -1) argError("--platform and --device must be >= 0 when supplied");
    if (o.gen.artifactRate < 0.0f || o.gen.artifactRate > 1.0f) argError("--artifact-rate must be in [0, 1]");
    if (o.gen.strainProb < 0.0f || o.gen.strainProb > 1.0f) argError("--strain-prob must be in [0, 1]");
    if (o.artifactTol <= 0.0f || o.artifactTol >= 1.0f) argError("--artifact-tol must be between 0 and 1");
    if (o.pnnMs <= 0.0f) argError("--pnn-ms must be positive");
    if (o.hrStrain < 0.0f) argError("--hr-strain must be non-negative");
    if (o.zRecover <= o.zStrain) argError("--z-recover must exceed --z-strain");
    if (o.show < 0) argError("--show must be non-negative");
    if (o.gen.samples > 10000000) argError("--samples must be <= 10000000");
    if (!isPow2(o.wg)) argError("--wg must be a power of two");
    if (o.repeat < 1) argError("--repeat must be >= 1");
    if (o.traceSamples < 1 || o.traceSamples > o.gen.samples) argError("--trace-samples must be in [1, samples]");
    for (const auto& v : o.variants)
        if (v != "scalar" && v != "vec4" && v != "vec16" && v != "half4") argError("unknown variant '" + v + "'");
    for (const auto& m : o.modes)
        if (m != "subbuffer" && m != "batched") argError("unknown mode '" + m + "'");
    if (o.variants.empty() || o.modes.empty()) argError("empty --variant or --mode list");
    return o;
}

std::string executableDir(const char* argv0)
{
    char buf[PATH_MAX];
    if (realpath(argv0, buf)) {
        std::string p(buf);
        const size_t slash = p.find_last_of('/');
        return slash == std::string::npos ? "." : p.substr(0, slash);
    }
    return ".";
}

bool fileExists(const std::string& p)
{
    struct stat st;
    return stat(p.c_str(), &st) == 0;
}

size_t roundUp(size_t v, size_t m) { return (v + m - 1) / m * m; }

double nowMs()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

void CL_CALLBACK contextNotify(const char* errinfo, const void*, size_t, void*)
{
    std::fprintf(stderr, "[context notify] %s\n", errinfo);
}

cl_uint contextRefCount(cl_context ctx)
{
    cl_uint refs = 0;
    CL_CHECK(clGetContextInfo(ctx, CL_CONTEXT_REFERENCE_COUNT, sizeof refs, &refs, nullptr));
    return refs;
}

template <typename T>
void setArg(cl_kernel k, cl_uint idx, const T& v)
{
    CL_CHECK(clSetKernelArg(k, idx, sizeof(T), &v));
}

// ---------------------------------------------------------------------------
// Run bookkeeping
// ---------------------------------------------------------------------------
struct Timings {
    double reset = 0, copy = 0, clean = 0, pack = 0, stats = 0, classify = 0, wall = 0;
    double kernels() const { return clean + pack + stats + classify; }
};

struct RunResult {
    std::string variant, mode;
    size_t wg = 0, launches = 0;
    Timings t;
    std::vector<cl_float8> metrics;
    std::vector<cl_int> status, artifacts;
    bool verified = false, pass = true;
};

}  // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // keep stdout/stderr ordered in logs
    Options opt = parseArgs(argc, argv);
    if (opt.help) { usage(argv[0]); return 0; }
    if (opt.list) { clutil::printPlatformsAndDevices(); return 0; }

    const std::string exeDir = executableDir(argv[0]);
    if (opt.kernelFile.empty()) {
        opt.kernelFile = exeDir + "/hrv.cl";
        if (!fileExists(opt.kernelFile)) opt.kernelFile = exeDir + "/../kernels/hrv.cl";
    }
    if (opt.cacheDir.empty()) opt.cacheDir = exeDir + "/cache";

    std::printf("=====================================================================\n");
    std::printf(" Adding Years HRV Engine  —  OpenCL overnight HRV analysis\n");
    std::printf("=====================================================================\n");

    // -----------------------------------------------------------------------
    // 1. Platform + device selection (clGetPlatformIDs / clGetDeviceIDs)
    // -----------------------------------------------------------------------
    cl_device_type wantType = CL_DEVICE_TYPE_GPU;
    if (opt.type == "cpu") wantType = CL_DEVICE_TYPE_CPU;
    else if (opt.type == "accel") wantType = CL_DEVICE_TYPE_ACCELERATOR;
    else if (opt.type == "all") wantType = CL_DEVICE_TYPE_ALL;
    else if (opt.type != "gpu") argError("unknown --type '" + opt.type + "'");

    const auto plats = clutil::platforms();
    if (plats.empty()) {
        std::fprintf(stderr, "error: no OpenCL platforms found. Install an OpenCL driver/ICD "
                             "(e.g. NVIDIA, AMD, Intel, or POCL for CPUs).\n");
        return 1;
    }
    if (opt.platform >= (int)plats.size()) argError("--platform out of range (use --list)");

    auto pickDevice = [&](cl_device_type t, cl_platform_id& outP, cl_device_id& outD) {
        for (size_t p = 0; p < plats.size(); ++p) {
            if (opt.platform >= 0 && (int)p != opt.platform) continue;
            const auto devs = clutil::devices(plats[p], t);
            if (devs.empty()) continue;
            const int idx = opt.device < 0 ? 0 : opt.device;
            if (idx >= (int)devs.size()) argError("--device out of range for that platform (use --list)");
            outP = plats[p];
            outD = devs[idx];
            return true;
        }
        return false;
    };

    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    if (!pickDevice(wantType, platform, device)) {
        if (opt.typeExplicit) {
            std::fprintf(stderr, "error: no OpenCL device of type '%s' found (use --list)\n", opt.type.c_str());
            return 1;
        }
        std::printf("No GPU found — falling back to any available OpenCL device.\n");
        if (!pickDevice(CL_DEVICE_TYPE_ALL, platform, device)) {
            std::fprintf(stderr, "error: no OpenCL devices found\n");
            return 1;
        }
    }

    std::printf("\n[1] Platform: %s (%s)\n", clutil::platformInfo(platform, CL_PLATFORM_NAME).c_str(),
                clutil::platformInfo(platform, CL_PLATFORM_VERSION).c_str());
    std::printf("    Device:\n");
    clutil::printDeviceSummary(device);

    // -----------------------------------------------------------------------
    // 2. Context (+ retain/release demo) and a profiling command-queue
    // -----------------------------------------------------------------------
    cl_int err = CL_SUCCESS;
    const cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)platform, 0};
    cl_context ctx = clCreateContext(props, 1, &device, contextNotify, nullptr, &err);
    CL_CHECK_ERR(err);

    cl_uint ctxDevices = 0;
    CL_CHECK(clGetContextInfo(ctx, CL_CONTEXT_NUM_DEVICES, sizeof ctxDevices, &ctxDevices, nullptr));
    const cl_uint rc0 = contextRefCount(ctx);
    CL_CHECK(clRetainContext(ctx));
    const cl_uint rc1 = contextRefCount(ctx);
    CL_CHECK(clReleaseContext(ctx));
    const cl_uint rc2 = contextRefCount(ctx);
    std::printf("\n[2] Context: %u device(s); reference count %u -> retain -> %u -> release -> %u\n",
                ctxDevices, rc0, rc1, rc2);

    cl_command_queue queue = clCreateCommandQueue(ctx, device, CL_QUEUE_PROFILING_ENABLE, &err);
    CL_CHECK_ERR(err);
    std::printf("    Command queue: in-order, CL_QUEUE_PROFILING_ENABLE\n");

    // -----------------------------------------------------------------------
    // 3. Program object: source (or cached binary) + build options
    // -----------------------------------------------------------------------
    const std::string source = clutil::readTextFile(opt.kernelFile);
    const std::string clcVersion = clutil::deviceInfoStr(device, CL_DEVICE_OPENCL_C_VERSION);
    const bool clc12 = clcVersion.find("OpenCL C 1.0") == std::string::npos &&
                       clcVersion.find("OpenCL C 1.1") == std::string::npos;
    char defs[256];
    std::snprintf(defs, sizeof defs, "%s-D PNN_THRESHOLD_MS=%.3ff -D ARTIFACT_TOLERANCE=%.4ff -D CLASSIFY_WG=64",
                  clc12 ? "-cl-std=CL1.2 " : "", opt.pnnMs, opt.artifactTol);
    std::string buildOptions = defs;
    if (!opt.buildOpts.empty()) buildOptions += " " + opt.buildOpts;

    const clutil::BuildResult build =
        clutil::buildProgram(ctx, device, source, buildOptions, opt.cache, opt.cacheDir, opt.verbose);
    cl_program program = build.program;
    std::printf("\n[3] Program: %s (%zu bytes) %s in %.1f ms\n", opt.kernelFile.c_str(), source.size(),
                build.fromCache ? "loaded from cached binary" : "built from source", build.buildMs);
    std::printf("    Build options: %s\n", buildOptions.c_str());
    if (opt.verbose) std::printf("    Build log: %s\n", build.log.empty() ? "(empty)" : build.log.c_str());

    // -----------------------------------------------------------------------
    // 4. Kernel objects: create every kernel in the program at once
    // -----------------------------------------------------------------------
    cl_uint numKernels = 0;
    CL_CHECK(clCreateKernelsInProgram(program, 0, nullptr, &numKernels));
    std::vector<cl_kernel> kernelList(numKernels);
    CL_CHECK(clCreateKernelsInProgram(program, numKernels, kernelList.data(), nullptr));
    std::map<std::string, cl_kernel> K;
    for (cl_kernel k : kernelList) K[clutil::kernelName(k)] = k;
    for (const char* name : {"clean_rr", "day_stats_scalar", "day_stats_vec4", "day_stats_vec16",
                             "day_stats_half4", "pack_half", "finalize_and_classify"}) {
        if (!K.count(name)) { std::fprintf(stderr, "error: kernel '%s' missing\n", name); return 1; }
    }
    std::printf("\n[4] Kernels: %u created with clCreateKernelsInProgram\n", numKernels);
    if (opt.verbose) for (cl_kernel k : kernelList) clutil::printKernelInfo(k, device);

    // -----------------------------------------------------------------------
    // 5. Memory layout: one padded, aligned "row" per night
    // -----------------------------------------------------------------------
    const int days = opt.gen.days;
    const int n = opt.gen.samples;
    const cl_uint alignBits = clutil::deviceInfo<cl_uint>(device, CL_DEVICE_MEM_BASE_ADDR_ALIGN);
    const size_t alignBytes = std::max<size_t>(alignBits / 8, 64);
    // Stride (elements) such that both float rows and half rows start aligned,
    // with >= 16 elements of padding for float16 over-reads.
    const size_t stride = roundUp((size_t)n + 16, alignBytes / sizeof(cl_half));
    const size_t total = (size_t)days * stride;
    const size_t floatBytes = total * sizeof(cl_float);
    const size_t halfBytes = total * sizeof(cl_half);

    const cl_ulong maxAlloc = clutil::deviceInfo<cl_ulong>(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
    if (floatBytes > maxAlloc) {
        std::fprintf(stderr, "error: %zu MB exceeds CL_DEVICE_MAX_MEM_ALLOC_SIZE; reduce --days/--samples\n",
                     floatBytes >> 20);
        return 1;
    }
    const bool needHalf = std::find(opt.variants.begin(), opt.variants.end(), "half4") != opt.variants.end();
    const bool needSub = std::find(opt.modes.begin(), opt.modes.end(), "subbuffer") != opt.modes.end();

    std::printf("\n[5] Data: %d nights x %d beats; row stride %zu elements (%zu pad), "
                "sub-buffer alignment %zu B\n", days, n, stride, stride - n, alignBytes);
    std::printf("    Parent buffers: RR float %.2f MB%s\n", floatBytes / 1048576.0,
                needHalf ? ", half copy for half4" : "");

    // -----------------------------------------------------------------------
    // 6. Buffers
    // -----------------------------------------------------------------------
    // RR input: ALLOC_HOST_PTR so mapping is cheap; filled via clEnqueueMapBuffer.
    cl_mem rawBuf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, floatBytes, nullptr, &err);
    CL_CHECK_ERR(err);
    cl_mem cleanBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, floatBytes, nullptr, &err);
    CL_CHECK_ERR(err);
    cl_mem halfBuf = nullptr;
    if (needHalf) {
        halfBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, halfBytes, nullptr, &err);
        CL_CHECK_ERR(err);
    }
    cl_mem artifactBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, days * sizeof(cl_int), nullptr, &err);
    CL_CHECK_ERR(err);
    cl_mem sumsBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, days * sizeof(cl_float4), nullptr, &err);
    CL_CHECK_ERR(err);
    cl_mem pivotBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, days * sizeof(cl_float), nullptr, &err);
    CL_CHECK_ERR(err);
    cl_mem paramBuf = clCreateBuffer(ctx, CL_MEM_READ_ONLY, hrv::P_COUNT * sizeof(cl_float), nullptr, &err);
    CL_CHECK_ERR(err);
    cl_mem metricsBuf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY | CL_MEM_ALLOC_HOST_PTR,
                                       days * sizeof(cl_float8), nullptr, &err);
    CL_CHECK_ERR(err);
    cl_mem statusBuf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, days * sizeof(cl_int), nullptr, &err);
    CL_CHECK_ERR(err);

    // Fill the RR buffer by mapping it into host memory (write-invalidate: no
    // need to copy the old contents back) and generating the nights in place.
    std::vector<float> hostRaw(total);
    const double tGen0 = nowMs();
    const auto truth = hrv::generateRR(opt.gen, stride, hostRaw.data());
    const double genMs = nowMs() - tGen0;
    cl_event evMap = nullptr;
    void* mapped = clEnqueueMapBuffer(queue, rawBuf, CL_TRUE, CL_MAP_WRITE_INVALIDATE_REGION, 0, floatBytes,
                                      0, nullptr, &evMap, &err);
    CL_CHECK_ERR(err);
    std::memcpy(mapped, hostRaw.data(), floatBytes);
    cl_event evUnmap = nullptr;
    CL_CHECK(clEnqueueUnmapMemObject(queue, rawBuf, mapped, 0, nullptr, &evUnmap));
    CL_CHECK(clFinish(queue));
    std::printf("    Generated synthetic nights on host in %.1f ms; map %.3f ms, unmap(upload) %.3f ms\n",
                genMs, eventMs(evMap), eventMs(evUnmap));
    clReleaseEvent(evMap);
    clReleaseEvent(evUnmap);

    // Thresholds -> __constant buffer via clEnqueueWriteBuffer
    float params[hrv::P_COUNT];
    params[hrv::P_Z_RECOVER] = opt.zRecover;
    params[hrv::P_Z_STRAIN] = opt.zStrain;
    params[hrv::P_HR_STRAIN] = opt.hrStrain;
    params[hrv::P_MIN_BASELINE] = (float)std::min(3, opt.window);
    params[hrv::P_SD_FLOOR] = 0.03f;
    params[hrv::P_WINDOW] = (float)opt.window;
    CL_CHECK(clEnqueueWriteBuffer(queue, paramBuf, CL_TRUE, 0, sizeof params, params, 0, nullptr, nullptr));

    // -----------------------------------------------------------------------
    // 7. Sub-buffers: one view per night into each parent buffer
    // -----------------------------------------------------------------------
    std::vector<cl_mem> rawSub, cleanSub, halfSub;
    if (needSub) {
        rawSub.resize(days);
        cleanSub.resize(days);
        if (needHalf) halfSub.resize(days);
        for (int d = 0; d < days; ++d) {
            cl_buffer_region r{(size_t)d * stride * sizeof(cl_float), stride * sizeof(cl_float)};
            rawSub[d] = clCreateSubBuffer(rawBuf, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
            if (err == CL_MISALIGNED_SUB_BUFFER_OFFSET)
                std::fprintf(stderr, "sub-buffer origin %zu is not a multiple of %zu bytes\n", r.origin, alignBytes);
            CL_CHECK_ERR(err);
            cleanSub[d] = clCreateSubBuffer(cleanBuf, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
            CL_CHECK_ERR(err);
            if (needHalf) {
                cl_buffer_region h{(size_t)d * stride * sizeof(cl_half), stride * sizeof(cl_half)};
                halfSub[d] = clCreateSubBuffer(halfBuf, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &h, &err);
                CL_CHECK_ERR(err);
            }
        }
        std::printf("\n[6] Sub-buffers: %zu created (%d nights x %d parents)\n",
                    rawSub.size() + cleanSub.size() + halfSub.size(), days, needHalf ? 3 : 2);
    } else {
        std::printf("\n[6] Sub-buffers: not needed for --mode batched\n");
    }
    if (opt.verbose) {
        std::printf("    Memory objects (clGetMemObjectInfo):\n");
        clutil::printMemObjectInfo("rr_raw", rawBuf);
        clutil::printMemObjectInfo("rr_clean", cleanBuf);
        if (halfBuf) clutil::printMemObjectInfo("rr_half", halfBuf);
        clutil::printMemObjectInfo("params(__constant)", paramBuf);
        clutil::printMemObjectInfo("metrics", metricsBuf);
        for (int d = 0; d < std::min(days, 2) && needSub; ++d) {
            char label[32];
            std::snprintf(label, sizeof label, "rr_clean[night %d]", d);
            clutil::printMemObjectInfo(label, cleanSub[d]);
        }
    }

    // -----------------------------------------------------------------------
    // 8. CPU reference (for --verify and the CPU-vs-OpenCL comparison)
    // -----------------------------------------------------------------------
    const double tRef0 = nowMs();
    const hrv::Reference ref =
        hrv::cpuReference(hostRaw.data(), days, n, stride, params, opt.artifactTol, opt.pnnMs);
    const double refMs = nowMs() - tRef0;

    // -----------------------------------------------------------------------
    // 9. Run every (variant, mode) combination
    // -----------------------------------------------------------------------
    const size_t localMem = (size_t)clutil::deviceInfo<cl_ulong>(device, CL_DEVICE_LOCAL_MEM_SIZE);
    const size_t devMaxWG = clutil::deviceInfo<size_t>(device, CL_DEVICE_MAX_WORK_GROUP_SIZE);
    const std::vector<cl_int> zeros(days, 0);
    const cl_uint nU = (cl_uint)n, strideU = (cl_uint)stride, daysU = (cl_uint)days;

    std::vector<RunResult> results;
    std::printf("\n[7] Running %zu variant(s) x %zu mode(s), %d repeat(s) each\n",
                opt.variants.size(), opt.modes.size(), opt.repeat);

    for (const std::string& variant : opt.variants) {
        for (const std::string& mode : opt.modes) {
            const bool sub = (mode == "subbuffer");
            const bool half = (variant == "half4");
            cl_kernel kClean = K["clean_rr"];
            cl_kernel kPack = K["pack_half"];
            cl_kernel kStats = K["day_stats_" + variant];
            cl_kernel kClass = K["finalize_and_classify"];

            // Work-group size: requested, capped by kernel, device and local memory
            size_t kMaxWG = 0;
            CL_CHECK(clGetKernelWorkGroupInfo(kStats, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof kMaxWG, &kMaxWG, nullptr));
            size_t wg = std::min<size_t>({(size_t)opt.wg, kMaxWG, devMaxWG, localMem / sizeof(cl_float4)});
            while (wg & (wg - 1)) wg &= wg - 1;  // round down to a power of two

            RunResult res;
            res.variant = variant;
            res.mode = mode;
            res.wg = wg;

            for (int rep = 0; rep < opt.repeat; ++rep) {
                std::vector<cl_event> evClean, evStats;
                cl_event evReset = nullptr, evCopy = nullptr, evPack = nullptr, evClass = nullptr;
                size_t launches = 0;
                const double w0 = nowMs();

                // reset per-night artifact counters, then CLEAN := RAW
                CL_CHECK(clEnqueueWriteBuffer(queue, artifactBuf, CL_FALSE, 0, days * sizeof(cl_int),
                                              zeros.data(), 0, nullptr, &evReset));
                CL_CHECK(clEnqueueCopyBuffer(queue, rawBuf, cleanBuf, 0, 0, floatBytes, 0, nullptr, &evCopy));

                // ---- stage 1: artifact correction ----
                if (sub) {
                    const size_t g[2] = {(size_t)n, 1};
                    setArg(kClean, 2, artifactBuf);
                    setArg(kClean, 3, nU);
                    setArg(kClean, 4, strideU);
                    for (int d = 0; d < days; ++d) {
                        // clSetKernelArg is the one non-thread-safe API call; we
                        // update args from a single host thread between enqueues.
                        setArg(kClean, 0, rawSub[d]);
                        setArg(kClean, 1, cleanSub[d]);
                        setArg(kClean, 5, (cl_uint)d);
                        cl_event e;
                        CL_CHECK(clEnqueueNDRangeKernel(queue, kClean, 2, nullptr, g, nullptr, 0, nullptr, &e));
                        evClean.push_back(e);
                        ++launches;
                    }
                } else {
                    const size_t g[2] = {(size_t)n, (size_t)days};
                    setArg(kClean, 0, rawBuf);
                    setArg(kClean, 1, cleanBuf);
                    setArg(kClean, 2, artifactBuf);
                    setArg(kClean, 3, nU);
                    setArg(kClean, 4, strideU);
                    setArg(kClean, 5, (cl_uint)0);
                    cl_event e;
                    CL_CHECK(clEnqueueNDRangeKernel(queue, kClean, 2, nullptr, g, nullptr, 0, nullptr, &e));
                    evClean.push_back(e);
                    ++launches;
                }

                // ---- optional: pack to half storage ----
                if (half) {
                    const cl_uint count4 = (cl_uint)(total / 4);
                    const size_t g[1] = {(size_t)count4};
                    setArg(kPack, 0, cleanBuf);
                    setArg(kPack, 1, halfBuf);
                    setArg(kPack, 2, count4);
                    CL_CHECK(clEnqueueNDRangeKernel(queue, kPack, 1, nullptr, g, nullptr, 0, nullptr, &evPack));
                    ++launches;
                }

                // ---- stage 2: per-night statistics (one work-group per night) ----
                const size_t l[2] = {wg, 1};
                setArg(kStats, 1, sumsBuf);
                setArg(kStats, 2, pivotBuf);
                CL_CHECK(clSetKernelArg(kStats, 3, wg * sizeof(cl_float4), nullptr));  // __local scratch
                setArg(kStats, 4, nU);
                setArg(kStats, 5, strideU);
                if (sub) {
                    const size_t g[2] = {wg, 1};
                    for (int d = 0; d < days; ++d) {
                        setArg(kStats, 0, half ? halfSub[d] : cleanSub[d]);
                        setArg(kStats, 6, (cl_uint)d);
                        cl_event e;
                        CL_CHECK(clEnqueueNDRangeKernel(queue, kStats, 2, nullptr, g, l, 0, nullptr, &e));
                        evStats.push_back(e);
                        ++launches;
                    }
                } else {
                    const size_t g[2] = {wg, (size_t)days};
                    setArg(kStats, 0, half ? halfBuf : cleanBuf);
                    setArg(kStats, 6, (cl_uint)0);
                    cl_event e;
                    CL_CHECK(clEnqueueNDRangeKernel(queue, kStats, 2, nullptr, g, l, 0, nullptr, &e));
                    evStats.push_back(e);
                    ++launches;
                }

                // ---- stage 3: finalize + rolling baseline classification ----
                {
                    const size_t g[1] = {roundUp((size_t)days, 64)};
                    const size_t lc[1] = {64};  // must equal reqd_work_group_size
                    setArg(kClass, 0, sumsBuf);
                    setArg(kClass, 1, pivotBuf);
                    setArg(kClass, 2, paramBuf);
                    setArg(kClass, 3, metricsBuf);
                    setArg(kClass, 4, statusBuf);
                    setArg(kClass, 5, nU);
                    setArg(kClass, 6, daysU);
                    CL_CHECK(clEnqueueNDRangeKernel(queue, kClass, 1, nullptr, g, lc, 0, nullptr, &evClass));
                    ++launches;
                }
                CL_CHECK(clFinish(queue));
                res.t.wall += nowMs() - w0;

                res.t.reset += eventMs(evReset);
                res.t.copy += eventMs(evCopy);
                for (cl_event e : evClean) { res.t.clean += eventMs(e); clReleaseEvent(e); }
                if (evPack) { res.t.pack += eventMs(evPack); clReleaseEvent(evPack); }
                for (cl_event e : evStats) { res.t.stats += eventMs(e); clReleaseEvent(e); }
                res.t.classify += eventMs(evClass);
                clReleaseEvent(evReset);
                clReleaseEvent(evCopy);
                clReleaseEvent(evClass);
                res.launches = launches;
            }
            const double r = opt.repeat;
            res.t.reset /= r; res.t.copy /= r; res.t.clean /= r; res.t.pack /= r;
            res.t.stats /= r; res.t.classify /= r; res.t.wall /= r;

            // ---- read results back: ReadBuffer for ints, MapBuffer for metrics ----
            res.status.resize(days);
            res.artifacts.resize(days);
            res.metrics.resize(days);
            CL_CHECK(clEnqueueReadBuffer(queue, statusBuf, CL_TRUE, 0, days * sizeof(cl_int),
                                         res.status.data(), 0, nullptr, nullptr));
            CL_CHECK(clEnqueueReadBuffer(queue, artifactBuf, CL_TRUE, 0, days * sizeof(cl_int),
                                         res.artifacts.data(), 0, nullptr, nullptr));
            void* mp = clEnqueueMapBuffer(queue, metricsBuf, CL_TRUE, CL_MAP_READ, 0,
                                          days * sizeof(cl_float8), 0, nullptr, nullptr, &err);
            CL_CHECK_ERR(err);
            std::memcpy(res.metrics.data(), mp, days * sizeof(cl_float8));
            CL_CHECK(clEnqueueUnmapMemObject(queue, metricsBuf, mp, 0, nullptr, nullptr));
            CL_CHECK(clFinish(queue));

            // ---- verify against the CPU reference ----
            if (opt.verify) {
                res.verified = true;
                const bool lowp = half;
                // half storage rounds RR to ~0.5-1 ms, which can flip a few beats across
                // the pNN50 threshold; allow up to 3 flips (or 1 percentage point)
                const double relTol = lowp ? 0.01 : 2e-3;
                const double pnnTol = lowp ? std::max(1.0, 300.0 / (n - 1)) : 0.1;
                double eR = 0, eS = 0, eH = 0, eP = 0;
                int artMismatch = 0, statusMismatch = 0, nearThreshold = 0;
                for (int d = 0; d < days; ++d) {
                    const hrv::DayMetrics& m = ref.days[d];
                    const cl_float* g = res.metrics[d].s;
                    eR = std::max(eR, std::fabs(g[2] - m.rmssd) / m.rmssd);
                    eS = std::max(eS, std::fabs(g[3] - m.sdnn) / m.sdnn);
                    eH = std::max(eH, std::fabs(g[1] - m.hr) / m.hr);
                    eP = std::max(eP, std::fabs(g[4] - m.pnn50));
                    if (res.artifacts[d] != m.artifacts) ++artMismatch;
                    if (res.status[d] != m.status) {
                        // tiny float-vs-double differences can flip a night that
                        // sits right on a threshold; count those separately
                        const bool near = std::fabs(m.z - opt.zStrain) < 0.05 || std::fabs(m.z - opt.zRecover) < 0.05 ||
                                          std::fabs(m.z) < 0.01 || std::fabs(m.hrDelta - opt.hrStrain) < 0.05 ||
                                          std::fabs(m.hrDelta) < 0.05;
                        near ? ++nearThreshold : ++statusMismatch;
                    }
                }
                res.pass = eR < relTol && eS < relTol && eH < 1e-3 && eP < pnnTol &&
                           artMismatch == 0 && statusMismatch == 0;
                std::printf("    verify %-6s %-9s : max rel err RMSSD %.2e SDNN %.2e HR %.2e | pNN50 abs %.3f | "
                            "artifact mismatches %d | status mismatches %d (+%d at threshold) -> %s\n",
                            variant.c_str(), mode.c_str(), eR, eS, eH, eP, artMismatch, statusMismatch,
                            nearThreshold, res.pass ? "PASS" : "FAIL");
            }
            results.push_back(std::move(res));
        }
    }

    // -----------------------------------------------------------------------
    // 10. Timing table
    // -----------------------------------------------------------------------
    std::printf("\n[8] Timings (ms, OpenCL event profiling, averaged over %d repeat(s))\n", opt.repeat);
    std::printf("    %-7s %-9s %4s %8s %7s %8s %7s %8s %9s %9s %8s %10s\n", "variant", "mode", "wg", "launches",
                "copy", "clean", "pack", "stats", "classify", "kernels", "wall", "stats x");
    for (const auto& r : results) {
        double base = 0;
        for (const auto& s : results)
            if (s.variant == "scalar" && s.mode == r.mode) base = s.t.stats;
        char speed[16] = "-";
        if (base > 0) std::snprintf(speed, sizeof speed, "%.2fx", base / r.t.stats);
        std::printf("    %-7s %-9s %4zu %8zu %7.3f %8.3f %7.3f %8.3f %9.3f %9.3f %8.3f %10s\n", r.variant.c_str(),
                    r.mode.c_str(), r.wg, r.launches, r.t.copy, r.t.clean, r.t.pack, r.t.stats, r.t.classify,
                    r.t.kernels(), r.t.wall, speed);
    }
    std::printf("    CPU reference (single thread, double precision): %.3f ms\n", refMs);

    // -----------------------------------------------------------------------
    // 11. HRV report from the first run
    // -----------------------------------------------------------------------
    const RunResult& R = results.front();
    int counts[4] = {0, 0, 0, 0}, injected = 0, caught = 0, totalArtifacts = 0;
    double rmssdSum = 0;
    for (int d = 0; d < days; ++d) {
        counts[std::clamp<int>(R.status[d], 0, 3)]++;
        totalArtifacts += R.artifacts[d];
        rmssdSum += R.metrics[d].s[2];
        if (truth[d].strainEvent && R.status[d] != hrv::CALIBRATING) {
            ++injected;
            if (R.status[d] == hrv::STRAINED) ++caught;
        }
    }

    if (opt.show > 0) {
        const int first = std::max(0, days - opt.show);
        std::printf("\n[9] Nightly report (%s / %s) — nights %d..%d\n", R.variant.c_str(), R.mode.c_str(),
                    first + 1, days);
        std::printf("    %5s %6s %7s %7s %7s %6s %5s %6s %6s  %-12s %s\n", "night", "HR", "RMSSD", "lnRMSSD",
                    "SDNN", "pNN50", "fixed", "z", "dHR", "status", "RMSSD");
        for (int d = first; d < days; ++d) {
            const cl_float* m = R.metrics[d].s;
            const int bar = std::clamp((int)std::lround(m[2] / 3.0), 0, 30);
            std::printf("    %5d %6.1f %7.1f %7.3f %7.1f %5.1f%% %5d %6.2f %+6.1f  %-12s %s%s\n", d + 1, m[1], m[2],
                        m[5], m[3], m[4], R.artifacts[d], m[6], m[7], hrv::statusName(R.status[d]),
                        std::string(bar, '#').c_str(), truth[d].strainEvent ? "  <- simulated strain" : "");
        }
    }

    std::printf("\n[10] Summary\n");
    std::printf("    Nights: %d  | recovered %d  normal %d  strained %d  calibrating %d\n", days,
                counts[hrv::RECOVERED], counts[hrv::NORMAL], counts[hrv::STRAINED], counts[hrv::CALIBRATING]);
    std::printf("    Simulated strain nights flagged STRAINED: %d / %d\n", caught, injected);
    std::printf("    Ectopic-beat artifacts corrected: %d (%.2f per night)\n", totalArtifacts,
                (double)totalArtifacts / days);
    std::printf("    Mean RMSSD: %.1f ms after correction vs %.1f ms on raw data\n", rmssdSum / days,
                ref.rawRmssdMean);

    // -----------------------------------------------------------------------
    // 12. Optional exports
    // -----------------------------------------------------------------------
    if (!opt.csvPath.empty()) {
        FILE* f = std::fopen(opt.csvPath.c_str(), "w");
        if (!f) { std::fprintf(stderr, "error: cannot write %s\n", opt.csvPath.c_str()); return 1; }
        std::fprintf(f, "night,mean_rr_ms,hr_bpm,rmssd_ms,sdnn_ms,pnn50_pct,ln_rmssd,z,hr_delta,artifacts,status,simulated_strain\n");
        for (int d = 0; d < days; ++d) {
            const cl_float* m = R.metrics[d].s;
            std::fprintf(f, "%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.5f,%.4f,%.3f,%d,%s,%d\n", d + 1, m[0], m[1], m[2], m[3],
                         m[4], m[5], m[6], m[7], R.artifacts[d], hrv::statusName(R.status[d]),
                         truth[d].strainEvent ? 1 : 0);
        }
        std::fclose(f);
        std::printf("    Wrote per-night metrics -> %s\n", opt.csvPath.c_str());
    }
    if (!opt.tracePath.empty()) {
        // 2D rectangular read: K beats from every row of the cleaned buffer
        const size_t K_ = (size_t)opt.traceSamples;
        std::vector<float> trace(K_ * days);
        const size_t bufOrigin[3] = {0, 0, 0}, hostOrigin[3] = {0, 0, 0};
        const size_t region[3] = {K_ * sizeof(cl_float), (size_t)days, 1};
        CL_CHECK(clEnqueueReadBufferRect(queue, cleanBuf, CL_TRUE, bufOrigin, hostOrigin, region,
                                         stride * sizeof(cl_float), 0, K_ * sizeof(cl_float), 0, trace.data(), 0,
                                         nullptr, nullptr));
        FILE* f = std::fopen(opt.tracePath.c_str(), "w");
        if (!f) { std::fprintf(stderr, "error: cannot write %s\n", opt.tracePath.c_str()); return 1; }
        std::fprintf(f, "night");
        for (size_t i = 0; i < K_; ++i) std::fprintf(f, ",rr%zu", i);
        std::fprintf(f, "\n");
        for (int d = 0; d < days; ++d) {
            std::fprintf(f, "%d", d + 1);
            for (size_t i = 0; i < K_; ++i) std::fprintf(f, ",%.2f", trace[d * K_ + i]);
            std::fprintf(f, "\n");
        }
        std::fclose(f);
        std::printf("    Wrote %zu-beat traces for %d nights (clEnqueueReadBufferRect) -> %s\n", K_, days,
                    opt.tracePath.c_str());
    }

    // -----------------------------------------------------------------------
    // 13. Cleanup
    // -----------------------------------------------------------------------
    for (cl_mem m : rawSub) clReleaseMemObject(m);
    for (cl_mem m : cleanSub) clReleaseMemObject(m);
    for (cl_mem m : halfSub) clReleaseMemObject(m);
    for (cl_mem m : {rawBuf, cleanBuf, artifactBuf, sumsBuf, pivotBuf, paramBuf, metricsBuf, statusBuf})
        clReleaseMemObject(m);
    if (halfBuf) clReleaseMemObject(halfBuf);
    for (cl_kernel k : kernelList) clReleaseKernel(k);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);

    bool allPass = true;
    for (const auto& r : results) allPass = allPass && r.pass;
    if (opt.verify) std::printf("\nVerification: %s\n", allPass ? "ALL PASS" : "FAILURES DETECTED");
    return allPass ? 0 : 3;
}
