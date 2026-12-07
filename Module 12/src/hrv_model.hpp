// hrv_model.hpp — synthetic overnight RR data and a CPU reference implementation
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hrv {

// Must match the P_* indices in kernels/hrv.cl
enum ParamIndex { P_Z_RECOVER = 0, P_Z_STRAIN, P_HR_STRAIN, P_MIN_BASELINE, P_SD_FLOOR, P_WINDOW, P_COUNT };

// Must match the STATUS_* codes in kernels/hrv.cl
enum Status { CALIBRATING = 0, RECOVERED = 1, NORMAL = 2, STRAINED = 3 };
const char* statusName(int s);

struct GenConfig {
    int days = 90;
    int samples = 8192;          // RR intervals (beats) per night
    uint32_t seed = 42;
    double artifactRate = 0.002; // probability a beat is ectopic
    double strainProb = 0.08;    // probability of a hard-training / poor-sleep day
};

struct DayTruth {
    double targetRmssd = 0;
    double targetHr = 0;
    bool strainEvent = false;
};

// Fills dst[day * stride + i] for i < samples; pads [samples, stride) with the
// last beat so vector over-reads stay benign. Returns the ground truth per day.
std::vector<DayTruth> generateRR(const GenConfig& cfg, size_t stride, float* dst);

struct DayMetrics {
    double meanRR = 0, hr = 0, rmssd = 0, sdnn = 0, pnn50 = 0, lnRmssd = 0, z = 0, hrDelta = 0;
    int status = CALIBRATING;
    int artifacts = 0;
};

struct Reference {
    std::vector<DayMetrics> days;
    double rawRmssdMean = 0;     // average RMSSD *before* artifact correction
};

// CPU reference: artifact cleaning mirrors the kernel in float (so artifact
// counts must match exactly); statistics and classification use double.
Reference cpuReference(const float* raw, int days, int n, size_t stride,
                       const float* params, float artifactTol, float pnnThreshold);

}  // namespace hrv
