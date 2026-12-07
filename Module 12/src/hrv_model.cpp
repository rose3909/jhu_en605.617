// hrv_model.cpp — synthetic data generator + CPU reference
#include "hrv_model.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace hrv {

const char* statusName(int s)
{
    switch (s) {
        case CALIBRATING: return "calibrating";
        case RECOVERED: return "RECOVERED";
        case NORMAL: return "normal";
        case STRAINED: return "STRAINED";
        default: return "?";
    }
}

// ---------------------------------------------------------------------------
// Synthetic overnight RR intervals
// ---------------------------------------------------------------------------
// Each night's RR series = mean RR + slow drift (AR(1)) + respiratory sinus
// arrhythmia (a sine at the breathing rate) + beat-to-beat noise. The RSA and
// noise amplitudes are chosen so the night's RMSSD lands near a target that
// follows a simple physiology story: fitness slowly improves, weekends are a
// little worse, and random "strain" days (hard training, late night, alcohol)
// drop HRV ~30% and raise resting HR, with a one-day hangover.
// Ectopic beats are injected as a short beat + long compensatory beat.
std::vector<DayTruth> generateRR(const GenConfig& cfg, size_t stride, float* dst)
{
    std::mt19937 rng(cfg.seed);
    std::normal_distribution<double> N(0.0, 1.0);
    std::uniform_real_distribution<double> U(0.0, 1.0);

    std::vector<DayTruth> truth(cfg.days);
    std::vector<double> beat(cfg.samples);
    int hangover = 0;
    const double kTwoPi = 6.283185307179586;

    for (int d = 0; d < cfg.days; ++d) {
        double ln = std::log(42.0) + 0.0025 * d;   // fitness trend
        double hr = 57.0 - 0.012 * d;
        const int dow = d % 7;
        if (dow == 5 || dow == 6) { ln -= 0.06; hr += 0.8; }

        const bool strain = U(rng) < cfg.strainProb;
        if (strain) {
            ln -= 0.38 + 0.08 * N(rng);
            hr += 5.5 + N(rng);
            hangover = 1;
        } else if (hangover > 0) {
            ln -= 0.15;
            hr += 2.0;
            --hangover;
        }
        ln += 0.06 * N(rng);
        hr += 0.7 * N(rng);

        const double R = std::exp(ln);                  // target RMSSD (ms)
        const double meanRR = 60000.0 / hr;
        // diff variance = A^2 (1 - cos(2pi/P)) [RSA] + 2 s^2 [noise] + 16 [drift]
        const double A = 0.778 * R;                     // ~half of RMSSD^2 from RSA
        const double s = std::sqrt(std::max(0.25 * R * R - 8.0, 1.0));
        const double period = 4.2 + 0.6 * U(rng);       // beats per breath
        const double phase = kTwoPi * U(rng);

        double drift = 0.0;
        for (int i = 0; i < cfg.samples; ++i) {
            drift = 0.995 * drift + 4.0 * N(rng);  // slow drift, SD ~40 ms
            const double ramp = 60.0 * ((double)i / cfg.samples - 0.5);  // HR falls through the night
            beat[i] = meanRR + ramp + drift + A * std::sin(kTwoPi * i / period + phase) + s * N(rng);
        }
        // ectopic beats, kept away from the edges and from each other so the
        // 5-beat median window always sees a clean majority
        for (int i = 3; i + 4 < cfg.samples; ++i) {
            if (U(rng) < cfg.artifactRate) {
                beat[i] *= 0.65;
                beat[i + 1] *= 1.35;
                i += 5;
            }
        }

        float* row = dst + (size_t)d * stride;
        for (int i = 0; i < cfg.samples; ++i) row[i] = (float)beat[i];
        for (size_t i = cfg.samples; i < stride; ++i) row[i] = row[cfg.samples - 1];

        truth[d].targetRmssd = R;
        truth[d].targetHr = hr;
        truth[d].strainEvent = strain;
    }
    return truth;
}

// ---------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------
static inline void cswap(float* w, int i, int j)
{
    const float lo = std::fmin(w[i], w[j]);
    const float hi = std::fmax(w[i], w[j]);
    w[i] = lo;
    w[j] = hi;
}

Reference cpuReference(const float* raw, int days, int n, size_t stride,
                       const float* params, float artifactTol, float pnnThreshold)
{
    Reference ref;
    ref.days.resize(days);
    std::vector<float> clean(n);
    double rawRmssdSum = 0.0;

    for (int d = 0; d < days; ++d) {
        const float* x = raw + (size_t)d * stride;
        DayMetrics& m = ref.days[d];

        // --- artifact correction (identical float arithmetic to clean_rr) ---
        for (int i = 0; i < n; ++i) {
            float w[5];
            for (int k = -2; k <= 2; ++k) w[k + 2] = x[std::clamp(i + k, 0, n - 1)];
            cswap(w, 0, 1); cswap(w, 3, 4); cswap(w, 2, 4);
            cswap(w, 2, 3); cswap(w, 1, 4); cswap(w, 0, 3);
            cswap(w, 0, 2); cswap(w, 1, 3); cswap(w, 1, 2);
            const float med = w[2];
            if (std::fabs(x[i] - med) > artifactTol * med) {
                clean[i] = med;
                ++m.artifacts;
            } else {
                clean[i] = x[i];
            }
        }

        // --- metrics in double ---
        double sum = 0, sumD2 = 0, rawD2 = 0;
        int big = 0;
        for (int i = 0; i < n; ++i) sum += clean[i];
        const double mean = sum / n;
        double ss = 0;
        for (int i = 0; i < n; ++i) ss += (clean[i] - mean) * (clean[i] - mean);
        for (int i = 0; i + 1 < n; ++i) {
            const float dd = clean[i + 1] - clean[i];
            sumD2 += (double)dd * dd;
            if (std::fabs(dd) > pnnThreshold) ++big;
            const double rd = (double)x[i + 1] - x[i];
            rawD2 += rd * rd;
        }
        m.meanRR = mean;
        m.hr = 60000.0 / mean;
        m.rmssd = std::sqrt(sumD2 / (n - 1));
        m.sdnn = std::sqrt(ss / (n - 1));
        m.pnn50 = 100.0 * big / (n - 1);
        m.lnRmssd = std::log(m.rmssd);
        rawRmssdSum += std::sqrt(rawD2 / (n - 1));
    }
    ref.rawRmssdMean = rawRmssdSum / days;

    // --- rolling-baseline classification (same rules as the kernel) ---
    const int window = (int)params[P_WINDOW];
    const int minBase = (int)params[P_MIN_BASELINE];
    for (int d = 0; d < days; ++d) {
        DayMetrics& m = ref.days[d];
        const int start = d > window ? d - window : 0;
        const int count = d - start;
        if (count < minBase) { m.status = CALIBRATING; continue; }
        double mu = 0, hrMu = 0;
        for (int k = start; k < d; ++k) { mu += ref.days[k].lnRmssd; hrMu += ref.days[k].hr; }
        mu /= count;
        hrMu /= count;
        double ss = 0;
        for (int k = start; k < d; ++k) ss += (ref.days[k].lnRmssd - mu) * (ref.days[k].lnRmssd - mu);
        const double sd = std::max(std::sqrt(ss / count), (double)params[P_SD_FLOOR]);
        m.z = (m.lnRmssd - mu) / sd;
        m.hrDelta = m.hr - hrMu;
        if (m.z < params[P_Z_STRAIN] || (m.z < 0.0 && m.hrDelta > params[P_HR_STRAIN]))
            m.status = STRAINED;
        else if (m.z > params[P_Z_RECOVER] && m.hrDelta <= 0.0)
            m.status = RECOVERED;
        else
            m.status = NORMAL;
    }
    return ref;
}

}  // namespace hrv
