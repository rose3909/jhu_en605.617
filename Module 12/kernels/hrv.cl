/*
 * hrv.cl — OpenCL C kernels for the Adding Years HRV Engine
 *
 * Pipeline (one "day" = one overnight recording of N RR intervals, in ms):
 *   1. clean_rr              artifact (ectopic beat) correction with a 5-beat median
 *   2. day_stats_*           per-day reduction -> (sum dx, sum dx^2, sum d^2, pNN50 count)
 *                            four variants: scalar, float4, float16, half-storage float4
 *      pack_half             float -> half storage conversion used by the half4 variant
 *   3. finalize_and_classify per-day metrics, rolling baseline, z-score, status
 *
 * Memory layout: days are stored back-to-back with a padded STRIDE (in elements)
 * so that every day starts on a CL_DEVICE_MEM_BASE_ADDR_ALIGN boundary. That is
 * what lets the host carve one sub-buffer per day. STRIDE >= N + 16, so a vector
 * load that runs past the end of a day stays inside the day's padding; the extra
 * lanes are masked out with vector relational ops + select().
 *
 * The same kernels run in two launch modes:
 *   subbuffer : one enqueue per day, rr points at that day's sub-buffer, dayBase = day
 *   batched   : one 2D enqueue over the parent buffer, dimension 1 = day, dayBase = 0
 */

/* ---- compile-time configuration (overridable with -D in clBuildProgram) ---- */
#ifndef PNN_THRESHOLD_MS
#define PNN_THRESHOLD_MS 50.0f        /* pNN50: successive differences > 50 ms   */
#endif
#ifndef ARTIFACT_TOLERANCE
#define ARTIFACT_TOLERANCE 0.20f      /* beat is an artifact if >20% off median  */
#endif
#ifndef CLASSIFY_WG
#define CLASSIFY_WG 64                /* reqd_work_group_size of the classifier  */
#endif

/* Layout of the __constant parameter block (must match host enum) */
#define P_Z_RECOVER      0
#define P_Z_STRAIN       1
#define P_HR_STRAIN      2
#define P_MIN_BASELINE   3
#define P_SD_FLOOR       4
#define P_WINDOW         5

/* Status codes (must match host enum) */
#define STATUS_CALIBRATING 0
#define STATUS_RECOVERED   1
#define STATUS_NORMAL      2
#define STATUS_STRAINED    3

/* ------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* (plain functions, not C99 `inline`, so every compiler emits a definition) */
/* ------------------------------------------------------------------------- */

/* compare-and-swap on a private array: w[i] <= w[j] afterwards */
#define CSWAP(w, i, j) { const float lo_ = fmin(w[i], w[j]); \
                         const float hi_ = fmax(w[i], w[j]); \
                         w[i] = lo_; w[j] = hi_; }

/* Horizontal sums using .lo/.hi swizzles: float16 -> float8 -> float4 -> float2 */
float hsum16(const float16 v)
{
    const float8 a = v.lo + v.hi;
    const float4 b = a.lo + a.hi;
    const float2 c = b.lo + b.hi;
    return c.x + c.y;
}

int hsum16i(const int16 v)
{
    const int8 a = v.lo + v.hi;
    const int4 b = a.lo + a.hi;
    return b.x + b.y + b.z + b.w;
}

/* Tree reduction of one float4 per work-item in __local memory.
 * Requires get_local_size(0) to be a power of two (host guarantees this). */
float4 wg_reduce4(float4 v, __local float4* scratch)
{
    const uint lid = get_local_id(0);
    const uint lsz = get_local_size(0);
    scratch[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            scratch[lid] += scratch[lid + s];   /* one vector add = 4 sums */
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return scratch[0];
}

/* ------------------------------------------------------------------------- */
/* 1. Artifact correction                                                     */
/* ------------------------------------------------------------------------- */
/* A premature (ectopic) beat shows up as a short RR followed by a long
 * compensatory RR, which wrecks RMSSD. Each work-item looks at a 5-beat window
 * of the RAW data (so there are no read/write races), and if its beat is more
 * than ARTIFACT_TOLERANCE away from the window median it writes the median
 * into CLEAN. CLEAN was pre-filled from RAW with clEnqueueCopyBuffer, so only
 * corrected beats are written. */
__kernel void clean_rr(__global const float* raw,
                       __global float*       clean,
                       __global int*         artifacts,
                       const uint n,
                       const uint stride,
                       const uint dayBase)
{
    const uint i   = get_global_id(0);
    const uint row = get_global_id(1);          /* 0 in sub-buffer mode */
    if (i >= n) return;

    const uint base = row * stride;
    __private float w[5];
    for (int k = -2; k <= 2; ++k) {
        const int j = clamp((int)i + k, 0, (int)n - 1);
        w[k + 2] = raw[base + (uint)j];
    }
    /* 9-comparator sorting network for 5 elements */
    CSWAP(w, 0, 1); CSWAP(w, 3, 4); CSWAP(w, 2, 4);
    CSWAP(w, 2, 3); CSWAP(w, 1, 4); CSWAP(w, 0, 3);
    CSWAP(w, 0, 2); CSWAP(w, 1, 3); CSWAP(w, 1, 2);
    const float med = w[2];

    const float x = raw[base + i];
    if (fabs(x - med) > ARTIFACT_TOLERANCE * med) {
        clean[base + i] = med;
        atomic_inc(&artifacts[dayBase + row]);
    }
}

/* ------------------------------------------------------------------------- */
/* 2. Per-day statistics                                                      */
/* ------------------------------------------------------------------------- */
/* Every variant produces, per day, one float4:
 *   .x = sum(x - pivot)       .y = sum((x - pivot)^2)
 *   .z = sum(d^2)             .w = count(|d| > PNN_THRESHOLD_MS)
 * where d[i] = x[i+1] - x[i]. Subtracting a per-day pivot (the first beat)
 * keeps the sums small so single-precision SDNN doesn't suffer catastrophic
 * cancellation. One work-group handles one day. */

__kernel void day_stats_scalar(__global const float* rr,
                               __global float4*      sums,
                               __global float*       pivots,
                               __local  float4*      scratch,
                               const uint n,
                               const uint stride,
                               const uint dayBase)
{
    const uint lid = get_local_id(0);
    const uint lsz = get_local_size(0);
    const uint row = get_group_id(1);
    __global const float* day = rr + row * stride;

    const float pivot = day[0];
    float4 acc = (float4)(0.0f);

    for (uint i = lid; i < n; i += lsz) {
        const float x = day[i] - pivot;
        acc.x += x;
        acc.y += x * x;
        if (i + 1 < n) {
            const float d = day[i + 1] - day[i];
            acc.z += d * d;
            acc.w += (fabs(d) > PNN_THRESHOLD_MS) ? 1.0f : 0.0f;
        }
    }

    const float4 total = wg_reduce4(acc, scratch);
    if (lid == 0) {
        sums[dayBase + row]   = total;
        pivots[dayBase + row] = pivot;
    }
}

__kernel __attribute__((vec_type_hint(float4)))
void day_stats_vec4(__global const float* rr,
                    __global float4*      sums,
                    __global float*       pivots,
                    __local  float4*      scratch,
                    const uint n,
                    const uint stride,
                    const uint dayBase)
{
    const uint lid = get_local_id(0);
    const uint lsz = get_local_size(0);
    const uint row = get_group_id(1);
    __global const float* day = rr + row * stride;

    const float pivot = day[0];
    const int4  lane  = (int4)(0, 1, 2, 3);
    const int4  nElem = (int4)((int)n);
    const int4  nDiff = (int4)((int)n - 1);
    const uint  nvec  = (n + 3u) / 4u;
    float4 acc = (float4)(0.0f);

    for (uint v = lid; v < nvec; v += lsz) {
        const float4 a = vload4(v, day);                 /* x[4v .. 4v+3]   */
        const float4 b = vload4(0, day + 4u * v + 1u);   /* x[4v+1 .. 4v+4] */
        const int4 idx    = lane + (int4)((int)(4u * v));
        const int4 inElem = idx < nElem;                 /* -1 = true, 0 = false */
        const int4 inDiff = idx < nDiff;

        const float4 x = select((float4)(0.0f), a - pivot, inElem);
        const float4 d = select((float4)(0.0f), b - a,     inDiff);
        const int4 big = (fabs(d) > (float4)(PNN_THRESHOLD_MS)) & inDiff;

        acc += (float4)(dot(x, (float4)(1.0f)),
                        dot(x, x),
                        dot(d, d),
                        (float)(-(big.x + big.y + big.z + big.w)));
    }

    const float4 total = wg_reduce4(acc, scratch);
    if (lid == 0) {
        sums[dayBase + row]   = total;
        pivots[dayBase + row] = pivot;
    }
}

__kernel __attribute__((vec_type_hint(float16)))
void day_stats_vec16(__global const float* rr,
                     __global float4*      sums,
                     __global float*       pivots,
                     __local  float4*      scratch,
                     const uint n,
                     const uint stride,
                     const uint dayBase)
{
    const uint lid = get_local_id(0);
    const uint lsz = get_local_size(0);
    const uint row = get_group_id(1);
    __global const float* day = rr + row * stride;

    const float pivot = day[0];
    const int16 lane  = (int16)(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const int16 nElem = (int16)((int)n);
    const int16 nDiff = (int16)((int)n - 1);
    const uint  nvec  = (n + 15u) / 16u;
    float4 acc = (float4)(0.0f);

    for (uint v = lid; v < nvec; v += lsz) {
        const float16 a = vload16(v, day);
        const float16 b = vload16(0, day + 16u * v + 1u);
        const int16 idx    = lane + (int16)((int)(16u * v));
        const int16 inElem = idx < nElem;
        const int16 inDiff = idx < nDiff;

        const float16 x = select((float16)(0.0f), a - pivot, inElem);
        const float16 d = select((float16)(0.0f), b - a,     inDiff);
        const int16 big = (fabs(d) > (float16)(PNN_THRESHOLD_MS)) & inDiff;

        acc += (float4)(hsum16(x), hsum16(x * x), hsum16(d * d), (float)(-hsum16i(big)));
    }

    const float4 total = wg_reduce4(acc, scratch);
    if (lid == 0) {
        sums[dayBase + row]   = total;
        pivots[dayBase + row] = pivot;
    }
}

/* float -> half storage. vstore_half4 rounds to nearest even. Storage-only
 * half (vload_half / vstore_half) is core OpenCL; no cl_khr_fp16 needed. */
__kernel void pack_half(__global const float* src,
                        __global half*        dst,
                        const uint count4)
{
    const uint i = get_global_id(0);
    if (i < count4) {
        vstore_half4(vload4(i, src), i, dst);
    }
}

/* Same as day_stats_vec4, but reads half-precision storage (2 bytes/beat)
 * and does all arithmetic in float. */
__kernel __attribute__((vec_type_hint(float4)))
void day_stats_half4(__global const half* rr,
                     __global float4*     sums,
                     __global float*      pivots,
                     __local  float4*     scratch,
                     const uint n,
                     const uint stride,
                     const uint dayBase)
{
    const uint lid = get_local_id(0);
    const uint lsz = get_local_size(0);
    const uint row = get_group_id(1);
    __global const half* day = rr + row * stride;

    const float pivot = vload_half(0, day);
    const int4  lane  = (int4)(0, 1, 2, 3);
    const int4  nElem = (int4)((int)n);
    const int4  nDiff = (int4)((int)n - 1);
    const uint  nvec  = (n + 3u) / 4u;
    float4 acc = (float4)(0.0f);

    for (uint v = lid; v < nvec; v += lsz) {
        const float4 a = vload_half4(v, day);
        const float4 b = vload_half4(0, day + 4u * v + 1u);
        const int4 idx    = lane + (int4)((int)(4u * v));
        const int4 inElem = idx < nElem;
        const int4 inDiff = idx < nDiff;

        const float4 x = select((float4)(0.0f), a - pivot, inElem);
        const float4 d = select((float4)(0.0f), b - a,     inDiff);
        const int4 big = (fabs(d) > (float4)(PNN_THRESHOLD_MS)) & inDiff;

        acc += (float4)(dot(x, (float4)(1.0f)),
                        dot(x, x),
                        dot(d, d),
                        (float)(-(big.x + big.y + big.z + big.w)));
    }

    const float4 total = wg_reduce4(acc, scratch);
    if (lid == 0) {
        sums[dayBase + row]   = total;
        pivots[dayBase + row] = pivot;
    }
}

/* ------------------------------------------------------------------------- */
/* 3. Finalize + classify                                                     */
/* ------------------------------------------------------------------------- */
/* Turns raw sums into metrics, packed in a float8 using numeric components:
 *   .s0 mean RR (ms)   .s1 mean HR (bpm)   .s2 RMSSD (ms)   .s3 SDNN (ms)
 *   .s4 pNN50 (%)      .s5 ln(RMSSD)       .s6 z-score      .s7 HR - baseline HR */
float8 finalize_day(const float4 s, const float pivot, const float n)
{
    const float meanOff = s.x / n;
    const float var     = fmax(s.y / n - meanOff * meanOff, 0.0f) * (n / (n - 1.0f));
    const float rmssd   = sqrt(s.z / (n - 1.0f));
    const float meanRR  = pivot + meanOff;

    return (float8)(meanRR,
                    60000.0f / meanRR,
                    rmssd,
                    sqrt(var),
                    100.0f * s.w / (n - 1.0f),
                    log(rmssd),
                    0.0f,
                    0.0f);
}

__kernel __attribute__((reqd_work_group_size(CLASSIFY_WG, 1, 1)))
void finalize_and_classify(__global const float4* sums,
                           __global const float*  pivots,
                           __constant float*      params,
                           __global float8*       metrics,
                           __global int*          status,
                           const uint n,
                           const uint numDays)
{
    const uint d = get_global_id(0);
    if (d >= numDays) return;            /* global size is padded to CLASSIFY_WG */

    const float fn = (float)n;
    float8 r = finalize_day(sums[d], pivots[d], fn);

    const uint window = (uint)params[P_WINDOW];
    const uint start  = (d > window) ? d - window : 0u;
    const uint count  = d - start;

    if (count < (uint)params[P_MIN_BASELINE]) {
        metrics[d] = r;
        status[d]  = STATUS_CALIBRATING;
        return;
    }

    /* Two-pass mean / SD of ln(RMSSD) and mean HR over the trailing window */
    float sumLn = 0.0f, sumHr = 0.0f;
    for (uint k = start; k < d; ++k) {
        const float8 b = finalize_day(sums[k], pivots[k], fn);
        sumLn += b.s5;
        sumHr += b.s1;
    }
    const float c    = (float)count;
    const float mu   = sumLn / c;
    float ss = 0.0f;
    for (uint k = start; k < d; ++k) {
        const float dev = finalize_day(sums[k], pivots[k], fn).s5 - mu;
        ss += dev * dev;
    }
    const float sd = fmax(sqrt(ss / c), params[P_SD_FLOOR]);

    r.s6 = (r.s5 - mu) / sd;             /* z-score of tonight's ln(RMSSD) */
    r.s7 = r.s1 - sumHr / c;             /* resting-HR delta vs baseline   */

    int st = STATUS_NORMAL;
    if (r.s6 < params[P_Z_STRAIN] || (r.s6 < 0.0f && r.s7 > params[P_HR_STRAIN])) {
        st = STATUS_STRAINED;
    } else if (r.s6 > params[P_Z_RECOVER] && r.s7 <= 0.0f) {
        st = STATUS_RECOVERED;
    }

    metrics[d] = r;
    status[d]  = st;
}
