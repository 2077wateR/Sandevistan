// One block owns a day. Keys, the stable permutation and all scans fit in
// at most 48 KiB. NVRTC supplies CUDA builtins without toolkit headers.
using u32 = unsigned;
using i64 = long long;
constexpr int WARPS = THREADS / 32;
constexpr int SIZE = THREADS * ITEMS;
constexpr u32 FULL = 0xffffffff;
static_assert(SIZE <= 8192 && WARPS <= 16 && ITEMS <= 16, "invalid rank tile");

__device__ __forceinline__ u32 sort_key(float value, bool keep) {
    u32 bits = __float_as_uint(value);
    if (bits == 0x80000000) bits = 0;  // Treat both zeros as one tie.
    return keep ? (bits >= 0x80000000 ? ~bits : bits ^ 0x80000000) : FULL;
}

__device__ __forceinline__ int bucket_count(int digit, int lane) {
    // Each of the first 16 lanes counts one bucket with four warp ballots.
    u32 peers = FULL;
    #pragma unroll
    for (int bit = 1; bit <= 8; bit *= 2) {
        u32 set = __ballot_sync(FULL, digit & bit);
        peers &= (lane & bit) ? set : ~set;
    }
    return __popc(peers);
}

__device__ __forceinline__ void radix(u32 *keys, u32 *ids, u32 *scratch) {
    auto indices = reinterpret_cast<unsigned short *>(scratch + SIZE);
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    // Each warp owns ITEMS consecutive 32-column stripes. Equal keys stay
    // in column order, including the invalid entries before the padding.
#ifdef WIDE_DOUBLE
    #pragma unroll 1
#else
    #pragma unroll
#endif
    for (int shift = 0; shift < 32; shift += 4) {
        int histogram = 0, dest[ITEMS];
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            int digit = (keys[j] >> shift) & 15;
            u32 peers = __match_any_sync(FULL, digit);
            dest[j] = __shfl_sync(FULL, histogram, digit) + __popc(peers & ((1u << lane) - 1));
            histogram += bucket_count(digit, lane);
        }
        if (lane < 16) scratch[warp * 16 + lane] = histogram;
        __syncthreads();

        int earlier = 0, total = 0;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            int c = scratch[w * 16 + (lane & 15)];
            earlier += w < warp ? c : 0;
            total += c;
        }
        int prefix = total;
        #pragma unroll
        for (int step = 1; step <= 8; step *= 2) {
            int prev = __shfl_up_sync(FULL, prefix, step);
            prefix += lane >= step ? prev : 0;
        }
        int base = prefix - total + earlier;
        __syncthreads();  // Finished reading histograms. Reuse for sorted keys.
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            int digit = (keys[j] >> shift) & 15;
            int pos = dest[j] + __shfl_sync(FULL, base, digit);
            scratch[pos] = keys[j];
            indices[pos] = ids[j];
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            int pos = (warp * ITEMS + j) * 32 + lane;
            keys[j] = scratch[pos];
            ids[j] = indices[pos];
        }
        __syncthreads();
    }
}

__device__ __forceinline__ u32 twice_rank(const u32 *sorted, int col, u32 key) {
    if (key == FULL) return 0;
    // Search only tied endpoints. Binary lifting also bounds all-equal rows.
    int lo = col, hi = col;
    if (col > 0 && sorted[col - 1] == key) {
        --lo;
        #pragma unroll
        for (int step = 4096; step; step >>= 1)
            if (lo >= step && sorted[lo - step] == key) lo -= step;
    }
    if (col + 1 < SIZE && sorted[col + 1] == key) {
        ++hi;
        #pragma unroll
        for (int step = 4096; step; step >>= 1)
            if (hi + step < SIZE && sorted[hi + step] == key) hi += step;
    }
    return lo + hi + 2;
}

#ifdef WIDE_DOUBLE
// A 64-bit key plus its permutation would need 80 KiB at width 8192.
// Stable low/high passes reuse the same 48 KiB. Carry eligibility in the
// unused top bit of the index so the second pass need not reload the mask.
using u64 = unsigned long long;
__device__ __forceinline__ u64 ordered_bits(double v) {
    u64 bits = __double_as_longlong(v);
    if (bits == (1ull << 63)) bits = 0;
    return bits >> 63 ? ~bits : bits ^ (1ull << 63);
}

__device__ __forceinline__ void radix64(const double *x, i64 width, const double *paired,
                                        const unsigned char *mask, bool top, bool finite,
                                        u32 *keys, u32 *ids, u32 *scratch) {
    int first = threadIdx.x / 32 * ITEMS * 32 + threadIdx.x % 32;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int col = first + 32 * j;
        double v = col < width ? x[col] : 0.;
        bool keep = col < width && (finite ? isfinite(v) : !isnan(v))
                    && (!paired || isfinite(paired[col])) && (!mask || mask[col]);
        keys[j] = keep ? u32(ordered_bits(top ? -v : v)) : FULL;
        ids[j] = col | (keep ? 0 : 0x8000);
    }
    radix(keys, ids, scratch);
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        bool keep = ids[j] < 0x8000;
        ids[j] &= 0x7fff;
        double v = keep ? x[ids[j]] : 0.;
        keys[j] = keep ? u32(ordered_bits(top ? -v : v) >> 32) : FULL;
    }
    radix(keys, ids, scratch);
}

// The high word alone cannot establish a tie. Compare original doubles
// through the stable permutation; excluded values form one final run.
__device__ __forceinline__ bool same64(const double *x, const u32 *sorted, int pos, u32 key, double v) {
    auto ids = reinterpret_cast<const unsigned short *>(sorted + SIZE);
    return sorted[pos] == key && (key == FULL || x[ids[pos]] == v);
}

__device__ __forceinline__ int bounds64(const double *x, const u32 *sorted, int pos, u32 key, u32 id) {
    double v = key == FULL ? 0. : x[id];
    int lo = pos, hi = pos;
    if (lo && same64(x, sorted, lo - 1, key, v)) {
        --lo;
        #pragma unroll 1
        for (int step = 4096; step; step >>= 1)
            if (lo >= step && same64(x, sorted, lo - step, key, v)) lo -= step;
    }
    if (hi + 1 < SIZE && same64(x, sorted, hi + 1, key, v)) {
        ++hi;
        #pragma unroll 1
        for (int step = 4096; step; step >>= 1)
            if (hi + step < SIZE && same64(x, sorted, hi + step, key, v)) hi += step;
    }
    // Match the Triton power-of-two padding for the excluded suffix.
    return (lo << 16) | (key == FULL ? 8191 : hi);
}

#ifdef PERMUTE
extern "C" __global__ __launch_bounds__(THREADS, 1)
void sort64(const double *factor, double *values, int *order, i64 time, i64 width, i64 top) {
    i64 row = blockIdx.y * time + blockIdx.x;
    const double *x = factor + row * width;
    extern __shared__ u32 shared[];
    int first = threadIdx.x / 32 * ITEMS * 32 + threadIdx.x % 32;
    u32 keys[ITEMS], ids[ITEMS];
    radix64(x, width, nullptr, nullptr, top, true, keys, ids, shared);
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int pos = first + j * 32;
        if (pos >= width) continue;
        order[row * width + pos] = ids[j];
        values[row * width + pos] = x[ids[j]];
    }
}
#elif defined(PORTFOLIO)
extern "C" __global__ __launch_bounds__(THREADS, 1)
void portfolio_order64(const double *factor, const unsigned char *mask, int *ranks, int *counts,
                       i64 time, i64 width, i64 start, i64 period, i64 rows, i64 top) {
    i64 row = blockIdx.y * rows + blockIdx.x;
    i64 day = blockIdx.x * period + start;
    const double *x = factor + (blockIdx.y * time + day) * width;
    extern __shared__ u32 shared[];
    int first = threadIdx.x / 32 * ITEMS * 32 + threadIdx.x % 32;
    u32 keys[ITEMS], ids[ITEMS];
    radix64(x, width, nullptr, mask + day * width, top, true, keys, ids, shared);
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int pos = first + j * 32;
        if (pos >= width) continue;
        ranks[row * width + ids[j]] = keys[j] != FULL ? pos : -1;
        if (pos == 0 && keys[j] == FULL) counts[row] = 0;
        if (keys[j] != FULL && (pos + 1 == width || shared[pos + 1] == FULL))
            counts[row] = pos + 1;
    }
}
#elif defined(ORDER)
extern "C" __global__ __launch_bounds__(THREADS, 1)
void return_order64(const double *returns, int *order, int *bounds, i64 width) {
    i64 row = blockIdx.x;
    const double *x = returns + row * width;
    extern __shared__ u32 shared[];
    int first = threadIdx.x / 32 * ITEMS * 32 + threadIdx.x % 32;
    u32 keys[ITEMS], ids[ITEMS];
    radix64(x, width, nullptr, nullptr, false, true, keys, ids, shared);
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int pos = first + j * 32;
        if (pos >= width) continue;
        order[row * width + pos] = ids[j];
        bounds[row * width + pos] = bounds64(x, shared, pos, keys[j], ids[j]);
    }
}
#elif defined(FACTOR)
extern "C" __global__ __launch_bounds__(THREADS, 1)
void factor_rank64(const double *factor, double *out, i64 time, i64 width, i64 average, i64 negate) {
    i64 row = blockIdx.y * time + blockIdx.x;
    const double *x = factor + row * width;
    extern __shared__ u32 shared[];
    int first = threadIdx.x / 32 * ITEMS * 32 + threadIdx.x % 32;
    u32 keys[ITEMS], ids[ITEMS];
    radix64(x, width, nullptr, nullptr, false, average, keys, ids, shared);
    // Finish all tie lookups before reusing the permutation for the divisor.
    int divisor = 0;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int pos = first + 32 * j;
        if (keys[j] != FULL) {
            if (pos + 1 == width || shared[pos + 1] == FULL) divisor = pos + 1;
            if (average) {
                int edges = bounds64(x, shared, pos, keys[j], ids[j]);
                keys[j] = (edges >> 16) + (edges & 65535) + 2;
            } else {
                keys[j] = 2 * (pos + 1);
            }
        } else if (!pos) divisor = 1;
    }
    __syncthreads();
    if (divisor) shared[SIZE] = divisor;
    __syncthreads();
    double count = shared[SIZE];
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int pos = first + j * 32;
        if (pos >= width) continue;
        double rank = __longlong_as_double(0x7ff8000000000000ll);
        if (keys[j] != FULL) {
            rank = __ddiv_rn(0.5 * keys[j], count);
            if (negate) rank = -rank;
        }
        out[row * width + ids[j]] = rank;
    }
}
#else
__device__ __forceinline__ void paired_ranks64(const double *x, const double *y, double *out,
                                                 i64 width, u32 *shared) {
    int first = threadIdx.x / 32 * ITEMS * 32 + threadIdx.x % 32;
    u32 keys[ITEMS], ids[ITEMS];
    radix64(x, width, y, nullptr, false, true, keys, ids, shared);
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int pos = first + j * 32;
        if (pos >= width) continue;
        double rank = __longlong_as_double(0x7ff8000000000000ll);
        if (keys[j] != FULL) {
            int edges = bounds64(x, shared, pos, keys[j], ids[j]);
            rank = 0.5 * ((edges >> 16) + (edges & 65535) + 2);
        }
        out[ids[j]] = rank;
    }
}

extern "C" __global__ __launch_bounds__(THREADS, 1)
void pair_rank64(const double *factor, const double *returns, double *out, i64 time, i64 width, i64 reverse) {
    i64 row = blockIdx.y * time + blockIdx.x;
    const double *x = factor + row * width;
    const double *y = returns + blockIdx.x * width;
    extern __shared__ u32 shared[];
    paired_ranks64(reverse ? y : x, reverse ? x : y, out + row * width, width, shared);
}

extern "C" __global__ __launch_bounds__(THREADS, 1)
void pair_portfolio_order64(const double *factor, const double *returns, const unsigned char *mask,
                            double *out, int *ranks, int *counts,
                            i64 time, i64 width, i64 start, i64 period, i64 rows) {
    i64 day = blockIdx.x;
    i64 offset = (blockIdx.y * time + day) * width;
    const double *x = factor + offset;
    const double *y = returns + day * width;
    extern __shared__ u32 shared[];
    if (day < start || (day - start) % period) {
        paired_ranks64(x, y, out + offset, width, shared);
        return;
    }

    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int first = warp * ITEMS * 32 + lane;
    const unsigned char *tradable = mask + day * width;
    u32 keys[ITEMS], ids[ITEMS], eligible[ITEMS];
    int edges[ITEMS];
    radix64(x, width, nullptr, nullptr, false, true, keys, ids, shared);
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int pos = first + j * 32;
        u32 id = ids[j];
        bool finite = keys[j] != FULL;
        edges[j] = finite ? bounds64(x, shared, pos, keys[j], id) : 0;
        // Two integer scans can share a word. Neither count exceeds SIZE.
        eligible[j] = u32(finite && isfinite(y[id])) | (u32(finite && tradable[id]) << 16);
    }
    __syncthreads();  // Done reading sorted keys and ties; reuse the rank workspace.

    u32 carry = 0;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        u32 prefix = eligible[j];
        #pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            u32 previous = __shfl_up_sync(FULL, prefix, step);
            if (lane >= step) prefix += previous;
        }
        shared[first + j * 32] = carry + prefix;
        carry += __shfl_sync(FULL, prefix, 31);
    }
    if (lane == 0) shared[SIZE + warp] = carry;
    __syncthreads();

    u32 base = 0;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w)
        if (w < warp) base += shared[SIZE + w];
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) shared[first + j * 32] += base;
    __syncthreads();

    i64 row = blockIdx.y * rows + (day - start) / period;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int pos = first + j * 32;
        if (pos >= width) continue;
        double rank = __longlong_as_double(0x7ff8000000000000ll);
        if (eligible[j] & 1) {
            int lo = edges[j] >> 16, hi = edges[j] & 65535;
            u32 left = lo ? shared[lo - 1] & 65535 : 0;
            u32 right = shared[hi] & 65535;
            rank = 0.5 * (left + right + 1);
        }
        out[offset + ids[j]] = rank;
        ranks[row * width + ids[j]] = eligible[j] >> 16 ? int(shared[pos] >> 16) - 1 : -1;
    }
    if (threadIdx.x == 0) counts[row] = shared[SIZE - 1] >> 16;
}
#endif
#elif defined(PORTFOLIO)
extern "C" __global__ __launch_bounds__(THREADS)
void portfolio_order(const float *factor, const unsigned char *mask, int *indices, int *ranks, int *counts,
                     i64 time, i64 width, i64 start, i64 period, i64 rows, i64 masked, i64 top) {
    extern __shared__ u32 shared[];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    i64 row = blockIdx.y * rows + blockIdx.x;
    i64 day = blockIdx.x * period + start;
    const float *x = factor + (blockIdx.y * time + day) * width;
    u32 keys[ITEMS], ids[ITEMS];
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int col = (warp * ITEMS + j) * 32 + lane;
        float v = col < width ? x[col] : 0.f;
        bool keep = col < width && isfinite(v) && (!masked || mask[day * width + col]);
        keys[j] = sort_key(top ? -v : v, keep);
        ids[j] = col;
    }
    radix(keys, ids, shared);
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int col = (warp * ITEMS + j) * 32 + lane;
        if (col < width) {
            if (!masked) indices[row * width + col] = ids[j];
            ranks[row * width + ids[j]] = keys[j] != FULL ? col : -1;
        }
        // One lane owns the last valid entry, or the first invalid entry
        // when the row is empty. No separate block reduction is needed.
        if (col == 0 && keys[j] == FULL) counts[row] = 0;
        if (keys[j] != FULL && (col + 1 == width || shared[col + 1] == FULL))
            counts[row] = col + 1;
    }
}
#elif defined(FACTOR)
// Let the compiler budget registers for one resident tile. Inferring a
// second block from the thread count alone can spill the 13/14-warp tiles.
extern "C" __global__ __launch_bounds__(THREADS, 1)
void factor_rank(const float *src, float *out, i64 time, i64 width, i64 average, i64 negate) {
    extern __shared__ u32 shared[];
    int first = (threadIdx.x / 32) * ITEMS * 32 + threadIdx.x % 32;
    i64 row = (blockIdx.y * time + blockIdx.x) * width;
    u32 keys[ITEMS], ids[ITEMS];
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int col = first + j * 32;
        float v = col < width ? src[row + col] : 0.f;
        // Ordinal ranks keep infinities. Average ranks exclude them.
        keys[j] = sort_key(v, col < width && (average ? isfinite(v) : !isnan(v)));
        ids[j] = col;
    }
    radix(keys, ids, shared);
    // The index buffer is dead after the final gather. Use its first word
    // for the divisor, including the empty-row convention of a count of one.
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int col = first + j * 32;
        if (col == 0 && keys[j] == FULL) shared[SIZE] = 1;
        if (keys[j] != FULL && (col + 1 == width || shared[col + 1] == FULL))
            shared[SIZE] = col + 1;
    }
    __syncthreads();
    float count = shared[SIZE];
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int col = first + j * 32;
        if (ids[j] < width) {
            float rank = average ? 0.5f * twice_rank(shared, col, keys[j]) : float(col + 1);
            float pct = keys[j] != FULL ? __fdiv_rn(rank, count) : __int_as_float(0x7fc00000);
            out[row + ids[j]] = negate ? -pct : pct;
        }
    }
}
#else
__device__ __forceinline__ i64 block_sum(int x, i64 *scratch, int lane, int warp) {
    i64 a = x;
    #pragma unroll
    for (int d = 16; d; d >>= 1) a += __shfl_down_sync(FULL, a, d);
    if (!lane) scratch[warp] = a;
    __syncthreads();
    a = lane < WARPS ? scratch[lane] : 0;
    #pragma unroll
    for (int d = 16; d; d >>= 1) a += __shfl_down_sync(FULL, a, d);
    return a;
}

extern "C" __global__ __launch_bounds__(THREADS)
void ordered_spearman(const float *factor, const float *returns, const int *edges, const int *order,
                      float *out, i64 days, i64 width, i64 stride) {
    extern __shared__ i64 storage[];
    auto scratch = reinterpret_cast<u32 *>(storage);
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int first = warp * ITEMS * 32 + lane;
    i64 row = blockIdx.x * width;
    const float *x = factor + blockIdx.y * stride + row;
    u32 keys[ITEMS], ids[ITEMS];
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int col = first + j * 32;
        float v = col < width ? x[col] : 0.f;
        keys[j] = sort_key(v, col < width && isfinite(v) && isfinite(returns[row + col]));
        ids[j] = col;
    }
    radix(keys, ids, scratch);
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) keys[j] = twice_rank(scratch, first + j * 32, keys[j]);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) scratch[ids[j]] = keys[j];
    __syncthreads();

    // Gather in return order, then count only the valid pairs through
    // each position. The paired universe can change with the parameter.
    int prefix = 0;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int col = first + j * 32;
        keys[j] = col < width ? scratch[order[row + col]] : 0;
        u32 paired = __ballot_sync(FULL, keys[j] != 0);
        ids[j] = prefix + __popc(paired & (FULL >> (31 - lane)));
        prefix += __popc(paired);
    }
    if (!lane) scratch[SIZE + warp] = prefix;
    __syncthreads();
    int count = 0, offset = 0;
    #pragma unroll
    for (int i = 0; i < WARPS; ++i) {
        int v = scratch[SIZE + i];
        count += v;
        offset += i < warp ? v : 0;
    }
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) scratch[first + j * 32] = offset + ids[j];
    __syncthreads();

    // Per-thread sums fit int32 since ITEMS * (SIZE - 1)^2 < 2^31.
    int xy = 0, xx = 0, yy = 0;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        if (keys[j]) {
            int bounds = edges[row + first + j * 32];
            int lo = bounds >> 16, hi = bounds & 65535;
            int dx = int(keys[j]) - count - 1;
            int dy = int((lo ? scratch[lo - 1] : 0) + scratch[hi]) - count;
            xy += dx * dy;
            xx += dx * dx;
            yy += dy * dy;
        }
    }
    __syncthreads();
    double cov = block_sum(xy, storage, lane, warp);
    double vx = block_sum(xx, storage + WARPS, lane, warp);
    double vy = block_sum(yy, storage + 2 * WARPS, lane, warp);
    if (!threadIdx.x) {
        out[blockIdx.y * days + blockIdx.x] = count >= 2 && vx > 0 && vy > 0
            ? float(fmin(1., fmax(-1., cov / sqrt(vx * vy)))) : __int_as_float(0x7fc00000);
    }
}
#endif
