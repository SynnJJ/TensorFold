// DeepSeek-V4.1 indexer top-512, a threadgroup a row: stable rank, NaN as -inf, -0 as +0, ascending indices, then -1.
#include <metal_stdlib>
using namespace metal;

#ifndef TF_CTL
#define TF_CTL 0 // planted faults: 1 NaN ranks highest, 2 ties go to the higher index, 3 last score dropped, 4 input write
#endif
#define TF_TG 1024u
#define TF_K 512u
#define TF_BINS 2048u

struct TfTopk512Args {
  uint width; // scores a row (the row stride)
};

inline uint tf_topk512_key(uint u) {
  if ((u & 0x7fffffffu) > 0x7f800000u) u = TF_CTL == 1 ? 0x7f800000u : 0xff800000u;
  if (u == 0x80000000u) u = 0u;
  return (u >> 31) ? ~u : (u | 0x80000000u);
}

// The bin holding the k-th largest key (bins scanned from the top) and the keys in the bins above it.
inline uint2 tf_topk512_pick(threadgroup atomic_uint* bins, uint k, threadgroup uint* sc, uint tid, uint lane, uint simd) {
  const uint a = atomic_load_explicit(bins + (TF_BINS - 1u - 2u * tid), memory_order_relaxed);
  const uint b = atomic_load_explicit(bins + (TF_BINS - 2u - 2u * tid), memory_order_relaxed);
  const uint local = a + b, ex = simd_prefix_exclusive_sum(local);
  if (lane == 31u) sc[simd] = ex + local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = ex;
  for (uint s = 0; s < simd; ++s) before += sc[s];
  if (before < k && before + local >= k) {
    const bool first = before + a >= k;
    sc[32] = TF_BINS - (first ? 1u : 2u) - 2u * tid;
    sc[33] = first ? before : before + a;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 r = uint2(sc[32], sc[33]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

inline void tf_topk512_row(device const uint* s, device int* out, uint n, device const uint* list, bool compact,
    threadgroup atomic_uint* bins, threadgroup uint* sc, threadgroup uint* part, uint tid, uint lane, uint simd) {
  const uint keep = min(n, TF_K);
  const uint m = (TF_CTL == 3 && n > 0u) ? n - 1u : n;
#if TF_CTL == 4
  if (tid == 0u && n > 0u) ((device uint*)s)[0] ^= 1u;
#endif
  uint threshold = 0u, above = 0u, ties = 0u;
  if (n > TF_K) {
    uint prefix = 0u, k = TF_K;
    for (uint pass = 0; pass < 3u; ++pass) {
      const uint shift = pass == 0u ? 21u : (pass == 1u ? 10u : 0u);
      const uint mask = pass == 2u ? 0x3ffu : 0x7ffu;
      const uint up = pass == 1u ? 21u : 10u;
      for (uint i = tid; i < TF_BINS; i += TF_TG) atomic_store_explicit(bins + i, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (pass == 0u) {
        uint b3 = 0u;
        for (uint i = tid; i < m; i += TF_TG) {
          const uint bin = tf_topk512_key(s[compact ? list[i] : i]) >> 21u;
          if (bin == 3u) ++b3;
          else atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
        }
        const uint sb3 = simd_sum(b3);
        if (lane == 0u && sb3 != 0u) atomic_fetch_add_explicit(bins + 3u, sb3, memory_order_relaxed);
      } else {
        for (uint i = tid; i < m; i += TF_TG) {
          const uint key = tf_topk512_key(s[compact ? list[i] : i]);
          if ((key >> up) == prefix) atomic_fetch_add_explicit(bins + ((key >> shift) & mask), 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint2 r = tf_topk512_pick(bins, k, sc, tid, lane, simd);
      prefix = (prefix << (pass == 2u ? 10u : 11u)) | r.x;
      k -= r.y;
      above += r.y;
    }
    threshold = prefix;
    ties = atomic_load_explicit(bins + (prefix & 0x3ffu), memory_order_relaxed);
  }
  const uint wanted = keep - above; // keys equal to the threshold that make the set: the lowest indices
  const uint skip = TF_CTL == 2 ? ties - wanted : 0u;
  uint gt_run = 0u, eq_run = 0u;
  for (uint base = 0; base < m && gt_run + min(eq_run, wanted) < keep; base += TF_TG) {
    const uint i = base + tid;
    const uint key = i < m ? tf_topk512_key(s[compact ? list[i] : i]) : 0u;
    const uint gt = (i < m && (n <= TF_K || key > threshold)) ? 1u : 0u;
    const uint eq = (i < m && n > TF_K && key == threshold) ? 1u : 0u;
    const uint packed = gt | (eq << 16);
    const uint ex = simd_prefix_exclusive_sum(packed);
    threadgroup uint* p = part + 32u * ((base / TF_TG) & 1u);
    if (lane == 31u) p[simd] = ex + packed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = ex, total = 0u;
    for (uint q = 0; q < 32u; ++q) {
      const uint v = p[q];
      before += q < simd ? v : 0u;
      total += v;
    }
    const uint gt_x = gt_run + (before & 0xffffu), eq_x = eq_run + (before >> 16);
    const uint eq_taken = TF_CTL == 2 ? (eq_x > skip ? eq_x - skip : 0u) : min(eq_x, wanted);
    if (gt != 0u || (eq != 0u && (TF_CTL == 2 ? eq_x >= skip : eq_x < wanted))) out[gt_x + eq_taken] = int(compact ? list[i] : i);
    gt_run += total & 0xffffu;
    eq_run += total >> 16;
  }
  for (uint i = keep + tid; i < TF_K; i += TF_TG) out[i] = -1;
}

[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_topk512(
    constant TfTopk512Args& args [[buffer(0)]],
    device const uint* scores [[buffer(1)]],
    device const int* visible [[buffer(2)]],
    device int* selected [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint bins[TF_BINS];
  threadgroup uint sc[34], part[64];
  const uint n = min(uint(max(visible[row], 0)), args.width);
  device const uint* s = scores + ulong(row) * args.width;
  device int* out = selected + ulong(row) * TF_K;
  tf_topk512_row(s, out, n, nullptr, false, bins, sc, part, tid, lane, simd);
}

// Decode: split a row into 4K chunks (the last absorbs the remainder). Each
// chunk uses 1024 ushorts of the now-free candidate score scratch. The upper
// tail of a coarse histogram is a superset of the exact answer. Compact it in
// input order so the final radix pass has exactly the original tie order.
struct TfTopSplit {
  uint width, chunks;
};

// Monotone in tf_topk512_key. Spend the bins on the middle 16 exponents of
// each sign. Saturation only increases the size of the candidate set.
inline uint tf_top_bin(uint key) {
  const uint mag = key >> 31 ? key : ~key;
  const uint b = clamp((mag >> 18) & 8191u, 119u * 32, 135u * 32 - 1) - 119u * 32;
  return key >> 31 ? 512 + b : 511 - b;
}

[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_top_hist(constant TfTopSplit& a [[buffer(0)]], device const uint* scores [[buffer(1)]],
    device const int* visible [[buffer(2)]], device ushort* hist [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint bins[1024];
  threadgroup uint part[32];
  const uint n = min(uint(max(visible[tg.y], 0)), a.width);
  const uint end = tg.x + 1 == a.chunks ? n : min(n, (tg.x + 1) * 4096);
  atomic_store_explicit(bins + tid, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint zeros = 0;
  for (uint i = tg.x * 4096 + tid; i < end; i += TF_TG) {
    const uint b = tf_top_bin(tf_topk512_key(scores[tg.y * a.width + i]));
    if (b == 0) ++zeros;
    else atomic_fetch_add_explicit(bins + b, 1, memory_order_relaxed);
  }
  const uint z = simd_sum(zeros);
  if (!lane && z) atomic_fetch_add_explicit(bins, z, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint b = 1023 - tid;
  uint count = simd_prefix_inclusive_sum(atomic_load_explicit(bins + b, memory_order_relaxed));
  if (lane == 31) part[sg] = count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  count += simd_sum(lane < sg ? part[lane] : 0u);
  hist[(tg.y * a.chunks + tg.x) * 1024 + b] = ushort(count);
}

// The selected buffer temporarily holds the cutoff, total and exclusive chunk offsets.
[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_top_cut(constant TfTopSplit& a [[buffer(0)]], device uint* sel [[buffer(3)]],
    device const ushort* hist [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint part[32];
  hist += row * a.chunks * 1024;
  sel += row * TF_K;
  uint total = 0;
  for (uint c = 0; c < a.chunks; ++c) total += hist[c * 1024 + tid];
  const uint b = simd_max(total >= TF_K ? tid : 0u);
  if (!lane) part[sg] = b;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const uint cut = simd_max(part[lane]);
    uint offset = 0;
    for (uint i = 0; i < a.chunks; i += 32) {
      const uint count = i + lane < a.chunks ? hist[(i + lane) * 1024 + cut] : 0;
      sel[2 + i + lane] = offset + simd_prefix_exclusive_sum(count);
      offset += simd_sum(count);
    }
    if (!lane) { sel[0] = cut; sel[1] = offset; }
  }
}

// Reuse the histogram storage as an ordered index list. A broad cutoff bin
// can exceed the list bound, in which case finish scans the original scores.
[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_top_compact(constant TfTopSplit& a [[buffer(0)]], device const uint* scores [[buffer(1)]],
    device const int* visible [[buffer(2)]], device const uint* sel [[buffer(3)]],
    device uint* list [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  sel += tg.y * TF_K;
  if (sel[1] > a.chunks * 512) return;
  list += tg.y * a.chunks * 512;
  const uint n = min(uint(max(visible[tg.y], 0)), a.width);
  const uint end = tg.x + 1 == a.chunks ? n : min(n, (tg.x + 1) * 4096);
  uint offset = sel[2 + tg.x];
  threadgroup uint part[64];
  for (uint base = tg.x * 4096; base < end; base += TF_TG) {
    const uint i = base + tid;
    const uint take = i < end && tf_top_bin(tf_topk512_key(scores[tg.y * a.width + i])) >= sel[0];
    const uint ex = simd_prefix_exclusive_sum(take);
    threadgroup uint* p = part + 32 * ((base / TF_TG) & 1);
    if (lane == 31) p[sg] = ex + take;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint v = p[lane];
    const uint before = simd_sum(lane < sg ? v : 0u);
    if (take) list[offset + before + ex] = i;
    offset += simd_sum(v);
  }
}

[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_top_finish(
    constant TfTopSplit& args [[buffer(0)]],
    device const uint* scores [[buffer(1)]],
    device const int* visible [[buffer(2)]],
    device int* selected [[buffer(3)]],
    device const uint* list [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint bins[TF_BINS];
  threadgroup uint sc[34], part[64];
  device int* out = selected + row * TF_K;
  const uint count = uint(out[1]);
  const bool compact = count <= args.chunks * 512;
  const uint n = compact ? count : min(uint(max(visible[row], 0)), args.width);
  threadgroup_barrier(mem_flags::mem_device);
  tf_topk512_row(scores + row * args.width, out, n, list + row * args.chunks * 512, compact, bins, sc, part, tid, lane, simd);
}
