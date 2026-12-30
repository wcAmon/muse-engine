// 矩陣乘法。一個 CTA 做一組（8 條 strip）權重 x 16*MT 個 token：8 個 warp 各負責一條 strip（32 列權重），沿 K 方向累加在暫存器裡。
// 每一步的權重（9216B）與 activation 由 cp.async.bulk 搬進 shared memory 的環狀緩衝，計算只讀 shared memory。
// 每一格有一個 mbarrier（full：資料到齊）；用完的格子要補貨（送出後面第 N 步的搬移），有兩種做法：
//   專職：第 9 個 warp 只用一個執行緒搬資料，用另一個 mbarrier（empty）得知 8 個 warp 都用完了。最快，但有一個 sub-partition 要擠 3 個 warp，每個 warp 只能用 152 個暫存器，token 多就放不下；
//   認領：每個 warp 用完就把該格的計數加一，並查看前幾步的格子滿 8 了沒，滿了就用 CAS 認領。不會停下來等，而且通常由領先的 warp 做到。
//   （試過而不行的：由最後用完的 warp 補——它本來就落後，再加工作就成了每一步的關鍵路徑，慢一倍；輪值並等待——等於每一步都同步一次。）
#include "ops.h"
#include "mma.h"
#include "vit.h"
#include <type_traits>
#ifndef W_EV
#define W_EV 1  // 1：權重讀完即標記為最先淘汰（只有量測 kernel 本身的速度時才設 0）
#endif
#ifndef R_D
#define R_D 1   // 認領：查看幾步之前的格子
#endif
#ifndef DED_MT
#define DED_MT 6  // token 組數不超過這個就用專職的搬運 warp
#endif
#ifndef B_PD
#define B_PD 8  // 批次模式：權重提早幾個 k 步進 L2；由各 token 組輪流負責，平均分攤
#endif
#define UR _Pragma("unroll")
#ifdef MM_CLK  // 量測用：把各階段的 globaltimer 寫到 a.bias
#define TICK(i) if (threadIdx.x == 0 && a.bias) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); ((unsigned long long*)a.bias)[blockIdx.x * 8 + i] = t_; }
#else
#define TICK(i)
#endif

__device__ __forceinline__ float cap_logit(float x) { return SOFTCAP * tanhf(x * (OUT_MULT / SOFTCAP)); }
__device__ __forceinline__ uint32_t quad_transpose(uint32_t u, int tid) {  // quad 內 4x4 byte 轉置
  uint32_t p = __shfl_xor_sync(0xffffffffu, u, 1);
  u = (tid & 1) ? (((p >> 8) & 0x00FF00FFu) | (u & 0xFF00FF00u)) : ((u & 0x00FF00FFu) | ((p & 0x00FF00FFu) << 8));
  p = __shfl_xor_sync(0xffffffffu, u, 2);
  return (tid & 2) ? ((p >> 16) | (u & 0xFFFF0000u)) : ((u & 0xFFFFu) | (p << 16));
}
// 一個 unit 的權重或一塊 activation，都含 scale；p：shared memory 位址（已加上 lane * 32）
struct Frag { uint32_t r[8], s; };
__device__ __forceinline__ void ldf(Frag& f, uint32_t p, int so) { sm_ld32(f.r, p); f.s = sm_ld4(p + so); }
template <int H> __device__ __forceinline__ void mma4(float (&c)[4][4], const Frag& x, const Frag& w) {
  mma_nvfp4<H, 0>(c[0], x.r[4 * H], x.r[4 * H + 1], x.r[4 * H + 2], x.r[4 * H + 3], w.r[0], w.r[1], x.s, w.s);
  mma_nvfp4<H, 1>(c[1], x.r[4 * H], x.r[4 * H + 1], x.r[4 * H + 2], x.r[4 * H + 3], w.r[2], w.r[3], x.s, w.s);
  mma_nvfp4<H, 2>(c[2], x.r[4 * H], x.r[4 * H + 1], x.r[4 * H + 2], x.r[4 * H + 3], w.r[4], w.r[5], x.s, w.s);
  mma_nvfp4<H, 3>(c[3], x.r[4 * H], x.r[4 * H + 1], x.r[4 * H + 2], x.r[4 * H + 3], w.r[6], w.r[7], x.s, w.s);
}
// 環狀緩衝的排列：每格是一步的權重（8 條 strip 各 1152B）接著 NB 塊 activation；最後放這些 token 的 scale 與每條 strip 的 scale（兩波輪替）
template <int MT, int ND, bool BATCH> struct Ring {
  static constexpr bool DED = MT <= DED_MT && !BATCH;
  static constexpr int MJ = (MT + 1) / 2, NB = ND * MJ, XB = NB * BLK, SLOT = CELL + XB, TAIL = 64 * MT + 128, FIT = (SMEM_MAX - TAIL - 256) / SLOT, N = FIT < 8 ? FIT : 8, BYTES = N * SLOT + TAIL, D = R_D < N - 1 ? R_D : N - 2;
#ifndef DED_REGS
#define DED_REGS 152  // 一個 sub-partition 共 512 個（以 warp 計）：3 個 warp 加上常駐的預抓器（48）
#endif
  static constexpr int REGS = DED ? DED_REGS : 232, WARPS = SG + DED;
};
// 沿 K 累加 steps 步。slot、par：目前用到第幾格、第幾輪（跨波延續）。x、f 各兩份輪流用，下一塊在目前的 mma 執行時先載入（迴圈展開兩次，不搬移暫存器）
template <int MT, int ND, bool BATCH, class F> __device__ __forceinline__ void mm_loop(const int steps, const uint32_t sm, const uint32_t full, const uint32_t empty, int& t, int& slot, uint32_t& par, const int w, const int lane, float (&c)[MT][4][4], F issue) {
  using R = Ring<MT, ND, BATCH>; constexpr int NB = R::NB; const int so = 1024 - lane * 28; const uint32_t wo = w * BLK + lane * 32, xo = CELL + lane * 32; Frag f[2], x[2]; uint32_t p = sm + slot * R::SLOT, old = 0;
  auto claim = [&](int k, int cur) { if (old == SG) issue(k - R::D + R::N, cur >= R::D ? cur - R::D : cur - R::D + R::N, false); };
  mb_wait(full + slot * 8, par); ldf(f[0], p + wo, so); ldf(x[0], p + xo, so);
  for (int k = 0;;) UR for (int u = 0; u < 2; u++) {
    const int cur = slot; uint32_t pn = p;
    UR for (int i = 0; i < NB; i++) { const int j = i % R::MJ, q = (u * NB + i) & 1;
      if (i + 1 < NB) ldf(x[q ^ 1], p + xo + (i + 1) * BLK, so);
      else { if (++slot == R::N) slot = 0, par ^= 1, pn = sm; else pn = p + R::SLOT; if (k + 1 < steps) { mb_wait(full + slot * 8, par); ldf(f[u ^ 1], pn + wo, so); ldf(x[q ^ 1], pn + xo, so); } }
      mma4<0>(c[2 * j], x[q], f[u]); if constexpr (MT > 1) if (2 * j + 1 < MT) mma4<1>(c[2 * j + 1 < MT ? 2 * j + 1 : 0], x[q], f[u]);
      if constexpr (!R::DED) if (i == 0) claim(k - 1, cur ? cur - 1 : R::N - 1); }  // 上一步的 CAS 結果到這時才看，不必停下來等
    // 這一格的資料都已進暫存器（上面的 mma 用到它們）
    if constexpr (R::DED) { if (lane == 0) mb_arrive(empty + cur * 8); }
    else { old = 0; if (lane == 0) { sm_inc(empty + cur * 8); if (t >= R::D) old = sm_cas(empty + (cur >= R::D ? cur - R::D : cur - R::D + R::N) * 8, SG, 0); } }
    p = pn; t++; if (++k >= steps) { if constexpr (!R::DED) claim(k - 1, cur); return; }
  }
}
// 收尾：累加器 -> 輸出。gs、s0_、s1_：每 8 個 token 與每 16 列的 scale
template <int MT, int EPI> __device__ __forceinline__ void mm_out(const MMArgs& a, const int strip, const int sp, const int mb, const int lane, float (&c)[MT][4][4], const float (&gs)[2 * MT], const float s0_, const float s1_, float (&Z)[2 * MT]) {
  constexpr int MJ = (MT + 1) / 2; const int g = lane >> 2, tid = lane & 3;
  UR for (int m = 0; m < MT; m++) {
    if constexpr (EPI == E_SWIGLU) {  // silu(gate)*up，直接量化成 FP4 寫成下一個矩陣乘法的輸入
      uint32_t u = 0, sb[2]; const int kb = strip & 3;
      UR for (int h = 0; h < 2; h++) {
        const float ag = gs[2 * m + h], s0 = s0_ * ag, s1 = s1_ * ag; float v[2][2], mx = 0;
        UR for (int n = 0; n < 2; n++) UR for (int e = 0; e < 2; e++) { v[n][e] = silu_a(c[m][n][2 * h + e] * s0) * (c[m][n + 2][2 * h + e] * s1); mx = fmaxf(mx, fabsf(v[n][e])); }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float sv; sb[h] = f32_to_ue4m3v(mx * a.ogs * (1.f / 6.f), sv); const float f = a.ogs * rcp_a(sv);
        u |= f32x2_to_fp4x2(v[0][0] * f, v[0][1] * f) << (16 * h); u |= f32x2_to_fp4x2(v[1][0] * f, v[1][1] * f) << (16 * h + 8);
      }
      u = quad_transpose(u, tid); const int hi = tid >> 1, n = tid & 1;
      uint8_t* B = (uint8_t*)a.out + (((size_t)mb * (FF >> 6) + (strip >> 2)) * MJ + (m >> 1)) * BLK;
      if ((mb * MT + m) * 16 + hi * 8 + g < a.T) {
        *(uint32_t*)(B + (4 * g + (kb & 1) * 2 + n) * 32 + (m & 1) * 16 + (hi + 2 * (kb >> 1)) * 4) = u;
        if (n == 0) *(B + 1024 + (4 * g + (m & 1) * 2 + hi) * 4 + kb) = (uint8_t)sb[hi];
      }
    } else if constexpr (EPI == E_GELU8) {
      if (!(m & 1)) { const int t0 = (mb * MT + m) * 16; if (t0 >= a.T) continue; float v[4][4][2];
        UR for (int k = 0; k < 4; k++) { const float ag = gs[(2 * m + k) % (2 * MT)];
          UR for (int n = 0; n < 4; n++) UR for (int e = 0; e < 2; e++) v[k][n][e] = vgelu(c[(m + (k >> 1)) % MT][n][2 * (k & 1) + e] * (n < 2 ? s0_ : s1_) * ag + a.bias[strip * 32 + n * 8 + 2 * tid + e]); }
        put_a8((uint8_t*)a.out, t0, strip, a.g.strips * 32, v, lane); }
    } else if constexpr (EPI == E_SWF16) {
      UR for (int h = 0; h < 2; h++) {
        const int t = (mb * MT + m) * 16 + h * 8 + g; if (t >= a.T) continue; const float ag = gs[2 * m + h], s0 = s0_ * ag, s1 = s1_ * ag;
        UR for (int n = 0; n < 2; n++) { float v[2]; UR for (int e = 0; e < 2; e++) v[e] = silu_a(c[m][n][2 * h + e] * s0) * (c[m][n + 2][2 * h + e] * s1);
          *(uint32_t*)((uint16_t*)a.out + (size_t)t * a.ldo + strip * 16 + n * 8 + 2 * tid) = pack_f16x2(v[0], v[1]); }
      }
    } else {
      UR for (int h = 0; h < 2; h++) {
        const int t = (mb * MT + m) * 16 + h * 8 + g; if (t >= a.T) continue; const float ag = gs[2 * m + h], s0 = s0_ * ag, s1 = s1_ * ag;
        if constexpr (EPI == E_F16) { uint32_t u[4];
          UR for (int n = 0; n < 4; n++) u[n] = pack_f16x2(c[m][n][2 * h] * (n < 2 ? s0 : s1), c[m][n][2 * h + 1] * (n < 2 ? s0 : s1));
          quad_t4(u, tid); *(uint4*)((uint16_t*)a.out + (size_t)(sp * PTS + t) * a.ldo + strip * 32 + tid * 8) = make_uint4(u[0], u[1], u[2], u[3]);
        } else UR for (int n = 0; n < 4; n++) {
          const float x0 = c[m][n][2 * h] * (n < 2 ? s0 : s1), x1 = c[m][n][2 * h + 1] * (n < 2 ? s0 : s1);
          if constexpr (EPI == E_F32) *(float2*)((float*)a.out + (size_t)t * a.ldo + strip * 32 + n * 8 + 2 * tid) = make_float2(x0, x1);
          else { const float th = a.h.thr[t];
            UR for (int e = 0; e < 2; e++) { const float x = e ? x1 : x0; if (x >= th) { const int p = atomicAdd(a.h.cnt + t, 1); if (p < a.h.cap) { a.h.cv[(size_t)t * a.h.cap + p] = x; a.h.ci[(size_t)t * a.h.cap + p] = a.h.ids[strip] + n * 8 + 2 * tid + e; } } }
            if (a.h.z) Z[2 * m + h] += __expf(cap_logit(x0)) + __expf(cap_logit(x1)); }
        }
      }
    }
  }
}
template <int MT, int ND, int EPI, bool BATCH> __global__ __maxnreg__((Ring<MT, ND, BATCH>::REGS)) void k_mm(__grid_constant__ const MMArgs a, int groups) {
  using R = Ring<MT, ND, BATCH>; __shared__ __align__(128) uint8_t buf[R::BYTES]; __shared__ uint64_t bar[2 * R::N]; const int w = threadIdx.x >> 5, lane = threadIdx.x & 31; const uint32_t sm = sm_addr(buf), full = sm_addr(bar), empty = full + R::N * 8, tail = sm + R::N * R::SLOT;
  TICK(0)  // 這個 CTA 的工作：第 g 組 strip、第 sp 段、第 mb 組 token；不切 K 的矩陣依序做第 w0 波起的 nv 波
  int g = 0, sp = 0, mb = 0, nv = 1, v = 0; const bool waves = !BATCH && a.g.n == 1;
  if constexpr (BATCH) { g = a.g0 + blockIdx.x / groups; mb = blockIdx.x % groups; } else if (!waves) { const int m = a.g.G - a.g0; g = a.g0 + blockIdx.x % m; sp = blockIdx.x / m; } else nv = a.w1 - a.w0 - ((int)blockIdx.x >= a.g.wave_groups(a.w1 - 1));
  const int k0 = BATCH || waves ? 0 : a.g.k0(sp), steps = BATCH || waves ? a.g.K : a.g.len(sp);
  auto issue = [&](int k, int slot, bool first) {  // 送出目前這一波第 k 步的搬移（超過就是下一波）到第 slot 格
    int vv = v; if (k >= steps) k -= steps, vv++; if (vv >= nv) return; const uint32_t p = sm + slot * R::SLOT, m = full + slot * 8; size_t c; int G = g;
    if constexpr (BATCH) c = a.g.cell(g, k); else if (waves) { const int wv = a.w0 + vv; c = ((size_t)wv * a.g.gw * a.g.K + (size_t)k * a.g.wave_groups(wv) + blockIdx.x) * CELL; G = wv * a.g.gw + blockIdx.x; } else c = ((size_t)k * a.g.n * a.g.G + sp * a.g.G + g) * CELL;
    mb_expect(m, R::SLOT + (k ? 0 : 64) + (first && a.ags ? 64 * MT : 0)); if (W_EV) bulk(p, a.W + c, CELL, m, l2_first()); else bulk(p, a.W + c, CELL, m); bulk(p + CELL, a.A + ((size_t)mb * a.g.K + k0 + k) * R::XB, R::XB, m);
    if (!k) bulk(tail + 64 * MT + (vv & 1) * 64, a.wgs + G * SG * 2, 64, m); if (first && a.ags) bulk(tail, a.ags + mb * MT * 16, 64 * MT, m);
    if constexpr (BATCH) { if ((k + B_PD) % groups == mb && k + B_PD < steps) asm volatile("cp.async.bulk.prefetch.L2.global [%0], 9216;" : : "l"(a.W + a.g.cell(g, k + B_PD)) : "memory"); } else if (a.prog && blockIdx.x == 0) st_rlx(a.prog, a.v + c);
  };
  if constexpr (R::DED) {
    if (threadIdx.x < R::N) { mb_init(full + threadIdx.x * 8, 1); mb_init(empty + threadIdx.x * 8, SG); } __syncthreads();
    if (w == SG) {  // 專職搬運：只有一個執行緒，每一步的工作越少越好，所以位址用遞增的
      if (lane) return; const uint64_t pol = l2_first(); const bool lead = a.prog && blockIdx.x == 0; int slot = 0; uint32_t par = 0, p = sm; bool ring = false;
      for (; v < nv; v++) { const int wv = a.w0 + v; if (waves) g = wv * a.g.gw + blockIdx.x; const size_t c0 = waves ? ((size_t)wv * a.g.gw * a.g.K + blockIdx.x) * CELL : ((size_t)sp * a.g.G + g) * CELL, dW = (waves ? (size_t)a.g.wave_groups(wv) : (size_t)a.g.n * a.g.G) * CELL;
        const uint8_t *W = a.W + c0, *X = a.A + (size_t)k0 * R::XB; uint64_t at = a.v + c0; uint32_t extra = 64 + (!v && a.ags ? 64 * MT : 0);
        for (int k = steps; k > 0; k--) { const uint32_t m = full + slot * 8; if (ring) mb_wait(empty + slot * 8, par ^ 1);
          mb_expect(m, R::SLOT + extra); if (W_EV) bulk(p, W, CELL, m, pol); else bulk(p, W, CELL, m); bulk(p + CELL, X, R::XB, m);
          if (extra) { bulk(tail + 64 * MT + (v & 1) * 64, a.wgs + g * SG * 2, 64, m); if (extra > 64) bulk(tail, a.ags, 64 * MT, m); extra = 0; }
          if (lead) st_rlx(a.prog, at); at += dW; W += dW; X += R::XB; if (++slot == R::N) slot = 0, par ^= 1, ring = true, p = sm; else p += R::SLOT; } }
      return;
    }
  } else {  // 認領：每個 warp 先各送一格
    if (lane == 0 && w < R::N) { mb_init(full + w * 8, 1); *(volatile uint32_t*)&bar[R::N + w] = 0; issue(w, w, w == 0); } __syncthreads();
  }
  float Z[2 * MT]; UR for (int i = 0; i < 2 * MT; i++) Z[i] = 0.f; int t = 0, slot = 0; uint32_t par = 0;
  for (; v < nv; v++) { if (waves) g = (a.w0 + v) * a.g.gw + blockIdx.x;
    float c[MT][4][4]; UR for (int m = 0; m < MT; m++) UR for (int n = 0; n < 4; n++) UR for (int i = 0; i < 4; i++) c[m][n][i] = 0.f;
    mm_loop<MT, ND, BATCH>(steps, sm, full, empty, t, slot, par, w, lane, c, issue); TICK(1)
    const uint32_t ws = tail + 64 * MT + (v & 1) * 64 + w * 8; const float s0 = sm_ldf(ws), s1 = sm_ldf(ws + 4); float gs[2 * MT]; UR for (int i = 0; i < 2 * MT; i++) gs[i] = a.ags ? sm_ldf(tail + (i * 8 + (lane >> 2)) * 4) : a.agc;
    if (g * SG + w < a.g.strips) mm_out<MT, EPI>(a, g * SG + w, sp, mb, lane, c, gs, s0, s1, Z); }
  TICK(2)
  if constexpr (EPI == E_HEAD) if (a.h.z) {
    UR for (int i = 0; i < 2 * MT; i++) { float z = Z[i]; z += __shfl_xor_sync(0xffffffffu, z, 1); z += __shfl_xor_sync(0xffffffffu, z, 2); const int t = (i >> 1) * 16 + (i & 1) * 8 + (lane >> 2); if ((lane & 3) == 0 && t < a.T) atomicAdd(a.h.z + t, z); }
  }
}
template <int MT, int ND, int EPI> static void go(const MMArgs& a, cudaStream_t s) {
  if (a.T <= 16 * MT) k_mm<MT, ND, EPI, false><<<a.g.n > 1 ? (a.g.G - a.g0) * a.g.n : a.g.gw, Ring<MT, ND, false>::WARPS * 32, 0, s>>>(a, 0);
  else if constexpr (MT == 8) { const int g = (a.T + 16 * MT - 1) / (16 * MT); k_mm<MT, ND, EPI, true><<<(a.g.G - a.g0) * g, SG * 32, 0, s>>>(a, g); } else DIE("批次模式只支援每組 128 個 token");
  CK(cudaGetLastError());
}
