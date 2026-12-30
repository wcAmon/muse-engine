// 視覺編碼器 kernel
#include "vit.h"
#include "kutil.h"
#include <algorithm>
#define UR _Pragma("unroll")
#define VPA 6
#define VPL 1
__device__ __forceinline__ float qmax(float x) { x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1)); return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2)); }
__device__ __forceinline__ float qsum(float x) { x += __shfl_xor_sync(0xffffffffu, x, 1); return x + __shfl_xor_sync(0xffffffffu, x, 2); }

// ---- 權重重排 ----
__global__ void k_vpack8(const uint8_t* raw, const uint8_t* rs, const int* rowmap, int K, uint8_t* W, int strips) {
  const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; const int lane = id & 31, K1 = K >> 7, g = lane >> 2, tid = lane & 3; const size_t u = id >> 5; if (u >= (size_t)strips * K1) return;
  const int st = u / K1, k = u % K1; uint8_t* B = W + u * VBLK;
  for (int q = 0; q < 4; q++) for (int n = 0; n < 4; n++) { const uint8_t* R = raw + (size_t)rowmap[st * 32 + n * 8 + g] * K + k * 128 + q * 32;
    for (int p = 0; p < 2; p++) { const uint8_t *a = R + p * 16 + 2 * tid, *b = a + 8; *(uint32_t*)(B + q * 1024 + lane * 32 + n * 8 + p * 4) = a[0] | (a[1] << 8) | (b[0] << 16) | ((uint32_t)b[1] << 24); } }
  *(uint32_t*)(B + 4096 + lane * 4) = *(const uint32_t*)(rs + (size_t)rowmap[st * 32 + tid * 8 + g] * (K >> 5) + k * 4);
}
__global__ void k_vpack16(const uint16_t* raw, int cols, int K, int fold, uint16_t* W, int strips) {  // 每個執行緒一個 (strip, k16, tile, half)
  const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; const int lane = id & 31, K1 = K >> 4, g = lane >> 2, tid = lane & 3; const size_t u = id >> 5; if (u >= (size_t)strips * K1) return;
  const int st = u / K1, k = u % K1, half = cols >> fold; uint8_t* B = (uint8_t*)W + u * 1024;
  for (int n = 0; n < 4; n++) for (int p = 0; p < 2; p++) { const uint16_t* R = raw + (size_t)(st * 32 + n * 8 + g) * cols; float v[2];
    for (int e = 0; e < 2; e++) { const int c = k * 16 + p * 8 + 2 * tid + e; v[e] = c < half ? bf16_to_f32(R[c]) + (fold ? bf16_to_f32(R[c + half]) : 0.f) : 0.f; }
    *(uint32_t*)(B + lane * 32 + n * 8 + p * 4) = pack_f16x2(v[0], v[1]); }
}

// ---- 前處理 ----
__global__ void k_vpatchify(const uint8_t* img, int W, const int* pos, int N, uint8_t* A) {  // pos：row<<16 | col
  const int t = blockIdx.x; const int py = pos[t] >> 16, px = pos[t] & 0xffff;
  for (int k = threadIdx.x; k < VPK; k += blockDim.x) { float v = 0; if (k < VPX) { const int c = k / 196, r = k % 196; v = img[((size_t)(py * 14 + r / 14) * W + px * 14 + r % 14) * 3 + c] * (1.f / 127.5f) - 1.f; }
    *(uint16_t*)(A + a16_off(t, k, VPK)) = pack_f16x2(v, 0.f) & 0xffff; }
}
__global__ void k_vrope(const int* pos, int N, float2* cs) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= N * 48) return; const int t = id / 48, i = id % 48, p = (i < 24 ? pos[t] & 0xffff : pos[t] >> 16) + 1;
  float s, c; sincosf(p * (1.f / powf(10000.f, (i % 24) * 2 / 48.f)), &s, &c); cs[id] = make_float2(c, s);
}
__device__ __forceinline__ void vln(float (&x)[16], const float* w, const float* b, int d0, float eps, float* sh) {
  float s = 0; EACH s += x[i]; const float m = cta_reduce<3>(s, sh, false) / VD; EACH x[i] -= m;
  const float n = rsqrtf(cta_reduce<3>(sq(x), sh, false) / VD + eps); EACH x[i] = x[i] * n * w[d0 + i] + b[d0 + i];
}
__global__ void k_vpre(const uint16_t* o, const uint16_t* tab, const int4* idx, const float4* wt, const float* w, const float* b, uint16_t* x) {
  SH; const int t = blockIdx.x, d0 = threadIdx.x * 16; float v[16], p[16]; ld16f(v, o + (size_t)t * VD + d0); const int4 I = idx[t]; const float4 C = wt[t];
  ld16bf(p, tab + (size_t)I.x * VD + d0); EACH v[i] += p[i] * C.x; ld16bf(p, tab + (size_t)I.y * VD + d0); EACH v[i] += p[i] * C.y;
  ld16bf(p, tab + (size_t)I.z * VD + d0); EACH v[i] += p[i] * C.z; ld16bf(p, tab + (size_t)I.w * VD + d0); EACH v[i] += p[i] * C.w;
  vln(v, w, b, d0, 1e-5f, sh); EACH v[i] *= VXS; st16f(x + (size_t)t * VD + d0, v);
}
// ---- 殘差相加 + LayerNorm，輸出三種格式之一。x、o 都已縮小 VXS 倍 ----
struct VNorm { const uint16_t* o; uint16_t* x; const float *w, *b; uint8_t* A; float* ags; const int* dst; int N; };
template <int OUT> __global__ void k_vnorm(VNorm a) {
  SH; const int d0 = threadIdx.x * 16;
  if constexpr (OUT == 0) {  // 一個 CTA 處理 token {g, g+8, g+16, g+24}，寫出時湊成 8 bytes 以上
    const int t0 = (blockIdx.x >> 3) * 32 + (blockIdx.x & 7), q = (d0 >> 5) & 3, p = (d0 >> 4) & 1, g = blockIdx.x & 7; uint32_t u[4][4], sc = 0;
    UR for (int k = 0; k < 4; k++) { const int t = t0 + k * 8; float x[16]; if (t >= a.N) { UR for (int l = 0; l < 4; l++) u[l][k] = 0; continue; } uint16_t* X = a.x + (size_t)t * VD + d0; ld16f(x, X); if (a.o) { float y[16]; ld16f(y, a.o + (size_t)t * VD + d0); EACH x[i] += y[i]; st16f(X, x); }
      vln(x, a.w, a.b, d0, 1e-5f * VXS * VXS, sh); float mx = amax(x); mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1)); const int E = mx_exp(mx); const float f = pow2i(-E); sc |= (uint32_t)(E + 127) << (8 * k);
      UR for (int l = 0; l < 4; l++) u[l][k] = f32x2_to_e4m3x2(x[2 * l] * f, x[2 * l + 1] * f) | (f32x2_to_e4m3x2(x[8 + 2 * l] * f, x[9 + 2 * l] * f) << 16); }
    uint8_t* B = a.A + a8_blk(t0, d0, VD); UR for (int l = 0; l < 4; l++) UR for (int m1 = 0; m1 < 2; m1++) *(uint2*)(B + q * 1024 + (4 * g + l) * 32 + m1 * 16 + p * 8) = make_uint2(u[l][2 * m1], u[l][2 * m1 + 1]);
    if (!p) *(uint32_t*)(B + 4096 + g * 16 + q * 4) = sc; return;
  }
  const int t = blockIdx.x; float x[16]; uint16_t* X = a.x + (size_t)t * VD + d0; ld16f(x, X); if (a.o) { float y[16]; ld16f(y, a.o + (size_t)t * VD + d0); EACH x[i] += y[i]; st16f(X, x); }
  vln(x, a.w, a.b, d0, 1e-5f * VXS * VXS, sh);
  if constexpr (OUT == 1) { const float mx = fmaxf(cta_reduce<3>(amax(x), sh, true), 1e-12f); put_a4<2>(a.A, t, d0, x, 2688.f / mx, VMB, VD); if (threadIdx.x == 0) a.ags[t] = mx / 2688.f; }
  else { const int m = a.dst[t] >> 2, j = a.dst[t] & 3; EACH *(uint16_t*)(a.A + a16_off(m, (d0 + i) * 4 + j, VA1)) = pack_f16x2(x[i], 0.f) & 0xffff; }
}

// ---- FP8 矩陣乘法：每個 warp 32 列權重 x 128 個 token ----
struct VMM { const uint8_t* W; const float* bias; int strips, K1; const uint8_t* A; int T; uint16_t* out; int ldo; VQkv q; };
template <int QKV> __global__ __maxnreg__(232) void k_vmm8(VMM a, int groups) {
  const int lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3, st = (blockIdx.x / groups) * 8 + (threadIdx.x >> 5), mb = blockIdx.x % groups; if (st >= a.strips) return;
  float c[8][4][4]; UR for (int m = 0; m < 8; m++) UR for (int n = 0; n < 4; n++) UR for (int i = 0; i < 4; i++) c[m][n][i] = 0.f;
  // 軟體管線：下一筆 activation 與下一片權重在目前的 mma 執行時就先載入。實測 prefetch.L1 反而讓整體慢 25%，所以不用
  const uint8_t *W = a.W + (size_t)st * a.K1 * VBLK + lane * 32, *X = a.A + (size_t)mb * a.K1 * 4 * VBLK + lane * 32; constexpr int XB = 4 * VBLK; uint32_t w[2][8], x[2][8], ws[2], xs[2][4];
  auto lx = [&](uint32_t (&r)[8], int i) { ld256<0, 0>(r, X + (i >> 4) * XB + (i & 3) * VBLK + ((i >> 2) & 3) * 1024); }; auto lw = [&](uint32_t (&r)[8], int q) { ld256<0, 0>(r, W + (q >> 2) * VBLK + (q & 3) * 1024); };
  auto ls = [&](int b, const uint8_t* pw, const uint8_t* px) { ws[b] = *(const uint32_t*)(pw + 4096 - lane * 28); UR for (int j = 0; j < 4; j++) xs[b][j] = get_a8_scale(px + j * VBLK + 4096 - lane * 32, lane); };
  ls(0, W, X); lw(w[0], 0); lx(x[0], 0);
  for (int k = 0; k < a.K1; k++) { const bool more = k + 1 < a.K1;
#define VM(Q, H, N) mma_mxfp8<Q, H, Q, N>(c[2 * j + H][N], x[I & 1][4 * H], x[I & 1][4 * H + 1], x[I & 1][4 * H + 2], x[I & 1][4 * H + 3], w[Q & 1][2 * N], w[Q & 1][2 * N + 1], xs[0][j], ws[0]);
#define VK(Q) { if (Q < 3 || more) lw(w[(Q + 1) & 1], Q + 1); if (Q == 1 && more) ls(1, W + VBLK, X + XB); \
    UR for (int j = 0; j < 4; j++) { const int I = Q * 4 + j; if (I < 15 || more) lx(x[(I + 1) & 1], I + 1); VM(Q, 0, 0) VM(Q, 0, 1) VM(Q, 0, 2) VM(Q, 0, 3) VM(Q, 1, 0) VM(Q, 1, 1) VM(Q, 1, 2) VM(Q, 1, 3) } }
    VK(0) VK(1) VK(2) VK(3) ws[0] = ws[1]; UR for (int j = 0; j < 4; j++) xs[0][j] = xs[1][j]; W += VBLK; X += XB;
  }
  const float* bs = a.bias + st * 32 + 2 * tid;
  if constexpr (!QKV) UR for (int m = 0; m < 8; m++) UR for (int hh = 0; hh < 2; hh++) { const int t = (mb * 8 + m) * 16 + hh * 8 + g; if (t < a.T) UR for (int n = 0; n < 4; n++) *(uint32_t*)(a.out + (size_t)t * a.ldo + st * 32 + n * 8 + 2 * tid) = pack_f16x2((c[m][n][2 * hh] + bs[n * 8]) * VXS, (c[m][n][2 * hh + 1] + bs[n * 8 + 1]) * VXS); }
  else {  // strip = [Q|K|V][head][s]。Q、K 的 32 列為第 s*16.. 維與 +48 的搭檔，旋轉在 lane 內完成
    const int sec = st / 48, h = st % 48 / 3, s = st % 3; uint8_t* H = (uint8_t*)a.q.base + ((size_t)(sec * VH + h) * a.q.Np * VHD * 2) + s * 1024;
    UR for (int m = 0; m < 8; m++) { const int t16 = a.q.t0 + (mb * 8 + m) * 16; if (t16 >= a.q.Np) continue; uint32_t u[2][4];
      UR for (int hh = 0; hh < 2; hh++) { const int t = t16 + hh * 8 + g; const bool pad = t >= a.q.N; float v[4][2]; UR for (int n = 0; n < 4; n++) UR for (int e = 0; e < 2; e++) v[n][e] = pad ? 0.f : c[m][n][2 * hh + e] + bs[n * 8 + e];
        if (sec < 2 && !pad) UR for (int p = 0; p < 2; p++) { const float4 r = *(const float4*)(a.q.rope + (size_t)t * 48 + s * 16 + p * 8 + 2 * tid); const float x0 = v[p][0], x1 = v[p][1], y0 = v[p + 2][0], y1 = v[p + 2][1]; v[p][0] = x0 * r.x - y0 * r.y; v[p][1] = x1 * r.z - y1 * r.w; v[p + 2][0] = y0 * r.x + x0 * r.y; v[p + 2][1] = y1 * r.z + x1 * r.w; }
        UR for (int n = 0; n < 4; n++) u[hh][n] = pack_f16x2(v[n][0], v[n][1]); }
      uint32_t r[8];
      if (sec < 2) UR for (int hh = 0; hh < 2; hh++) UR for (int n = 0; n < 4; n++) r[hh * 4 + n] = u[hh][n];
      else UR for (int n = 0; n < 4; n++) UR for (int hh = 0; hh < 2; hh++) {  // 8x8 轉置：本 lane 要第 g 維、第 2*tid 與 2*tid+1 個 token
        const uint32_t x = __shfl_sync(0xffffffffu, u[hh][n], 4 * (2 * tid) + (g >> 1)), y = __shfl_sync(0xffffffffu, u[hh][n], 4 * (2 * tid + 1) + (g >> 1)); r[n * 2 + hh] = (g & 1) ? (x >> 16) | (y & 0xffff0000u) : (x & 0xffffu) | (y << 16); }
      st256(H + (size_t)(t16 >> 4) * VQB + lane * 32, r); }
  }
}
// ---- 注意力：每個 warp 32 個 query x 1 個 head；同一個 CTA 的 8 個 warp 共用 K、V ----
__global__ __maxnreg__(232) void k_vattn(VAttn a) {
  const int h = blockIdx.x / a.ni, lane = threadIdx.x & 31, tid = lane & 3; const int4 I = a.items[blockIdx.x % a.ni]; const int q32 = I.x + (threadIdx.x >> 5); if ((threadIdx.x >> 5) >= I.y) return;
  const size_t sec = (size_t)VH * a.Np * VHD * 2; const uint8_t *QB = (const uint8_t*)a.qkv + (size_t)h * a.Np * VHD * 2, *KB = QB + sec, *VB = KB + sec;
  uint32_t qa[2][6][4];
  UR for (int j = 0; j < 2; j++) { uint32_t r[3][8]; UR for (int i = 0; i < 3; i++) ld256<0, 0>(r[i], QB + (size_t)(q32 * 2 + j) * VQB + i * 1024 + lane * 32);
    UR for (int s = 0; s < 6; s++) UR for (int n = 0; n < 2; n++) UR for (int p = 0; p < 2; p++) { qa[j][s][n + 2 * p] = r[s >> 1][n * 4 + (s & 1) * 2 + p]; } }
  float O[2][12][4], S[2][2], M[2][2]; UR for (int j = 0; j < 2; j++) { UR for (int r = 0; r < 2; r++) { S[j][r] = 0; M[j][r] = -1e30f; } UR for (int d = 0; d < 12; d++) UR for (int i = 0; i < 4; i++) O[j][d][i] = 0; }
  // K、V 各整批載入。VPL：下一塊的 K 在本塊 V 階段前先載入暫存器；VPA：更後面的塊由 8 個 warp 合力抓進 L1
  const float sc = 1.4426950408889634f / 9.797958971132712f; const int pi = threadIdx.x; auto pf = [&](int b) { if (VPA && b < I.w && pi < 48) prefetch_l1((pi < 24 ? KB : VB) + (size_t)b * VQB + (pi % 24) * 128); }; UR for (int i = 0; i < VPA; i++) pf(I.z + i);
  uint32_t k[3][8], v[3][8]; auto lk = [&](int b) { UR for (int i = 0; i < 3; i++) ld256<0, 0>(k[i], KB + (size_t)b * VQB + i * 1024 + lane * 32); }; if (VPL) lk(I.z);
  for (int b = I.z; b < I.w; b++) {
    pf(b + VPA); if (!VPL) lk(b); const bool part = b * 16 + 16 > a.N; float e[2][2][4]; UR for (int i = 0; i < 3; i++) ld256<0, 0>(v[i], VB + (size_t)b * VQB + i * 1024 + lane * 32);
    UR for (int j = 0; j < 2; j++) UR for (int n = 0; n < 2; n++) { float c[4] = {0, 0, 0, 0}; UR for (int s = 0; s < 6; s++) mma_f16(c, qa[j][s][0], qa[j][s][1], qa[j][s][2], qa[j][s][3], k[s >> 1][n * 4 + (s & 1) * 2], k[s >> 1][n * 4 + (s & 1) * 2 + 1]); UR for (int i = 0; i < 4; i++) e[j][n][i] = c[i] * sc; }
    if (VPL && b + 1 < I.w) lk(b + 1);
    if (part) UR for (int n = 0; n < 2; n++) UR for (int i = 0; i < 2; i++) if (b * 16 + n * 8 + 2 * tid + i >= a.N) UR for (int j = 0; j < 2; j++) e[j][n][i] = e[j][n][i + 2] = -INFINITY;
    UR for (int j = 0; j < 2; j++) { uint32_t p[4];
      UR for (int r = 0; r < 2; r++) { const float mx = qmax(fmaxf(fmaxf(e[j][0][2 * r], e[j][0][2 * r + 1]), fmaxf(e[j][1][2 * r], e[j][1][2 * r + 1])));
        if (mx > M[j][r]) { const float f = exp2f(M[j][r] - mx); M[j][r] = mx; S[j][r] *= f; UR for (int d = 0; d < 12; d++) { O[j][d][2 * r] *= f; O[j][d][2 * r + 1] *= f; } }
        UR for (int n = 0; n < 2; n++) { const uint32_t u = pack_f16x2(exp2f(e[j][n][2 * r] - M[j][r]), exp2f(e[j][n][2 * r + 1] - M[j][r])); S[j][r] += f16lo(u) + f16hi(u); p[r + 2 * n] = u; } }
      UR for (int d = 0; d < 12; d++) mma_f16(O[j][d], p[0], p[1], p[2], p[3], v[d >> 2][(d & 3) * 2], v[d >> 2][(d & 3) * 2 + 1]); }
  }
  float inv[4]; UR for (int k = 0; k < 4; k++) inv[k] = 1.f / qsum(S[k >> 1][k & 1]);
  UR for (int s = 0; s < 3; s++) { float v[4][4][2]; UR for (int k = 0; k < 4; k++) UR for (int n = 0; n < 4; n++) UR for (int e = 0; e < 2; e++) v[k][n][e] = O[k >> 1][s * 4 + n][2 * (k & 1) + e] * inv[k]; put_a8(a.A, q32 * 32, h * 3 + s, VD, v, lane); }
}
// ---- f16 矩陣乘法（patch embedding、adapter）----
struct VM16 { const uint8_t* W; int strips, K1; const uint8_t* A; int T; void* out; int ldo; float scale; };
template <int GELU> __global__ __maxnreg__(232) void k_vmm16(VM16 a, int groups) {
  const int lane = threadIdx.x & 31, g = lane >> 2, tid = lane & 3, st = (blockIdx.x / groups) * 8 + (threadIdx.x >> 5), mb = blockIdx.x % groups; if (st >= a.strips) return;
  float c[8][4][4]; UR for (int m = 0; m < 8; m++) UR for (int n = 0; n < 4; n++) UR for (int i = 0; i < 4; i++) c[m][n][i] = 0.f;
  const uint8_t *W = a.W + (size_t)st * a.K1 * 1024, *X = a.A + (size_t)mb * a.K1 * 4096;
  auto pf = [&](int k) { if (k >= a.K1) return; if (threadIdx.x < 32) prefetch_l1(X + (size_t)k * 4096 + lane * 128); if (lane < 8) prefetch_l1(W + (size_t)k * 1024 + lane * 128); }; pf(0); pf(1); pf(2); pf(3);
  for (int k = 0; k < a.K1; k++) { pf(k + 4); uint32_t w[8]; ld256<0, 0>(w, W + (size_t)k * 1024 + lane * 32);
    UR for (int j = 0; j < 4; j++) { uint32_t x[8]; ld256<0, 0>(x, X + (size_t)k * 4096 + j * 1024 + lane * 32); UR for (int H = 0; H < 2; H++) UR for (int n = 0; n < 4; n++) mma_f16(c[2 * j + H][n], x[4 * H], x[4 * H + 1], x[4 * H + 2], x[4 * H + 3], w[2 * n], w[2 * n + 1]); } }
  UR for (int m = 0; m < 8; m++) UR for (int hh = 0; hh < 2; hh++) { const int t = (mb * 8 + m) * 16 + hh * 8 + g; if (t >= a.T) continue;
    UR for (int n = 0; n < 4; n++) { float x0 = c[m][n][2 * hh], x1 = c[m][n][2 * hh + 1];
      if constexpr (GELU) *(uint32_t*)((uint8_t*)a.out + a16_off(t, st * 32 + n * 8 + 2 * tid, a.ldo)) = pack_f16x2(vgelu(x0), vgelu(x1));
      else *(uint32_t*)((uint16_t*)a.out + (size_t)t * a.ldo + st * 32 + n * 8 + 2 * tid) = pack_f16x2(x0 * a.scale, x1 * a.scale); } }
}
__global__ void k_vrms(const uint16_t* x, uint16_t* out) {  // 輸入已縮小 VXS 倍
  SH; const size_t o = (size_t)blockIdx.x * DM + threadIdx.x * 16; float v[16]; ld16f(v, x + o); const float n = rsqrtf(cta_reduce<13>(sq(v), sh, false) / DM + 1e-5f * VXS * VXS); EACH v[i] *= n; st16f(out + o, v);
}

#define DONE CK(cudaGetLastError())
static int blk(size_t th, int per) { return (int)((th + per - 1) / per); }
void op_vpack8(const uint8_t* raw, const uint8_t* rs, const int* rowmap, int K, uint8_t* W, int strips, cudaStream_t s) { k_vpack8<<<blk((size_t)strips * (K >> 7) * 32, 256), 256, 0, s>>>(raw, rs, rowmap, K, W, strips); DONE; }
void op_vpack16(const uint16_t* raw, int rows, int cols, int K, int fold, uint16_t* W, cudaStream_t s) { k_vpack16<<<blk((size_t)(rows / 32) * (K >> 4) * 32, 256), 256, 0, s>>>(raw, cols, K, fold, W, rows / 32); DONE; }
void op_vpatchify(const uint8_t* img, int W, const int* pos, int N, uint8_t* A, cudaStream_t s) { k_vpatchify<<<N, 128, 0, s>>>(img, W, pos, N, A); DONE; }
void op_vrope(const int* pos, int N, float2* cs, cudaStream_t s) { k_vrope<<<blk((size_t)N * 48, 256), 256, 0, s>>>(pos, N, cs); DONE; }
void op_vpre(const uint16_t* o, const uint16_t* tab, const int4* idx, const float4* wt, const float* w, const float* b, uint16_t* x, int N, cudaStream_t s) { k_vpre<<<N, 96, 12, s>>>(o, tab, idx, wt, w, b, x); DONE; }
void op_vnorm8(const uint16_t* o, uint16_t* x, const float* w, const float* b, uint8_t* A, int N, cudaStream_t s) { k_vnorm<0><<<(N >> 5) * 8 + std::min(8, N & 31), 96, 12, s>>>(VNorm{o, x, w, b, A, nullptr, nullptr, N}); DONE; }
void op_vnorm4(const uint16_t* o, uint16_t* x, const float* w, const float* b, uint8_t* A, float* ags, int N, cudaStream_t s) { k_vnorm<1><<<N, 96, 12, s>>>(VNorm{o, x, w, b, A, ags, nullptr, N}); DONE; }
void op_vnorm16(const uint16_t* o, uint16_t* x, const float* w, const float* b, const int* dst, uint8_t* A, int N, cudaStream_t s) { k_vnorm<2><<<N, 96, 12, s>>>(VNorm{o, x, w, b, A, nullptr, dst, N}); DONE; }
void op_vmm8(const uint8_t* W, const float* bias, int strips, int K, const uint8_t* A, int T, uint16_t* out, int ldo, const VQkv* q, cudaStream_t s) {
  const int g = (T + VMB - 1) / VMB, n = (strips + 7) / 8 * g; const VMM a{W, bias, strips, K >> 7, A, T, out, ldo, q ? *q : VQkv{}}; if (q) k_vmm8<1><<<n, 256, 0, s>>>(a, g); else k_vmm8<0><<<n, 256, 0, s>>>(a, g); DONE;
}
void op_vattn(const VAttn& a, cudaStream_t s) { k_vattn<<<VH * a.ni, 256, 0, s>>>(a); DONE; }
void op_vmm16(const uint16_t* W, int strips, int K, const uint8_t* A, int T, void* out, int ldo, float scale, bool gelu, cudaStream_t s) {
  const int g = (T + VMB - 1) / VMB, n = (strips + 7) / 8 * g; const VM16 a{(const uint8_t*)W, strips, K >> 4, A, T, out, ldo, scale}; if (gelu) k_vmm16<1><<<n, 256, 0, s>>>(a, g); else k_vmm16<0><<<n, 256, 0, s>>>(a, g); DONE;
}
void op_vrms(const uint16_t* x, uint16_t* out, int T, cudaStream_t s) { k_vrms<<<T, 416, 52, s>>>(x, out); DONE; }
