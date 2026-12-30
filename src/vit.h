// 視覺編碼器的常數、記憶體排列與 kernel 介面
// 矩陣乘法：注意力與 fc2 為 MXFP8（權重、activation 都是 E4M3，每 32 個元素一個 2 的次方 scale，與 checkpoint 格式相同）；
// fc1 為 NVFP4 權重 x 2 digit FP4 activation；patch embedding 與 adapter 為 f16。
#pragma once
#include "ops.h"
#include "mma.h"

constexpr int VD = 1536, VH = 16, VHD = 96, VLAY = 50, VFF = 8960, VPX = 588, VPK = 592, VA1 = 6144, VA2 = 4096;
constexpr int VMB = 128;               // 每組 token 數：一個 CTA 處理 256 列權重 x 128 個 token
constexpr int VBLK = 4224;             // FP8 區塊：32 個向量 x 128 維（4 片 k32 各 1024B）+ 128B scale
constexpr float VXS = 1.f / 16;        // 殘差流最後幾層會到約 20 萬，超出 f16；一律縮小 16 倍存放
constexpr bool v_full(int l) { return (l & 3) == 3 || l == VLAY - 1; }  // 整張圖的注意力；其餘限 32x32 patch 視窗內

// FP8 activation：[token 組][k128][m32]
__host__ __device__ inline size_t a8_blk(int t, int k, int K) { return (((size_t)(t / VMB) * (K >> 7) + (k >> 7)) * (VMB >> 5) + ((t % VMB) >> 5)) * VBLK; }
__host__ __device__ inline size_t a8_bytes(int T, int K) { return (size_t)((T + VMB - 1) / VMB) * (K >> 7) * (VMB >> 5) * VBLK; }
// f16 activation：[token 組][k16][m32][1024B]
__host__ __device__ inline size_t a16_off(int t, int k, int K) {
  return (((size_t)(t / VMB) * (K >> 4) + (k >> 4)) * (VMB >> 5) + ((t % VMB) >> 5)) * 1024 + (4 * (t & 7) + ((k & 7) >> 1)) * 32 + ((t >> 4) & 1) * 16 + (((t >> 3) & 1) + 2 * ((k >> 3) & 1)) * 4 + (k & 1) * 2;
}
__host__ __device__ inline size_t a16_bytes(int T, int K) { return (size_t)((T + VMB - 1) / VMB) * (K >> 4) * (VMB >> 5) * 1024; }
// Q、K、V：[head][每 16 個 token 一塊 3072B][32 維一片 1024B][lane 32B]。Q、K：[8 個 token 為一組][16 維內的前後半]；V 為轉置：[8 維一組][前後 8 個 token]
constexpr int VQB = 3072;

#ifdef __CUDACC__
__device__ __forceinline__ float vgelu(float x) { return 0.5f * x * (1.f + erff(x * 0.7071067811865476f)); }
// 32 個元素的區塊：最大絕對值 -> 指數，使最大值落在 (224, 448]
__device__ __forceinline__ int mx_exp(float mx) { const uint32_t b = __float_as_uint(fmaxf(mx, 1e-30f) * (1.f / 448.f)); return (int)(b >> 23) - 127 + ((b & 0x7fffffu) ? 1 : 0); }
__device__ __forceinline__ float pow2i(int e) { return __uint_as_float((uint32_t)(e + 127) << 23); }
// 矩陣乘法或注意力輸出的一個 32 維片段（4 個 token {g, g+8, g+16, g+24}；v[tk][n][e] 為第 n*8+2*tid+e 維）寫成下一個 FP8 矩陣乘法的輸入。
// 32 維內的順序重新排列，使寫入與讀取落在同一個 lane，不需要交換；FP8 權重重排時套用相同順序。
// 每個 lane 湊滿 32 bytes 才寫：零碎的小寫入會讓收尾比整個矩陣乘法還慢。
__device__ __forceinline__ void put_a8(uint8_t* A, int t32, int kb, int K, const float (&v)[4][4][2], int lane) {  // t32：這 32 個 token 的起點
  uint32_t r[8], sc = 0; const int q = kb & 3; uint8_t* B = A + a8_blk(t32, kb * 32, K);
#pragma unroll
  for (int k = 0; k < 4; k++) { float mx = 0;
#pragma unroll
    for (int n = 0; n < 4; n++) mx = fmaxf(mx, fmaxf(fabsf(v[k][n][0]), fabsf(v[k][n][1])));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2)); const int E = mx_exp(mx); const float f = pow2i(-E); sc |= (uint32_t)(E + 127) << (8 * k);
#pragma unroll
    for (int p = 0; p < 2; p++) r[(k >> 1) * 4 + (k & 1) + 2 * p] = f32x2_to_e4m3x2(v[k][2 * p][0] * f, v[k][2 * p][1] * f) | (f32x2_to_e4m3x2(v[k][2 * p + 1][0] * f, v[k][2 * p + 1][1] * f) << 16); }
  st256(B + q * 1024 + lane * 32, r); if ((lane & 3) == 0) *(uint32_t*)(B + 4096 + lane * 4 + q * 4) = sc;
}
// scale 區：[g][k32][token g, g+8, g+16, g+24]。讀出後轉成每個 lane 一個 token、4 個 k32
__device__ __forceinline__ uint32_t get_a8_scale(const uint8_t* S, int lane) {
  const uint4 w = *(const uint4*)(S + (lane >> 2) * 16); const uint32_t t = lane & 3, sel = t | ((4 + t) << 4); return __byte_perm(__byte_perm(w.x, w.y, sel), __byte_perm(w.z, w.w, sel), 0x5410);
}
#endif

struct VQkv { uint16_t* base; const float2* rope; int N, Np, t0; };  // Np：N 補齊到 32 的倍數；base 依序為 Q、K、V，各 VH*Np*VHD 個 f16；t0：這一塊的第一個 token
struct VAttn { const uint16_t* qkv; const int4* items; int ni, N, Np; uint8_t* A; };  // items：{起始 query 組(32 個), 組數, 起始 key 塊(16 個), 結束 key 塊}

void op_vpack8(const uint8_t* raw, const uint8_t* rs, const int* rowmap, int K, uint8_t* W, int strips, cudaStream_t s);
void op_vpack16(const uint16_t* raw, int rows, int cols, int K, int fold, uint16_t* W, cudaStream_t s);  // bf16 -> f16；fold=1：前後兩半相加（同一張圖的兩個時間格相同）
void op_vpatchify(const uint8_t* img, int W, const int* pos, int N, uint8_t* A, cudaStream_t s);
void op_vrope(const int* pos, int N, float2* cs, cudaStream_t s);
void op_vpre(const uint16_t* o, const uint16_t* tab, const int4* idx, const float4* wt, const float* w, const float* b, uint16_t* x, int N, cudaStream_t s);
void op_vnorm8(const uint16_t* o, uint16_t* x, const float* w, const float* b, uint8_t* A, int N, cudaStream_t s);              // x += o；LayerNorm -> FP8
void op_vnorm4(const uint16_t* o, uint16_t* x, const float* w, const float* b, uint8_t* A, float* ags, int N, cudaStream_t s);  // x += o；LayerNorm -> 2 digit FP4
void op_vnorm16(const uint16_t* o, uint16_t* x, const float* w, const float* b, const int* dst, uint8_t* A, int N, cudaStream_t s);  // x += o；ln_post -> 2x2 合併後的 f16
void op_vmm8(const uint8_t* W, const float* bias, int strips, int K, const uint8_t* A, int T, uint16_t* out, int ldo, const VQkv* q, cudaStream_t s);
void op_vfc1(const Mat& m, const float* bias, const uint8_t* A, const float* ags, int T, uint8_t* out, cudaStream_t s);
void op_vattn(const VAttn& a, cudaStream_t s);
void op_vmm16(const uint16_t* W, int strips, int K, const uint8_t* A, int T, void* out, int ldo, float scale, bool gelu, cudaStream_t s);
void op_vrms(const uint16_t* x, uint16_t* out, int T, cudaStream_t s);
