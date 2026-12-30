// 權重、activation、KV 的 GPU 記憶體排列。
// 原則：每個 lane 一次 256-bit 載入就拿到 tensor core 要的 fragment，不必在 GPU 上重排。矩陣乘法先用 cp.async.bulk 把整塊搬進 shared memory，注意力直接從 L1 讀 KV。
#pragma once
#include "common.h"

constexpr int NSM = 188;                // RTX PRO 6000 Blackwell
// ---- 權重 ----
// 一個 unit = 32 列(輸出) x 64 行(輸入)：1024B FP4（每 lane 32B：4 個 8 列 tile 各 b0,b1）+ 128B scale（每 lane 4B）。
// 32 列稱為一條 strip，8 條 strip 稱為一組。一個 CTA 的 8 個 warp 各拿一條，activation 透過 L1 共用。
constexpr int BLK = 1152, SG = 8, CELL = SG * BLK;
// 一次前向的時間取決於 DRAM 多快送完權重，所以每個矩陣都要讓（幾乎）所有 SM 同時在讀：
//   組數少的矩陣沿 K 切成 n 段，每段一個 CTA，輸出部分和，由下一個 kernel 依固定順序相加；
//   組數多的（lm_head）分成幾波，每波不超過 188 組。
// DRAM 上的順序就是消耗的順序：第 j 步所有 CTA 要的 cell（一組 x 64 行）連在一起。預抓器照位址往前走，就永遠領先每一個 SM 同樣的距離。
struct Geo {
  int strips = 0, K = 0, n = 1;         // 輸出 strip 數、64 行的步數、K 切幾段
  int G = 0, gw = 0, q = 0, r = 0;      // 組數；每波幾組；每段 q 步，前 r 段多一步
  __host__ __device__ int len(int sp) const { return q + (sp < r); }
  __host__ __device__ int k0(int sp) const { return sp * q + (sp < r ? sp : r); }
  __host__ __device__ int waves() const { return (G + gw - 1) / gw; }
  __host__ __device__ int wave_groups(int wv) const { const int left = G - wv * gw; return left < gw ? left : gw; }
  // 同一段（或同一波）裡，k 加一時位址前進多少
  __host__ __device__ size_t stride(int g) const { return (size_t)(n > 1 ? n * G : wave_groups(g / gw)) * CELL; }
  __host__ __device__ size_t cell(int g, int k) const {   // 第 g 組第 k 步的 cell 在哪裡（bytes）
    if (n == 1) { const int wv = g / gw; return ((size_t)wv * gw * K + (size_t)k * wave_groups(wv) + (g - wv * gw)) * CELL; }
    const int b = r * (q + 1), sp = k < b ? k / (q + 1) : r + (k - b) / q; return ((size_t)(k - k0(sp)) * n * G + sp * G + g) * CELL;
  }
  __host__ __device__ size_t bytes() const { return (size_t)G * K * CELL; }
};
constexpr int k_splits(int strips, int K) {               // K 要切幾段：CTA 數盡量接近 188，但每段至少 8 步
  const int G = (strips + SG - 1) / SG; int n = NSM / G; if (n > K / 8) n = K / 8; return n < 1 ? 1 : n;
}
__host__ inline Geo make_geo(int strips, int K, int n) {
  Geo g; g.strips = strips; g.K = K; g.n = n; g.G = (strips + SG - 1) / SG; const int w = (g.G + NSM - 1) / NSM; g.gw = (g.G + w - 1) / w; g.q = K / n; g.r = K % n; return g;
}
struct Mat { uint8_t* w = nullptr; float* wgs = nullptr; Geo g; uint64_t v = 0; };  // wgs[strip*2 + (列>=16)]；v：在權重串流中的位置
// 各矩陣的段數（也是下一個 kernel 要相加的部分和份數）
constexpr int NP_QKVG = k_splits(QKVG / 32, DM / 64), NP_O = k_splits(DM / 32, QD / 64), NP_DN = k_splits(DM / 32, FF / 64);
constexpr int PTS = 128;                // 部分和的排列：[段][PTS 個 token][輸出]，f16

// ---- activation：FP4，每 MB=16*MT 個 token 一組：[組][k64][digit][m32]{1024B + 128B scale} ----
// 16-bit activation 拆成 3 個 FP4 digit（逐次量化殘差，最大誤差約為區塊最大值的 1/216，與 bf16 相當），
// 因此所有矩陣乘法都走 FP4 tensor core（吞吐是 f16 的 4 倍）。
constexpr int ND16 = 3;
__host__ __device__ inline size_t a4_blk(int t, int d, int MB, int K, int ND, int dig) {
  return ((((size_t)(t / MB) * (K >> 6) + (d >> 6)) * ND + dig) * (MB >> 5) + ((t % MB) >> 5)) * BLK;
}
__host__ __device__ inline size_t a4_bytes(int T, int MB, int K, int ND) { return (size_t)((T + MB - 1) / MB) * (MB / 32) * (K / 64) * ND * BLK; }

// ---- query：[token][KV head]{4096B}，已正規化並旋轉，直接就是 tensor core 的 A 運算元 ----
// 滑動視窗層 f16：[8 片 k16，兩片一組][lane 32B]；全域層 E4M3：[4 片 k32，兩片一組][lane 32B]
constexpr int QPB = 4096;
constexpr int HEAD_GW = 158;            // lm_head：790 組分 5 波，每波 158 組（make_geo 的結果，載入時會檢查）

// ---- KV：每個 KV head 每 64 個 token 一塊 ----
// 目標模型的全域層：K（已正規化）、V 都是 E4M3，一塊 16KB；K 乘 32 後量化（正規化後最大 11.3），V 乘 8（實測最大約 40）。
// 目標模型的滑動視窗層與 drafter：K 為 f16（滑動視窗層另加旋轉）、V 為 bf16，一塊 32KB。
constexpr int KVTOK = 64, KVB16 = 32768, KVB8 = 16384;
constexpr float K8_GAIN = 32.f, V8_GAIN = 8.f;
__host__ __device__ inline int k16_off(int i, int d) {
  const int s = d >> 4, c = d & 15; return (i >> 3) * 2048 + (s >> 2) * 1024 + (4 * (i & 7) + ((c & 7) >> 1)) * 32 + (s & 3) * 8 + ((c & 1) + 2 * (c >> 3)) * 2;
}
__host__ __device__ inline int v16_off(int i, int d) {
  const int c = i & 15; return 16384 + (d >> 3) * 1024 + (4 * (d & 7) + ((c & 7) >> 1)) * 32 + (i >> 4) * 8 + ((c & 1) + 2 * (c >> 3)) * 2;
}
__host__ __device__ inline int k8_off(int i, int d) {
  const int c = d & 31; return (i >> 3) * 1024 + (4 * (i & 7) + ((c & 15) >> 2)) * 32 + (d >> 5) * 8 + (c & 3) + 4 * (c >> 4);
}
// V 以 32 個 token 為一個半塊（與 K 相同），一次載入就是 32 維；token 順序配合 QK^T 輸出 fragment 的 lane 分布，省掉 shuffle
__host__ __device__ inline int v8_off(int i, int d) {
  return 8192 + (i >> 5) * 4096 + (d >> 5) * 1024 + (4 * (d & 7) + ((i & 7) >> 1)) * 32 + ((d >> 3) & 3) * 8 + (i & 1) + 2 * ((i >> 3) & 1) + 4 * ((i >> 4) & 1);
}
// 位址 = base + 塊 * bs + head * hs。blocks>0：環狀（必須是 2 的次方）；0：線性。
// 目標模型每個 head 各自連續存放：兩個 head 交錯時只用得到 L1 一半的 set，預抓會互相擠掉（實測慢 10%）
struct KVRef { uint8_t* base = nullptr; int blocks = 0; int heads = NKV; int kvb = KVB16; size_t bs = 0, hs = 0; };
__host__ __device__ inline KVRef kv_ring(uint8_t* base, int blocks, int heads) { return KVRef{base, blocks, heads, KVB16, (size_t)heads * KVB16, (size_t)KVB16}; }
// 滑動視窗層（39 層，帶位置編碼）用 16 位元：K 為 f16、V 為 bf16。E4M3 只有 3 位元尾數，用在這些層會讓程式碼類文字的 NLL 變差 0.07–0.1
// （tests/test_attr 與 f32 精確版配對量測：尾數 3 位元 +0.07、5 位元 +0.024、7 位元 +0.008、10 位元 0）。-DSWA_KV_BITS=8 可編出全 FP8 的版本作比較。
#ifndef SWA_KV_BITS
#define SWA_KV_BITS 16
#endif
constexpr int KVBS = SWA_KV_BITS == 16 ? KVB16 : KVB8;
__host__ __device__ inline KVRef kv_ring_swa(uint8_t* base, int blocks) { return KVRef{base, blocks, NKV, KVBS, (size_t)KVBS, (size_t)blocks * KVBS}; }
__host__ __device__ inline KVRef kv_linear8(uint8_t* base, size_t hs) { return KVRef{base, 0, NKV, KVB8, (size_t)KVB8, hs}; }
__host__ __device__ inline uint8_t* kv_block(const KVRef& kv, int64_t slot, int h) { int64_t b = slot >> 6; if (kv.blocks) b &= kv.blocks - 1; return kv.base + b * kv.bs + h * kv.hs; }
