// 共用工具：錯誤檢查、模型常數。本引擎只服務 Muse-Glimmer-1.5-30B（NVFP4）加 DFlash-2，所以尺寸都寫成編譯期常數。
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <string>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "[cuda] %s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); abort(); } } while (0)
#define DIE(...) do { fprintf(stderr, "[fatal] %s:%d ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); abort(); } while (0)

// ---- 目標模型 ----
constexpr int NL = 52, DM = 6656, FF = 19968, NH = 32, NKV = 2, HD = 128, VOCAB = 202048, SWA = 2048;
constexpr int QD = NH * HD, KD = NKV * HD;            // 4096, 256
constexpr int QKVG = QD + KD + KD + QD;               // 8704：q | k | v | gate
constexpr float RMS_EPS = 1e-5f, POST_EPS = 1e-8f, QK_SCALE = 3.87f, ROPE_THETA = 500000.f;
constexpr float OUT_MULT = 0.19611613513818404f, SOFTCAP = 20.f;
constexpr bool is_global(int l) { return (l & 3) == 3; }  // 每 4 層有一層全域注意力，且不加位置編碼
// ---- DFlash-2 drafter ----
constexpr int DL = 5, DKV = 8, DBLOCK = 16, DTOPK = 16, DRANK = 256, MASK_TOK = 201818;
constexpr int AUX_LAYER[DL] = {1, 13, 25, 37, 49};    // 取這些層「之後」的 hidden state
// ---- 特殊 token ----
constexpr int TOK_BOS = 200000, TOK_EOS = 200001, TOK_EOM = 200007, TOK_EOT = 200008, TOK_START = 200022,
              TOK_MESSAGE = 200023, TOK_IMG_START = 200080, TOK_IMG_END = 200081, TOK_IMAGE = 200090, TOK_PATCH = 200092;

// 必須在第一個 CUDA 呼叫之前執行：預設的延遲載入會在 kernel 第一次使用時等整個 context 閒置，
// 而背景預抓器正等著使用端前進，兩者會互等到逾時
// MUSE_SYNC：等 GPU 的方式。spin 讓一顆 CPU 核心空轉（最快反應，但多一個熱源）、block 讓它睡到 GPU 做完、yield 介於兩者之間
inline void cuda_setup() {
  setenv("CUDA_MODULE_LOADING", "EAGER", 1);
  const char* y = getenv("MUSE_SYNC");
  if (y && *y) CK(cudaSetDeviceFlags(*y == 's' ? cudaDeviceScheduleSpin : *y == 'y' ? cudaDeviceScheduleYield : cudaDeviceScheduleBlockingSync));
  CK(cudaSetDevice(0));
}
inline double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
