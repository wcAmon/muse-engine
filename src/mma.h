// Blackwell (sm_120a) tensor core 指令封裝。fragment 排列依官方 PTX ISA 9.7.16.5。
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// W4A4 NVFP4：D[16x8] += (A[16x64] ∘ scaleA) * (B[64x8] ∘ scaleB)。
// TA 選 A 的 scale 由 quad 中的 lane {0,1}(TA=0) 或 {2,3}(TA=1) 提供；TB 選 B 的 scale 由 lane TB 提供。
template <int TA, int TB>
__device__ __forceinline__ void mma_nvfp4(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,%12},%11,{0,%13};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(TA), "n"(TB));
}
__device__ __forceinline__ void mma_f16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 兩個 E2M1（一個 byte，低 nibble 在前）-> f16x2
__device__ __forceinline__ uint32_t fp4x2_to_f16x2(uint32_t b) {
  uint32_t r; asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(r) : "r"(b)); return r;
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t b) {
  uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"((unsigned short)b)); return r;
}
__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
  uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float bf16_to_f32(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
// 256-bit 載入。EV=1：讀完即可最先逐出（權重只用一次）；NA=1：不進 L1
template <int EV, int NA> __device__ __forceinline__ void ld256(uint32_t (&r)[8], const void* p) {
  if constexpr (!EV && NA) asm volatile("ld.global.L1::no_allocate.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "l"(p));
  else if constexpr (EV == 1 && NA) asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "l"(p));
  else asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "l"(p));
}
__device__ __forceinline__ void st256(void* p, const uint32_t (&r)[8]) {
  asm volatile("st.global.v8.b32 [%8], {%0,%1,%2,%3,%4,%5,%6,%7};" :: "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "l"(p));
}
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(p)); }
// 把 p 所在的 32 bytes 帶進 L1，不占暫存器也不會等待。只有這個帶 ::32B.valid_addr 的新形式有效；一般的 prefetch.global.L1 在這一代 GPU 上沒有作用
__device__ __forceinline__ void prefetch_l1v(const void* p) { asm volatile("prefetch.global.L1::32B.valid_addr [%0];" :: "l"(p)); }
__device__ __forceinline__ void prefetch_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];" :: "l"(p)); }
// FP8 (E4M3) 16x8x32，每列(A)與每欄(B)一個 2 的次方 scale
template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void mma_mxfp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%12,%13},%11,{%14,%15};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
}
__device__ __forceinline__ void mma_fp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ uint32_t f16x2_to_e4m3x2(uint32_t a) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(a)); return r; }
__device__ __forceinline__ uint32_t ex2_f16x2(uint32_t a) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(a)); return r; }
__device__ __forceinline__ float f16lo(uint32_t v) { return __half2float(__ushort_as_half((unsigned short)(v & 0xffff))); }
__device__ __forceinline__ float f16hi(uint32_t v) { return __half2float(__ushort_as_half((unsigned short)(v >> 16))); }
// 正數 float -> UE4M3（四捨六入五成雙），夾在 [2^-9, 448]
__device__ __forceinline__ uint32_t f32_to_ue4m3(float x) {
  x = fminf(fmaxf(x, 0.001953125f), 448.f);
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(x)); return r & 0x7f;
}
__host__ __device__ __forceinline__ float ue4m3_to_f32(uint32_t b) {
  int e = (b >> 3) & 15, m = b & 7;
  return e ? (1.f + m * 0.125f) * (e >= 7 ? (float)(1 << (e - 7)) : 1.f / (1 << (7 - e))) : m * 0.001953125f;
}
// 近似倒數（1 ulp）。一般的 a/b 會編成 IEEE 除法加慢路徑呼叫，用在每個元素上比矩陣乘法還慢
__device__ __forceinline__ float rcp_a(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float silu_a(float x) { return x * rcp_a(1.f + __expf(-x)); }
// float -> UE4M3 及其實際值，直接用硬體轉型
__device__ __forceinline__ uint32_t f32_to_ue4m3v(float x, float& v) { const uint32_t b = f32_to_ue4m3(x); v = f16lo(e4m3x2_to_f16x2(b)); return b; }
// float -> E2M1 nibble（四捨六入五成雙、飽和到 ±6）
__device__ __forceinline__ uint32_t f32x2_to_fp4x2(float lo, float hi) {
  uint32_t r; asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}

// quad 內 4x4 轉置：lane i 的第 n 個 -> lane n 的第 i 個。輸出就能一次寫 16 bytes 連續資料，不會有零碎的部分扇區寫入
__device__ __forceinline__ void quad_t4(uint32_t (&u)[4], int tid) {
  const bool a = tid & 1, b = tid & 2; uint32_t p0 = __shfl_xor_sync(0xffffffffu, a ? u[0] : u[1], 1), p1 = __shfl_xor_sync(0xffffffffu, a ? u[2] : u[3], 1);
  if (a) { u[0] = p0; u[2] = p1; } else { u[1] = p0; u[3] = p1; }  // (0,1) 與 (2,3) 兩兩交換
  p0 = __shfl_xor_sync(0xffffffffu, b ? u[0] : u[2], 2); p1 = __shfl_xor_sync(0xffffffffu, b ? u[1] : u[3], 2);
  if (b) { u[0] = p0; u[1] = p1; } else { u[2] = p0; u[3] = p1; }
}

// 把 p 所在的整條 L2 line 降為「最先淘汰」：只碰一個扇區；relaxed.gpu 會繞過 L1，確保真的到 L2。
// 實測：讀過的 KV 或 activation 降級後，預抓進來的權重視窗就不會被擠掉，如同它們不存在。
__device__ __forceinline__ void touch_ef(const void* p, uint32_t (&r)[8]) {
  asm volatile("ld.relaxed.gpu.global.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "l"(p));
}
// 跨 kernel 的進度計數（預抓器 <-> 使用端）：relaxed + GPU 範圍，停在 L2。
// 不可用 volatile：它等同系統範圍，在這台統一記憶體機器上很慢，而同一個 SM 的載入依序返回，輪詢一次就會擋住其他 warp。
// 休眠約 ns 奈秒（實際在 [0, 2*ns]）；忙等時脈會占用同一個 sub-partition 的發射機會，拖慢矩陣乘法
__device__ __forceinline__ void nsleep(uint32_t ns) { asm volatile("nanosleep.u32 %0;" : : "r"(ns)); }
__device__ __forceinline__ uint64_t ld_rlx(const uint64_t* p) { uint64_t v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p)); return v; }
__device__ __forceinline__ void st_rlx(uint64_t* p, uint64_t v) { asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory"); }

// ---- 非同步整批搬移：L2 -> shared memory ----
// 一個 warp 只有 6 個 scoreboard，編譯器會讓好幾筆在途的載入共用一個，等其中一筆就得等全部，所以「提早很多步載入暫存器」藏不住 L2 延遲。
// cp.async.bulk 不占 scoreboard：一個執行緒一道指令搬好幾 KB，完成與否由 shared memory 裡的 mbarrier 記錄；計算的 warp 只碰 shared memory（約 52 clk）。
constexpr int SMEM_MAX = 99 * 1024;  // 這一代 GPU 每個 CTA 最多 99 KB
__device__ __forceinline__ uint32_t sm_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t m, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(m), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t m) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(m) : "memory"); }
__device__ __forceinline__ void mb_expect(uint32_t m, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" : : "r"(m), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mb_wait(uint32_t m, uint32_t par) { uint32_t ok; do asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(m), "r"(par) : "memory"); while (!ok); }  // 等第 n 次使用完成：par = n & 1
__device__ __forceinline__ uint64_t l2_first() { uint64_t p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t m) { asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" : : "r"(dst), "l"(src), "r"(n), "r"(m) : "memory"); }
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t m, uint64_t pol) { asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" : : "r"(dst), "l"(src), "r"(n), "r"(m), "l"(pol) : "memory"); }
__device__ __forceinline__ void sm_ld32(uint32_t (&r)[8], uint32_t p) { asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p)); asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4+16];" : "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(p)); }
__device__ __forceinline__ uint32_t sm_ld4(uint32_t p) { uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(p)); return v; }
__device__ __forceinline__ float sm_ldf(uint32_t p) { return __uint_as_float(sm_ld4(p)); }
__device__ __forceinline__ void sm_inc(uint32_t p) { asm volatile("red.shared.add.u32 [%0], 1;" : : "r"(p) : "memory"); }
__device__ __forceinline__ uint32_t sm_cas(uint32_t p, uint32_t cmp, uint32_t val) { uint32_t v; asm volatile("atom.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(v) : "r"(p), "r"(cmp), "r"(val) : "memory"); return v; }
