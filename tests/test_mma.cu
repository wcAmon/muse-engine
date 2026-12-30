// 逐元素驗證 tensor core 的 fragment/scale 排列與型別轉換（CPU 以 double 計算當標準答案）
#include "../src/common.h"
#include "../src/mma.h"
#include <vector>
#include <cmath>
#include <random>
static const float FP4V[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
static float fp4v(int n) { return (n & 8) ? -FP4V[n & 7] : FP4V[n & 7]; }
struct In { uint8_t a[16][64], sa[16][4], b[64][8], sb[4][8]; };
template <int TA, int TB> __global__ void k(const In* in, float* out) {
  int l = threadIdx.x, g = l >> 2, t = l & 3; uint32_t a[4] = {0,0,0,0}, b[2] = {0,0}, sa = 0x01010101u * 0x7f, sb = 0x01010101u * 0x7f;  // 非提供者故意放錯值
  for (int i = 0; i < 8; i++) { a[0] |= (uint32_t)in->a[g][t*8+i] << (4*i); a[1] |= (uint32_t)in->a[g+8][t*8+i] << (4*i);
    a[2] |= (uint32_t)in->a[g][32+t*8+i] << (4*i); a[3] |= (uint32_t)in->a[g+8][32+t*8+i] << (4*i);
    b[0] |= (uint32_t)in->b[t*8+i][g] << (4*i); b[1] |= (uint32_t)in->b[32+t*8+i][g] << (4*i); }
  if (t == 2*TA || t == 2*TA+1) { sa = 0; int r = g + 8*(t & 1); for (int i = 0; i < 4; i++) sa |= (uint32_t)in->sa[r][i] << (8*i); }
  if (t == TB) { sb = 0; for (int i = 0; i < 4; i++) sb |= (uint32_t)in->sb[i][g] << (8*i); }
  float c[4] = {0,0,0,0}; mma_nvfp4<TA,TB>(c, a[0],a[1],a[2],a[3],b[0],b[1],sa,sb);
  out[g*8+2*t] = c[0]; out[g*8+2*t+1] = c[1]; out[(g+8)*8+2*t] = c[2]; out[(g+8)*8+2*t+1] = c[3];
}
__global__ void cv(const float* x, uint32_t* o, float* f, uint32_t* q) { int i = threadIdx.x;
  if (i < 256) { uint32_t r = fp4x2_to_f16x2(i); f[2*i] = __half2float(__ushort_as_half(r & 0xffff)); f[2*i+1] = __half2float(__ushort_as_half(r >> 16)); }
  if (i < 512) { o[i] = f32_to_ue4m3(x[i]); q[i] = f32x2_to_fp4x2(x[i]*0.02f, -x[i]*0.02f); } }
template <int TA, int TB> int check(In& h, In* d, float* dout) {
  CK(cudaMemcpy(d, &h, sizeof h, cudaMemcpyHostToDevice)); k<TA,TB><<<1,32>>>(d, dout); std::vector<float> o(128); CK(cudaMemcpy(o.data(), dout, 512, cudaMemcpyDeviceToHost));
  double worst = 0; for (int m = 0; m < 16; m++) for (int n = 0; n < 8; n++) { double r = 0, mag = 0; for (int kk = 0; kk < 64; kk++) { double v = (double)fp4v(h.a[m][kk]) * ue4m3_to_f32(h.sa[m][kk/16]) * fp4v(h.b[kk][n]) * ue4m3_to_f32(h.sb[kk/16][n]); r += v; mag += fabs(v); }
    worst = std::max(worst, fabs(o[m*8+n] - r) / (mag + 1e-30)); }
  printf("mma_nvfp4<%d,%d> 相對誤差 %.2e %s\n", TA, TB, worst, worst < 1e-5 ? "OK" : "FAIL"); return worst < 1e-5 ? 0 : 1; }
int main() { std::mt19937 r(1); In h; for (auto& x : h.a) for (auto& y : x) y = r() & 15; for (auto& x : h.b) for (auto& y : x) y = r() & 15;
  for (auto& x : h.sa) for (auto& y : x) y = 40 + r() % 40; for (auto& x : h.sb) for (auto& y : x) y = 40 + r() % 40;
  In* d; float* o; CK(cudaMalloc(&d, sizeof(In))); CK(cudaMalloc(&o, 512)); int bad = 0;
  bad += check<0,0>(h,d,o); bad += check<0,1>(h,d,o); bad += check<0,2>(h,d,o); bad += check<0,3>(h,d,o); bad += check<1,0>(h,d,o); bad += check<1,1>(h,d,o); bad += check<1,2>(h,d,o); bad += check<1,3>(h,d,o);
  std::vector<float> x(512); for (int i = 0; i < 512; i++) x[i] = exp2f(-10 + i * 19.f / 512); float *dx, *df; uint32_t *doo, *dq; CK(cudaMalloc(&dx, 2048)); CK(cudaMalloc(&df, 2048)); CK(cudaMalloc(&doo, 2048)); CK(cudaMalloc(&dq, 2048));
  CK(cudaMemcpy(dx, x.data(), 2048, cudaMemcpyHostToDevice)); cv<<<1,512>>>(dx, doo, df, dq); std::vector<float> f(512); std::vector<uint32_t> e(512), q(512); CK(cudaMemcpy(f.data(), df, 2048, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(e.data(), doo, 2048, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(q.data(), dq, 2048, cudaMemcpyDeviceToHost));
  int b1 = 0, b2 = 0, b3 = 0; for (int i = 0; i < 256; i++) if (f[2*i] != fp4v(i & 15) || f[2*i+1] != fp4v(i >> 4)) b1++;
  for (int i = 0; i < 512; i++) { float v = std::min(std::max(x[i], 0.001953125f), 448.f); float best = 1e9; int bi = 0; for (int c = 1; c < 127; c++) if (fabsf(ue4m3_to_f32(c) - v) < best) { best = fabsf(ue4m3_to_f32(c) - v); bi = c; } if ((int)e[i] != bi) b2++;
    float w = x[i] * 0.02f; best = 1e9; bi = 0; for (int c = 0; c < 8; c++) if (fabsf(FP4V[c] - w) < best) { best = fabsf(FP4V[c] - w); bi = c; } if ((int)(q[i] & 15) != bi || (int)((q[i] >> 4) & 7) != bi || (bi && !(q[i] >> 7 & 1))) b3++; }
  printf("fp4->f16 錯 %d, f32->ue4m3 錯 %d, f32->fp4 錯 %d\n", b1, b2, b3); return bad + b1 + b2 + b3 ? 1 : 0; }
