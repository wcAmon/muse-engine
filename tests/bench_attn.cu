// 注意力 kernel 單獨的速度與精度。用法：bench_attn L,L.. T,T.. [check] [swa]；check：與 CPU float64 結果比較；swa：滑動視窗層（環狀 KV、RoPE）
#include "../src/ops.h"
#include <cuda_fp16.h>
#include <vector>
#include <sstream>
#include <random>
#include <cmath>
#include <cstring>
static std::vector<int> lst(const char* s) { std::vector<int> r; std::stringstream q(s); std::string t; while (getline(q, t, ',')) r.push_back(atoi(t.c_str())); return r; }
static float h2f(uint16_t h) { return __half2float(*(__half*)&h); }
static float e2f(uint8_t b) { const int s = b >> 7, e = (b >> 3) & 15, m = b & 7; const float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf(m / 8.f, -6); return s ? -v : v; }
int main(int ac, char** av) {
  cuda_setup(); auto Ls = lst(av[1]), Ts = lst(av[2]); bool check = false, swa = false; for (int i = 3; i < ac; i++) (std::string(av[i]) == "swa" ? swa : check) = true; const int W = swa ? SWA : 0; int Lm = 0, Tm = 0; for (int x : Ls) Lm = std::max(Lm, x); for (int x : Ts) Tm = std::max(Tm, x);
  const int CT = 1024, NB = swa ? 64 : (Lm + std::max(Tm, CT) + 127) / 64; const int KB = swa ? KVBS : KVB8; uint8_t* kb; CK(cudaMalloc(&kb, (size_t)NB * NKV * KB)); const KVRef kv = swa ? kv_ring_swa(kb, NB) : kv_linear8(kb, (size_t)NB * KVB8); uint16_t *x, *part, *gate; uint8_t* qp; float2* rope; int* depth; float* sum;
  CK(cudaMalloc(&x, (size_t)CT * QKVG * 2)); CK(cudaMalloc(&part, (size_t)PROWS * QD * 2)); CK(cudaMalloc(&sum, (size_t)PROWS * NH * 4)); CK(cudaMalloc(&gate, (size_t)CT * QD * 2)); CK(cudaMalloc(&qp, (size_t)CT * NKV * QPB)); CK(cudaMalloc(&rope, CT * 64 * 8)); CK(cudaMalloc(&depth, CT * 4));
  std::mt19937 rg(1); std::normal_distribution<float> nd; std::vector<uint16_t> hx((size_t)CT * QKVG); std::vector<float> dir(16 * HD); for (auto& d : dir) d = nd(rg); std::vector<int> dp(CT); for (int i = 0; i < CT; i++) dp[i] = i; CK(cudaMemcpy(depth, dp.data(), CT * 4, cudaMemcpyHostToDevice));
  for (int t = 0; t < CT; t++) for (int h = 0; h < QKVG / HD; h++) { const float* u = dir.data() + (rg() % 16) * HD; const float am = (rg() % 100) / 40.f; for (int d = 0; d < HD; d++) { __half z = __float2half(nd(rg) + am * u[d]); hx[((size_t)t * QKVG / HD + h) * HD + d] = *(uint16_t*)&z; } }
  CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  if (!swa) for (int64_t p = 0; p + CT <= (int64_t)NB * 64; p += CT) op_qprep(x, 1, kv, p, CT, nullptr, qp, gate, 0);
  CK(cudaDeviceSynchronize()); cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); std::vector<uint8_t> hk; auto grab = [&] { if (check) { hk.resize((size_t)NB * NKV * KB); CK(cudaMemcpy(hk.data(), kv.base, hk.size(), cudaMemcpyDeviceToHost)); } }; grab(); std::vector<float2> hr(CT * 64);
  for (int L : Ls) for (int T : Ts) {
    if (swa) { for (int64_t p = std::max<int64_t>(0, L + T - 3072) / CT * CT; p < L + T; p += CT) { op_rope(depth, p, CT, rope, 0); op_qprep(x, 1, kv, p, CT, rope, qp, gate, 0); } op_rope(depth, L, T, rope, 0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(hr.data(), rope, T * 64 * 8, cudaMemcpyDeviceToHost)); }
    op_qprep(x, 1, kv, L, T, rope, qp, gate, 0); CK(cudaDeviceSynchronize()); grab();
    AttnArgs a{qp, kv, L, T, W, depth, nullptr, part, sum, nullptr, 0, 0, 0, 0}; double best = 1e9;
    { best = 1e9; for (int i = 0; i < 6; i++) { cudaEventRecord(e0); op_attn(a, 0); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1); if (i) best = std::min<double>(best, ms); }
      const double id = (double)T * 32 * (swa ? std::min<double>(L + T * 0.5, SWA) : L + T * 0.5) * 128 * 2 / (swa ? 172e12 : 339e12) * 1e3; printf("%s L=%6d T=%4d %.3f ms，300 W 下純乘法 %.3f（%.0f%%），%d 段，%.2f us/token/層\n", swa ? "視窗" : "全域", L, T, best, id, id / best * 100, a.splits, best / T * 1e3);
      if (check) { const size_t R = (size_t)a.splits * a.pst; std::vector<uint16_t> hp(R * QD), hg((size_t)T * QD); std::vector<float> hs(R * NH); CK(cudaMemcpy(hp.data(), part, hp.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hs.data(), sum, hs.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hg.data(), gate, hg.size() * 2, cudaMemcpyDeviceToHost));
        auto ho = [&](int t, int hd, int d) { double o = 0, z = 0; for (int i = 0; i < a.splits; i++) { const size_t row = (size_t)i * a.pst + t; const double w = hs[row * NH + hd]; z += w; if (w > 0) o += w * h2f(hp[row * QD + hd * HD + d]); } return o / z * h2f(hg[(size_t)t * QD + hd * HD + d]); };  // 合併各段，乘上 gate
        double se = 0, sr = 0, mxe = 0;
        for (int t : {0, std::min(5, T - 1), T / 2, T - 1}) for (int hd : {0, 7, 9, 15, 16, 31}) { std::vector<double> q(HD); double n = 0; for (int d = 0; d < HD; d++) { q[d] = h2f(hx[(size_t)t * QKVG + hd * HD + d]); n += q[d] * q[d]; } n = 1 / sqrt(n / HD + RMS_EPS); std::vector<double> o(HD, 0.0); double Z = 0; if (swa) for (int d = 0; d < 64; d++) { const float2 r = hr[t * 64 + d]; const double u = q[d], w = q[d + 64]; q[d] = u * r.x - w * r.y; q[d + 64] = w * r.x + u * r.y; }
          for (int64_t p = swa ? std::max(0, L + t - SWA + 1) : 0; p <= L + t; p++) { const uint8_t* B = hk.data() + ((swa ? (p >> 6) % NB : p >> 6) + (size_t)(hd >> 4) * NB) * KB; const bool w16 = KB == KVB16; auto K = [&](int d) { return w16 ? (double)h2f(*(const uint16_t*)(B + k16_off(p & 63, d))) : e2f(B[k8_off(p & 63, d)]) / K8_GAIN; }; auto V = [&](int d) { if (!w16) return (double)e2f(B[v8_off(p & 63, d)]) / V8_GAIN; const uint32_t u = (uint32_t)*(const uint16_t*)(B + v16_off(p & 63, d)) << 16; float f; memcpy(&f, &u, 4); return (double)f; };
            double s = 0; for (int d = 0; d < HD; d++) s += q[d] * n * K(d); const double w = exp(s * QK_SCALE / sqrt((double)HD)); Z += w; for (int d = 0; d < HD; d++) o[d] += w * V(d); }
          double e = 0, r = 0; for (int d = 0; d < HD; d++) { const double gt = 1 / (1 + exp(-(double)h2f(hx[(size_t)t * QKVG + QD + 2 * KD + hd * HD + d]))), y = o[d] / Z * gt, z = ho(t, hd, d); e += (y - z) * (y - z); r += y * y; } se += e; sr += r; mxe = std::max(mxe, sqrt(e / r)); }
        printf("   與 float64 相對誤差：整體 %.4f，最差的 head %.4f\n", sqrt(se / sr), mxe); } } }
}
