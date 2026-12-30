// 量單次前向（含 lm_head）的時間與各類 kernel 的占比。用法：bench_fwd [pf|nopf] [prof] L,L,... T,T,...
#include "../src/model.h"
#include "../src/prof.h"
#include "meter.h"
#include "../src/mma.h"
#include <vector>
#include <sstream>
#include <algorithm>
#include <thread>
#include <array>
__global__ void k_clk(double* o) { unsigned long long a, b; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a)); const long long c = clock64(); do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b)); while (b - a < 20000); *o = (double)(clock64() - c) / (b - a) * 1000; }
// KV 填常態分布的亂數。這張卡受功耗限制，耗電又跟資料有關：填固定值時運算元的位元不翻轉，長 context 會量得太快（131K 時約 12%）
__device__ float rnd(uint64_t i) { auto h = [](uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; return (uint32_t)((x ^ (x >> 33)) >> 32); }; return sqrtf(-2.f * logf((h(2 * i + 1) + 1.f) / 4294967808.f)) * cosf(h(2 * i + 2) * 1.4629181e-9f); }
__global__ void k_fill(uint8_t* b, size_t n, size_t kvb) {  // 每塊前半是 K、後半是 V
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n / 4; i += (size_t)gridDim.x * blockDim.x) { const bool v = (i * 4) % kvb >= kvb / 2; uint32_t w;
    if (kvb == KVB8) { const float g = v ? V8_GAIN : K8_GAIN; w = f32x2_to_e4m3x2(rnd(4 * i) * g, rnd(4 * i + 1) * g) | (f32x2_to_e4m3x2(rnd(4 * i + 2) * g, rnd(4 * i + 3) * g) << 16); }
    else w = v ? pack_bf16x2(rnd(4 * i), rnd(4 * i + 1)) : pack_f16x2(rnd(4 * i), rnd(4 * i + 1)); *(uint32_t*)(b + i * 4) = w; }
}
static std::vector<int> lst(const char* s) { std::vector<int> r; std::stringstream q(s); std::string t; while (getline(q, t, ',')) r.push_back(atoi(t.c_str())); return r; }
// 示波器：每約 1 us 取樣一次「消耗到哪裡」與「預抓送到哪裡」（後者需 -DFEED_DBG）
__global__ void k_scope(const uint64_t* prog, uint64_t* out, int n) { uint64_t t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); for (int i = 0; i < n; i++) { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); out[3 * i] = t - t0; out[3 * i + 1] = ld_rlx(prog); out[3 * i + 2] = ld_rlx(prog + 16); while (true) { uint64_t u; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(u)); if (u - t >= 1000) break; } } }
int main(int argc, char** argv) {
  cuda_setup(); cudaStream_t s, p; CK(cudaStreamCreate(&s)); CK(cudaStreamCreate(&p)); Model m; m.load(getenv("MUSE_MODEL") ? getenv("MUSE_MODEL") : "models/muse-glimmer-1.5-30b-nvfp4-uncensored", s);
  bool pf = true, prof = false; std::vector<int> Ls = {2100}, Ts = {16, 64, 128, 512}; int k = 0; for (int i = 1; i < argc; i++) { std::string a = argv[i]; if (a == "nopf") pf = false; else if (a == "pf") pf = true; else if (a == "prof") prof = true; else (k++ ? Ts : Ls) = lst(argv[i]); }
  int Lm = 0; for (int L : Ls) Lm = std::max(Lm, L); constexpr int CM = 2048; const int CAP = (Lm + CM + 127) / 64 * 64; Fwd f; f.init(CM);
  TextKV kv; for (int l = 0; l < NL; l++) { const bool g = is_global(l); const int blocks = g ? CAP / 64 : 128; const size_t kb = g ? KVB8 : KVBS; uint8_t* b; CK(cudaMalloc(&b, blocks * NKV * kb)); k_fill<<<4096, 256, 0, s>>>(b, (size_t)blocks * NKV * kb, kb); CK(cudaGetLastError()); kv.layer[l] = g ? kv_linear8(b, (size_t)blocks * KVB8) : kv_ring_swa(b, blocks); }
  int *tok, *depth; CK(cudaMalloc(&tok, CM * 4)); CK(cudaMalloc(&depth, CM * 4)); std::vector<int> d(CM), t(CM); for (int i = 0; i < CM; i++) d[i] = i, t[i] = 1000 + i * 37 % 50000; CK(cudaMemcpy(depth, d.data(), CM * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(tok, t.data(), CM * 4, cudaMemcpyHostToDevice));
  const bool wfix = getenv("WIN") != nullptr; auto pass = [&](int T, int64_t L, bool use) { Stream& st = f.st; if (!wfix) st.win = Stream::win_for(T); if (use) st.feed(1, [&] { plan_forward(m, st, kv, L, T); }, 1, [&] { plan_first(m, st); }, p); else st.off(); forward(m, f, kv, Batch{tok, depth, nullptr, T, L}, s); head(m, f, T, (T - 1) / fwd_mb(T), false, s); };
  // 這張卡會撞到功耗上限，前幾步比之後快很多；所以預設先暖機 WARM 毫秒，再量 MEAS 毫秒的平均，並報告每步能耗與實際時脈
  auto envl = [](const char* n, int d) { return getenv(n) ? lst(getenv(n)) : std::vector<int>{d}; }; const double warm = envl("WARM", 500)[0], meas = envl("MEAS", 500)[0]; Meter meter; double* ck; CK(cudaHostAlloc(&ck, 8, 0));
  if (getenv("TRACE")) { std::this_thread::sleep_for(std::chrono::milliseconds(1500)); const int T = Ts[0], N = atoi(getenv("TRACE")); std::vector<std::array<double, 3>> r; const double t0 = now_ms(); for (int i = 0; i < N; i++) { const double a = now_ms(); pass(T, Ls[0], pf); CK(cudaStreamSynchronize(s)); const double d = now_ms() - a; k_clk<<<1, 1, 0, s>>>(ck); CK(cudaStreamSynchronize(s)); r.push_back({a - t0, d, *ck}); }  // 從閒置開始逐步記錄
    for (int i = 0; i < N; i += i < 20 ? 1 : 5) printf("  %6.0f ms  第 %3d 步 %.2f ms  %.0f MHz\n", r[i][0], i, r[i][1], r[i][2]); return 0; }
  if (const char* fn = getenv("SCOPE")) { const int T = Ts[0], N = 16000; uint64_t* o; CK(cudaHostAlloc(&o, N * 24, 0)); cudaStream_t s3; CK(cudaStreamCreate(&s3)); const double t0 = now_ms(); while (now_ms() - t0 < 500) { pass(T, Ls[0], pf); CK(cudaStreamSynchronize(s)); }
    { FILE* fq = fopen((std::string(fn) + ".seg").c_str(), "w"); Stream d; const uint64_t v0 = f.st.v; auto seg = [&](const char* n, uint64_t a, size_t b) { fprintf(fq, "%s %lu %lu\n", n, (unsigned long)(v0 + a), (unsigned long)(v0 + a + b)); }; const int64_t L = Ls[0];  // 各階段在串流中的範圍
      for (int l = 0; l < NL; l++) { d.use(Model::NREG); size_t b = m.qkvg[l].g.bytes(); seg("qkvg", d.use(b), b); b = is_global(l) ? Stream::kv_bytes(L + T, attn_splits(L, T, 0, true)) : Stream::ring_bytes(std::max<int64_t>(0, L - SWA + 1), L + T, NKV); d.use(b); b = m.o[l].g.bytes(); seg("o", d.use(b), b); b = m.gu[l].g.bytes(); seg("gate_up", d.use(b), b); b = m.dn[l].g.bytes(); seg("down", d.use(b), b); } const size_t b = m.head.g.bytes(); seg("head", d.use(b), b); fclose(fq); }
    k_scope<<<1, 1, 0, s3>>>(f.st.prog, o, N); pass(T, Ls[0], pf); CK(cudaDeviceSynchronize()); FILE* fp = fopen(fn, "w"); for (int i = 0; i < N; i++) fprintf(fp, "%lu %lu %lu\n", (unsigned long)o[3 * i], (unsigned long)o[3 * i + 1], (unsigned long)o[3 * i + 2]); fclose(fp); return 0; }
  // FEED_N、FEED_GBS、WIN 可給逗號分隔的清單，在同一個行程內逐一量測
  for (int L : Ls) for (int fn : envl("FEED_N", g_feed.ctas)) for (int gb : envl("FEED_GBS", (int)g_feed.gbs)) for (int wn : envl("WIN", (int)(f.st.win >> 20))) { g_feed.ctas = fn; g_feed.gbs = gb; f.st.win = (uint64_t)wn << 20; const bool sweep = getenv("FEED_N") || getenv("FEED_GBS") || getenv("WIN"); if (sweep) printf("L=%d N=%3d GBS=%d WIN=%d ", L, fn, gb, wn);
   for (int T : Ts) { double best = 1e9, cpu = 0; const bool use = pf && T <= 128; auto one = [&] { const double t0 = now_ms(); pass(T, L, use); cpu = now_ms() - t0; CK(cudaStreamSynchronize(s)); const double d = now_ms() - t0; best = std::min(best, d); return d; };
    const double w0 = now_ms(); int n = 0; do one(); while (++n < 3 || now_ms() - w0 < warm); const double first = best; best = 1e9; meter.begin(); const double m0 = now_ms(); n = 0; do one(), n++; while (n < 3 || now_ms() - m0 < meas); const double dt = now_ms() - m0, avg = dt / n; meter.end(); const double J = meter.W * avg / 1000; k_clk<<<1, 1, 0, s>>>(ck); CK(cudaStreamSynchronize(s));
    if (sweep) { printf(" | T=%d %.2f（%.0f W、DRAM %.0f GB/s）", T, avg, meter.W, meter.dram); if (T == Ts.back()) printf("\n"); fflush(stdout); }
    else printf("L=%6d T=%4d 預抓=%d：持續 %.3f ms（暖機前最快 %.3f）、%.2f J、%.0f W、%.0f MHz（撞功耗上限 %.0f%%）、DRAM %.0f GB/s（每步 %.2f GB）、tensor %.0f%%、CPU 送出 %.2f ms%s\n", L, T, use, avg, first, J, meter.W, meter.clk, meter.cap, meter.dram, meter.dram * avg / 1e3, meter.tensor, cpu, T > 128 ? (" = " + std::to_string((int)(T / avg * 1000)) + " tok/s").c_str() : ""); fflush(stdout);
    if (prof) { CK(cudaDeviceSynchronize()); prof_enable(true); prof_reset(); if (getenv("LEAD")) g_prof.watch = f.st.prog; const uint64_t v0 = f.st.v; pass(T, L, use); CK(cudaDeviceSynchronize()); prof_print();
      if (g_prof.watch) for (int i = 0; i < 60; i++) { float ms; CK(cudaEventElapsedTime(&ms, g_prof.ev[0].second, g_prof.ev[i].second)); printf("  %-12s 結束 %8.1f us  讀到 %7.1f MB  前緣 %7.1f MB  領先 %6.1f MB\n", g_prof.ev[i].first, ms * 1000, (g_prof.wl[2 * i] - (double)v0) / 1e6, (g_prof.wl[2 * i + 1] - (double)v0) / 1e6, ((double)g_prof.wl[2 * i + 1] - (double)g_prof.wl[2 * i]) / 1e6); } prof_enable(false); } CK(cudaDeviceSynchronize()); } }
}
