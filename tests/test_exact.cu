// 注意力近似（KV 的精度、bf16 機率、tensor core）對整個模型輸出的影響：與 f32 精確版逐位置配對比較。用法：test_exact <ref 檔...>；FLOOR=1 另外量精確版自己換 chunk 大小的差異（雜訊底線，時間加倍）
#include "../src/model.h"
#include <vector>
#include "exact_attn.h"
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
struct Out { std::vector<double> lp; std::vector<int> top; std::vector<char> in; };  // in：實際的 token 在前 64 名內
struct Stat { double s = 0, q = 0, a = 0; long n = 0, same = 0; void add(double d, bool e) { s += d; q += d * d; a += fabs(d); n++; same += e; } void print(const char* nm) const { const double m = s / n, se = sqrt((q / n - m * m) / n); printf("  %-34s NLL 差 %+.4f ± %.4f（%.1f σ），|Δlogp| %.4f，top-1 一致 %.2f%%\n", nm, -m, se, fabs(m) / se, a / n, 100.0 * same / n); } };
int main(int ac, char** av) {
  cuda_setup(); cudaStream_t s; CK(cudaStreamCreate(&s)); Model m; m.load(getenv("MUSE_MODEL") ? getenv("MUSE_MODEL") : "models/muse-glimmer-1.5-30b-nvfp4-uncensored", s); constexpr int CM = 1024, CAP = 4096; Fwd f; f.init(CM); TextKV kv; uint8_t* buf; const size_t per = (size_t)CAP / 64 * NKV * KVBS; g_cap = CAP; CK(cudaMalloc(&buf, per * NL));
  for (int l = 0; l < NL; l++) kv.layer[l] = is_global(l) ? kv_linear8(buf + per * l, per / 2) : kv_ring_swa(buf + per * l, CAP / 64);
  int *tok, *depth; CK(cudaMalloc(&tok, CM * 4)); CK(cudaMalloc(&depth, CM * 4)); { std::vector<int> d(CM); for (int i = 0; i < CM; i++) d[i] = i; CK(cudaMemcpy(depth, d.data(), CM * 4, cudaMemcpyHostToDevice)); }
  auto run = [&](const std::vector<int>& t, int C, bool ex) { g_exact = ex; const int N = t.size(); std::vector<int> id(N * 64); std::vector<float> v(N * 64), z(N);
    for (int L = 0; L < N; L += C) { const int T = std::min(C, N - L), MB = fwd_mb(T); CK(cudaMemcpy(tok, t.data() + L, T * 4, cudaMemcpyHostToDevice)); forward(m, f, kv, Batch{tok, depth, nullptr, T, L}, s);
      for (int g = 0; g * MB < T; g++) { const int n = std::min(MB, T - g * MB), o = L + g * MB; head(m, f, T, g, true, s); CK(cudaMemcpyAsync(v.data() + o * 64, f.val, n * 256, cudaMemcpyDeviceToHost, s)); CK(cudaMemcpyAsync(id.data() + o * 64, f.idx, n * 256, cudaMemcpyDeviceToHost, s)); CK(cudaMemcpyAsync(z.data() + o, f.lse, n * 4, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); } }
    Out r; r.lp.resize(N); r.top.resize(N); r.in.assign(N, 0); for (int i = 1; i < N; i++) { const int* I = &id[(i - 1) * 64]; const float* V = &v[(i - 1) * 64]; double lp = V[63] - z[i - 1]; for (int j = 0; j < 64; j++) if (I[j] == t[i]) { lp = V[j] - z[i - 1]; r.in[i] = 1; break; } r.lp[i] = lp; r.top[i] = I[0]; } return r; };  // 不在 top-64 時以第 64 名的值代替
  const bool floor2 = getenv("FLOOR") != nullptr; Stat fl, a, b, va, vx; printf("（正值代表 NLL 變差）\n");
  for (int k = 1; k < ac; k++) { std::ifstream in(av[k]); int N; in >> N; std::vector<int> t(N); for (int& x : t) in >> x; std::vector<double> vl(N, 1); std::vector<int> vt(N); for (int i = 1; i < N; i++) { int c; in >> c; double best = -1e9; for (int j = 0; j < c; j++) { int d; double p; in >> d >> p; if (d == t[i]) vl[i] = p; if (p > best) best = p, vt[i] = d; } }
    const double t0 = now_ms(); const Out x1 = run(t, 896, true); const Out x2 = floor2 ? run(t, 512, true) : Out{}; const double t1 = now_ms(); const Out y1 = run(t, 896, false), y2 = run(t, 512, false); double nx = 0, ny = 0; for (int i = 1; i < N; i++) nx -= x1.lp[i], ny -= y1.lp[i];
    for (int i = 1; i < N; i++) { if (floor2) fl.add(x2.lp[i] - x1.lp[i], x2.top[i] == x1.top[i]); a.add(y1.lp[i] - x1.lp[i], y1.top[i] == x1.top[i]); b.add(y2.lp[i] - x1.lp[i], y2.top[i] == x1.top[i]); if (vl[i] <= 0 && x1.in[i] && y1.in[i]) {  // 不在前 64 名的位置只有上限值，不能和 vLLM 相減
      va.add(y1.lp[i] - vl[i], y1.top[i] == vt[i]); vx.add(x1.lp[i] - vl[i], x1.top[i] == vt[i]); } }
    printf("%-26s %5d token：NLL 精確 %.4f，本引擎 %.4f（精確版 %.1f 秒）\n", std::string(av[k]).substr(std::string(av[k]).rfind('/') + 1).c_str(), N, nx / (N - 1), ny / (N - 1), (t1 - t0) / 1e3); fflush(stdout); }
  printf("合計 %ld 個位置\n", a.n); if (floor2) fl.print("精確 512 − 精確 896（雜訊底線）"); a.print("本引擎 896 − 精確 896"); b.print("本引擎 512 − 精確 896"); va.print("本引擎 − vLLM"); vx.print("精確 − vLLM");
  // 每層 KV 落在 E4M3 次正規範圍（相對精度變差）的比例
  std::vector<uint8_t> hb(per * NL); CK(cudaMemcpy(hb.data(), buf, hb.size(), cudaMemcpyDeviceToHost)); printf("次正規比例（K／V，%%）："); for (int l = 0; l < NL; l++) { if (!is_global(l) && KVBS != KVB8) continue; size_t c[2] = {}, n = 0; for (int h = 0; h < NKV; h++) for (int bk = 0; bk < 40; bk++) { const uint8_t* p = &hb[per * l + per / 2 * h + (size_t)bk * KVB8]; n += KVB8 / 2; for (int i = 0; i < KVB8 / 2; i++) c[0] += (p[i] & 0x78) == 0, c[1] += (p[KVB8 / 2 + i] & 0x78) == 0; } printf(" %d:%.1f/%.1f", l, 100.0 * c[0] / n, 100.0 * c[1] / n); } printf("\n");
}
