// 注意力量化的歸因：在 f32 精確版裡分別模擬把 K／V／Q 存成 E4M3，看哪一項影響模型輸出。
// 用法：test_attr <模式,模式,...> <ref 檔...>；模式為「滑動視窗層:全域層」兩個數字，位元 1=K、2=V、4=Q，例如 5:0 表示只量化滑動視窗層的 K 與 Q
#include "../src/model.h"
#include <vector>
#include "exact_attn.h"
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
struct Out { std::vector<double> lp; std::vector<int> top; };
struct Stat { double s = 0, q = 0, a = 0; long n = 0, same = 0; void add(double d, bool e) { s += d; q += d * d; a += fabs(d); n++; same += e; }
  void print(const char* nm) const { const double m = s / n, se = sqrt((q / n - m * m) / n); printf("  %-22s NLL 差 %+.4f ± %.4f（%4.1f σ），|Δlogp| %.4f，top-1 一致 %.2f%%\n", nm, -m, se, fabs(m) / se, a / n, 100.0 * same / n); fflush(stdout); } };
int main(int ac, char** av) {
  cuda_setup(); cudaStream_t s; CK(cudaStreamCreate(&s)); Model m; m.load(getenv("MUSE_MODEL") ? getenv("MUSE_MODEL") : "models/muse-glimmer-1.5-30b-nvfp4-uncensored", s);
  constexpr int CM = 1024, CAP = 4096; Fwd f; f.init(CM); TextKV kv; uint8_t* buf; const size_t per = (size_t)CAP / 64 * NKV * KVBS; g_cap = CAP; CK(cudaMalloc(&buf, per * NL));
  for (int l = 0; l < NL; l++) kv.layer[l] = is_global(l) ? kv_linear8(buf + per * l, per / 2) : kv_ring_swa(buf + per * l, CAP / 64);
  int *tok, *depth; CK(cudaMalloc(&tok, CM * 4)); CK(cudaMalloc(&depth, CM * 4)); { std::vector<int> d(CM); for (int i = 0; i < CM; i++) d[i] = i; CK(cudaMemcpy(depth, d.data(), CM * 4, cudaMemcpyHostToDevice)); }
  auto run = [&](const std::vector<int>& t, int qs, int qg, bool ex) { g_exact = ex; g_qs = qs; g_qg = qg; const int N = t.size(), C = 896; std::vector<int> id(N * 64); std::vector<float> v(N * 64), z(N);
    for (int L = 0; L < N; L += C) { const int T = std::min(C, N - L), MB = fwd_mb(T); CK(cudaMemcpy(tok, t.data() + L, T * 4, cudaMemcpyHostToDevice)); forward(m, f, kv, Batch{tok, depth, nullptr, T, L}, s);
      for (int g = 0; g * MB < T; g++) { const int n = std::min(MB, T - g * MB), o = L + g * MB; head(m, f, T, g, true, s); CK(cudaMemcpyAsync(v.data() + o * 64, f.val, n * 256, cudaMemcpyDeviceToHost, s)); CK(cudaMemcpyAsync(id.data() + o * 64, f.idx, n * 256, cudaMemcpyDeviceToHost, s)); CK(cudaMemcpyAsync(z.data() + o, f.lse, n * 4, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); } }
    Out r; r.lp.resize(N); r.top.resize(N); for (int i = 1; i < N; i++) { const int* I = &id[(i - 1) * 64]; const float* V = &v[(i - 1) * 64]; double lp = V[63] - z[i - 1]; for (int j = 0; j < 64; j++) if (I[j] == t[i]) { lp = V[j] - z[i - 1]; break; } r.lp[i] = lp; r.top[i] = I[0]; } return r; };
  std::vector<std::pair<int, int>> modes; { std::stringstream q(av[1]); std::string x; while (getline(q, x, ',')) { int a = 0, b = 0; sscanf(x.c_str(), "%d:%d", &a, &b); modes.push_back({a, b}); } }
  std::vector<Stat> st(modes.size() + 1); printf("（正值代表 NLL 變差；每個模式都與 f32 精確版逐位置配對）\n");
  for (int k = 2; k < ac; k++) { std::ifstream in(av[k]); int N; in >> N; std::vector<int> t(N); for (auto& x : t) in >> x; const double t0 = now_ms(); const Out x = run(t, 0, 0, true); double nx = 0; for (int i = 1; i < N; i++) nx -= x.lp[i];
    printf("%s（%d token）：精確版 NLL %.4f\n", std::string(av[k]).substr(std::string(av[k]).rfind('/') + 1).c_str(), N, nx / (N - 1)); fflush(stdout);
    for (size_t j = 0; j <= modes.size(); j++) { const bool eng = j == modes.size(); const Out y = eng ? run(t, 0, 0, false) : run(t, modes[j].first, modes[j].second, true); Stat one; for (int i = 1; i < N; i++) { const double d = y.lp[i] - x.lp[i]; one.add(d, y.top[i] == x.top[i]); st[j].add(d, y.top[i] == x.top[i]); }
      char nm[64]; if (eng) snprintf(nm, sizeof nm, "本引擎"); else snprintf(nm, sizeof nm, "視窗層 %d／全域層 %d", modes[j].first, modes[j].second); one.print(nm); }
    printf("  （%.0f 秒）\n", (now_ms() - t0) / 1e3); }
  if (ac > 3) { printf("合計\n"); for (size_t j = 0; j <= modes.size(); j++) { char nm[64]; if (j == modes.size()) snprintf(nm, sizeof nm, "本引擎"); else snprintf(nm, sizeof nm, "視窗層 %d／全域層 %d", modes[j].first, modes[j].second); st[j].print(nm); } }
}
