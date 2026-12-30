// 取樣正確性：pick() 用共享 Gumbel 雜訊取 argmax，結果應與直接從（溫度、top-k、top-p、min-p 處理後的）機率分布取樣相同。只用 CPU
#include "../src/spec.h"
#include <random>
#include <cstdio>
static double pval(double x, int df) { const double z = (pow(x / df, 1. / 3) - (1 - 2. / (9 * df))) / sqrt(2. / (9 * df)); return 0.5 * erfc(z / sqrt(2)); }  // Wilson–Hilferty 近似
int main() {
  std::mt19937_64 r(7); std::normal_distribution<float> nd; int bad = 0, n = 0; double mn = 1; constexpr int N = 400000;
  struct C { float t, tp, mp; int tk; }; const C cs[] = {{1, 1, 0, 0}, {1, .95f, 0, 64}, {.6f, .95f, 0, 64}, {1.5f, .8f, 0, 20}, {.8f, 1, .1f, 0}, {1, .5f, 0, 5}};
  for (const C& c : cs) for (float spread : {0.7f, 2.f, 5.f}) {
    float v[64]; int id[64]; for (int i = 0; i < 64; i++) v[i] = nd(r) * spread + 10, id[i] = r() % 200000; std::sort(v, v + 64, std::greater<float>()); Sampling sp; sp.temperature = c.t; sp.top_p = c.tp; sp.min_p = c.mp; sp.top_k = c.tk;
    // 期望分布（獨立寫法：先 softmax，再逐步截斷）
    const int k = c.tk > 0 ? std::min(64, c.tk) : 64; std::vector<double> p(k); double z = 0; for (int i = 0; i < k; i++) z += p[i] = exp((double)(v[i] - v[0]) / c.t); for (auto& x : p) x /= z; double cum = 0; for (auto& x : p) { const double y = x; if (cum >= c.tp) x = 0; cum += y; } for (auto& x : p) if (x < c.mp * p[0]) x = 0; z = 0; for (double x : p) z += x; for (auto& x : p) x /= z;
    std::unordered_map<int, int> at; for (int i = 0; i < 64; i++) at[id[i]] = i; std::vector<long> h(64), jt(16); int prev = -1; sp.seed = r();
    for (int i = 0; i < N; i++) { const int q = at[pick(v, id, 64, i, sp, nullptr)]; h[q]++; if (prev >= 0) jt[std::min(prev, 3) * 4 + std::min(q, 3)]++; prev = q; }
    double x2 = 0, e0 = 0, o0 = 0; int df = -1; bool ill = false; for (int i = 0; i < 64; i++) { const double e = (i < k ? p[i] : 0) * N; if (e == 0) { ill |= h[i] > 0; continue; } if (e < 8) { e0 += e; o0 += h[i]; continue; } x2 += (h[i] - e) * (h[i] - e) / e; df++; } if (e0 >= 8) x2 += (o0 - e0) * (o0 - e0) / e0, df++;
    double g[4] = {}; for (int i = 0; i < k; i++) g[std::min(i, 3)] += p[i]; double y2 = 0; int d2 = 0; for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) { const double e = g[a] * g[b] * (N - 1); if (e >= 8) y2 += (jt[a * 4 + b] - e) * (jt[a * 4 + b] - e) / e, d2++; }  // 相鄰位置互相獨立
    const double a = df > 0 ? pval(x2, df) : 1, b = d2 > 1 ? pval(y2, d2 - 1) : 1; n += 2; mn = std::min({mn, a, b}); const bool f = ill || a < 1e-4 || b < 1e-4; bad += f;
    printf("T=%.1f top_p=%.2f min_p=%.1f top_k=%2d 分散 %.1f：卡方 p=%.3f，相鄰獨立性 p=%.3f%s\n", c.t, c.tp, c.mp, c.tk, spread, a, b, f ? "  ★" : ""); }
  printf("%d 項檢定，最小 p 值 %.4f，異常 %d\n", n, mn, bad); return bad != 0;
}
