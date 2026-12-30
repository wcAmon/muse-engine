// 推測解碼的 CPU 端：共享 Gumbel 雜訊取樣、候選樹。
// 取樣定義為 argmax(log p / T + g(seed, 位置, token))，這就是從 p 精確取樣；
// drafter 用同一份雜訊挑候選，所以溫度 1.0 時也能預先猜到目標模型會抽中哪個 token，而輸出分布完全不變。
#pragma once
#include "common.h"
#include <vector>
#include <queue>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <unordered_map>

inline uint64_t mix64(uint64_t x) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27; x *= 0x94d049bb133111ebull; return x ^ (x >> 31); }
inline float gumbel(uint64_t seed, int64_t pos, int tok) {
  const uint64_t h = mix64(mix64(seed + 0x9e3779b97f4a7c15ull * (uint64_t)(pos + 1)) ^ (0xd6e8feb86659fd93ull * (uint64_t)(tok + 1))); return (float)-std::log(-std::log(((h >> 11) + 0.5) * 0x1p-53));
}
struct Sampling { float temperature = 1.f, top_p = 1.f, min_p = 0.f; int top_k = 0; float rep = 1.f, freq = 0.f, pres = 0.f; uint64_t seed = 0; bool penal() const { return rep != 1.f || freq != 0.f || pres != 0.f; } };

// 重複懲罰的統計：repetition 看 prompt 加輸出；frequency、presence 只看輸出（與 vLLM 相同）
struct Penalty { std::vector<bool> seen; std::unordered_map<int, int> out; void add(int t) { out[t]++; if (t >= 0 && t < (int)seen.size()) seen[t] = true; } };

// 限制可以輸出的 token（JSON schema、指定工具）。ok 依目前狀態判斷；沿著被接受的路徑逐個 accept
struct Constraint { virtual ~Constraint() {} virtual bool ok(int tok) = 0; virtual void accept(int tok) = 0; virtual int fallback() = 0; };

// 從 top-64（由大到小）選出 token。順序與 vLLM 相同：懲罰 -> 溫度 -> top-k -> top-p（在 top-k 內重新正規化）-> min-p -> 取樣
inline int pick(const float* val, const int* idx, int n, int64_t pos, const Sampling& sp, const Penalty* pen, Constraint* con = nullptr) {
  float v[64]; int id[64]; for (int i = 0; i < n; i++) v[i] = val[i], id[i] = idx[i];
  if (con) { int k = 0; for (int i = 0; i < n; i++) if (con->ok(id[i])) v[k] = v[i], id[k++] = id[i]; if (!k) return con->fallback(); n = k; }
  if (pen && sp.penal()) { for (int i = 0; i < n; i++) { if (sp.rep != 1.f && pen->seen[id[i]]) v[i] = v[i] > 0 ? v[i] / sp.rep : v[i] * sp.rep; auto it = pen->out.find(id[i]); if (it != pen->out.end()) v[i] -= sp.pres + sp.freq * it->second; }
    int o[64]; for (int i = 0; i < n; i++) o[i] = i; std::stable_sort(o, o + n, [&](int a, int b) { return v[a] > v[b]; }); float w[64]; int jd[64]; for (int i = 0; i < n; i++) w[i] = v[o[i]], jd[i] = id[o[i]]; for (int i = 0; i < n; i++) v[i] = w[i], id[i] = jd[i]; }
  if (sp.temperature <= 1e-5f) return id[0];
  int k = sp.top_k > 0 ? std::min(sp.top_k, n) : n; const double it = 1.0 / sp.temperature; double p[64], z = 0; for (int i = 0; i < k; i++) z += p[i] = std::exp((v[i] - v[0]) * it);
  if (sp.top_p < 1.f) { double c = 0; int j = 0; while (j < k && c < sp.top_p * z) c += p[j++]; k = std::max(1, j); }
  if (sp.min_p > 0.f) { int j = 1; while (j < k && p[j] >= sp.min_p) j++; k = j; }
  int b = 0; double bs = -1e300; for (int i = 0; i < k; i++) { const double s = v[i] * it + gumbel(sp.seed, pos, id[i]); if (s > bs) bs = s, b = i; } return id[b];
}

// 在上下文裡找目前結尾的最長重複片段（至少 3 個 token），用它之後的內容當草稿
struct Ngram {
  std::vector<int> t, prev; std::vector<int> tab; uint32_t mask = 0;
  void clear() { t.clear(); prev.clear(); tab.assign(1 << 16, -1); mask = (1 << 16) - 1; }
  Ngram() { clear(); }
  static uint32_t h3(const int* p) { return (uint32_t)(mix64((uint64_t)(uint32_t)p[0] | (uint64_t)(uint32_t)p[1] << 21 | (uint64_t)(uint32_t)p[2] << 42)); }
  void link(int i) { if (i < 2) return; int& x = tab[h3(&t[i - 2]) & mask]; prev[i] = x; x = i; }
  void push(int tok) { t.push_back(tok); prev.push_back(-1); if (t.size() > tab.size()) { tab.assign(tab.size() * 4, -1); mask = tab.size() - 1; for (size_t i = 0; i < t.size(); i++) prev[i] = -1, link(i); } else link((int)t.size() - 1); }
  void truncate(size_t n) { while (t.size() > n) { const int i = (int)t.size() - 1; if (i >= 2) tab[h3(&t[i - 2]) & mask] = prev[i]; t.pop_back(); prev.pop_back(); } }  // 後進先出，直接還原雜湊鏈
  // 回傳比對長度；j：重複片段最後一個 token 的位置
  int find(int& j) const { const int n = (int)t.size(); if (n < 4) return 0; int best = 0, tries = 0; for (int p = prev[n - 1]; p >= 0 && tries < 64; p = prev[p], tries++) { int l = 0; while (l < 256 && p - l >= 0 && t[p - l] == t[n - 1 - l]) l++; if (l > best) best = l, j = p; } return best >= 3 ? best : 0; }
  // 從位置 j 之後取 n 個 token；超過目前結尾時視為週期重複
  void take(int j, int n, int* out) const { const int e = (int)t.size(); for (int k = 0; k < n; k++) out[k] = j + 1 + k < e ? t[j + 1 + k] : out[j + 1 + k - e]; }
};
struct Node { int tok, parent, depth; float p, raw; int child = -1, sib = -1; };  // p：這個節點被接受的估計機率（校準後）；raw：drafter 的原始路徑機率
struct Tree {
  std::vector<Node> nd;
  int add(int tok, int parent, float p, float raw = 1.f) { const int i = nd.size(); nd.push_back({tok, parent, parent < 0 ? 0 : nd[parent].depth + 1, p, raw}); if (parent >= 0) { nd[i].sib = nd[parent].child; nd[parent].child = i; } return i; }
  int find(int i, int tok) const { for (int c = nd[i].child; c >= 0; c = nd[c].sib) if (nd[c].tok == tok) return c; return -1; }
};
// 依「路徑機率」由大到小展開節點。score[t][p][c]：第 t 個位置在前一個候選為 p 時，候選 c 的分數；pos0：根節點的位置
struct TreeBuilder {
  struct Kid { float p; int c; }; Kid kid[15][16][16]; bool done[15][16]; bool chain = false;  // chain：只走最可能的一條鏈（對照用）
  void row(const int* cand, const float* score, int t, int p, int64_t pos, const Sampling& sp, float tau) {
    float s[16], m = -1e30f, z = 0; for (int c = 0; c < 16; c++) { s[c] = score[(t * 16 + p) * 16 + c]; if (sp.temperature > 1e-5f) s[c] += sp.temperature * gumbel(sp.seed, pos, cand[t * 16 + c]); s[c] /= tau; m = std::max(m, s[c]); }
    for (int c = 0; c < 16; c++) z += s[c] = std::exp(s[c] - m); for (int c = 0; c < 16; c++) kid[t][p][c] = {s[c] / z, c}; std::sort(kid[t][p], kid[t][p] + 16, [](const Kid& a, const Kid& b) { return a.p > b.p; }); done[t][p] = true;
  }
  // 路徑機率的校準（tau=1.5 時對實際接受率擬合）
  static float calib(float r) { return std::min(1.f, 1.43f * std::pow(r, 1.2f)); }
  static float uncalib(float p) { return std::pow(p / 1.43f, 1.f / 1.2f); }
  // 重複片段每多一個 token 仍命中的機率（依比對長度，實測統計）
  static float follow(int l) { return l < 4 ? .45f : l < 5 ? .57f : l < 6 ? .7f : l < 7 ? .8f : l < 8 ? .87f : l < 12 ? .89f : l < 16 ? .945f : l < 32 ? .965f : l < 64 ? .983f : .993f; }
  // 草稿有兩個來源：drafter（cand/score，可為 null）與重複片段（rep[0..nrep)，比對長度 rl）。同一個節點取較高的機率。
  // 節點數上限 maxn（含根）；cost[i]：總 token 數在 16i+1..16(i+1) 時一次前向的時間，用來挑期望吞吐最高的大小
  void build(Tree& tr, int root, const int* cand, const float* score, int64_t pos0, const Sampling& sp, float tau, int maxn, const float* cost, float overhead, const int* rep = nullptr, int nrep = 0, int rl = 0) {
    struct It { float p, raw; int parent, t, pc, r; bool operator<(const It& o) const { return p < o.p; } }; memset(done, 0, sizeof done); std::priority_queue<It> q; tr.nd.clear(); tr.add(root, -1, 1.f); std::vector<uint8_t> ex(1, 0);
    auto push = [&](int parent, int t, int pc, int r) { if (!cand || t >= 15 || r >= 16) return; if (!done[t][pc]) row(cand, score, t, pc, pos0 + t + 1, sp, tau); const float raw = tr.nd[parent].raw * kid[t][pc][r].p; q.push({std::min(tr.nd[parent].p, calib(raw)), raw, parent, t, pc, r}); };
    auto pushrep = [&](int parent, int k) { if (k < nrep) { const float p = tr.nd[parent].p * follow(rl + k); q.push({p, uncalib(p), parent, k, -1, 0}); } };
    push(0, 0, 0, 0); ex[0] = 1; pushrep(0, 0); double sum = 1, best = 0; int bn = 1; if (cost) best = 1 / (cost[0] + overhead);
    while ((int)tr.nd.size() < maxn && !q.empty()) { const It x = q.top(); q.pop(); if (x.p < 1e-4f && !chain) break; const bool rp = x.pc < 0; int c = rp ? -1 : kid[x.t][x.pc][x.r].c; const int tok = rp ? rep[x.t] : cand[x.t * 16 + c]; int i = tr.find(x.parent, tok); const bool isnew = i < 0;
      if (isnew) { i = tr.add(tok, x.parent, x.p, x.raw); ex.push_back(0); sum += x.p; } else if (x.p > tr.nd[i].p) { sum += x.p - tr.nd[i].p; tr.nd[i].p = x.p; }
      const int d = tr.nd[i].depth; if (rp && cand && d <= 15) for (int k = 0; k < 16; k++) if (cand[(d - 1) * 16 + k] == tok) { c = k; break; }
      if (c >= 0 && !ex[i]) { ex[i] = 1; push(i, d, c, 0); } if (rp) pushrep(i, x.t + 1); else if (!chain) push(x.parent, x.t, x.pc, x.r + 1);
      if (cost && isnew) { const int n = tr.nd.size(); const double r = sum / (cost[(n - 1) / 16] + overhead); if (r > best) best = r, bn = n; } }
    if (cost && bn < (int)tr.nd.size()) { Tree t2; for (int i = 0; i < bn; i++) t2.add(tr.nd[i].tok, tr.nd[i].parent, tr.nd[i].p, tr.nd[i].raw); tr = std::move(t2); }
  }
};
