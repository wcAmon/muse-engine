// 對話切換的耗時：依序送入互不相同的短提示（只共用系統提示），量每次取得 slot 與首字的時間。用法：bench_slot <token 檔> [對話數]；LONG=<n> NEW=<m>：改量 n 個 token 的對話續接 m 個的耗時與各 kernel 的時間
#include "../src/engine.h"
#include "../src/prof.h"
#include <fstream>
int main(int argc, char** argv) {
  std::ifstream in(argv[1]); std::vector<int> t; int x; while (in >> x) t.push_back(x); const int K = argc > 2 ? atoi(argv[2]) : 14; Engine e; SlotStore st{e}; const std::string M = "models/muse-glimmer-1.5-30b-nvfp4-"; e.load(M + "uncensored", M + "assistant"); st.warm(); Sampling sp; int o[128];
  if (const char* lg = getenv("LONG")) { const int N = atoi(lg), M = getenv("NEW") ? atoi(getenv("NEW")) : 2250; if ((int)t.size() < N + M) DIE("token 檔不夠長"); Slot* a = nullptr; int64_t r = 0; std::vector<int> p(t.begin(), t.begin() + N); a = st.acquire(p, r); double w = now_ms(); e.prefill(*a, p.data(), N); printf("首次 %d token：%.0f ms（%.0f tok/s）\n", N, now_ms() - w, N / (now_ms() - w) * 1e3);
    for (int k = 0; k < 4; k++) { a->rewind(N); w = now_ms(); printf("續接 %d：", M); for (int64_t i = 0; i < M;) { const double c = now_ms(); const int n = e.next_chunk(M - i); e.prefill_chunk(*a, t.data() + N + i, n, i + n == M); i += n; printf("%d 個 %.1f ms  ", n, now_ms() - c); } printf("共 %.1f ms\n", now_ms() - w); }
    prof_enable(true); prof_reset(); a->rewind(N); e.prefill(*a, t.data() + N, M); CK(cudaDeviceSynchronize()); prof_print(); return 0; }
  for (int k = 0; k < K; k++) { const int len = getenv("LEN") ? atoi(getenv("LEN")) : k % 3 == 2 ? 1700 : 170; std::vector<int> p(t.begin(), t.begin() + 149); p.insert(p.end(), t.begin() + 2000 + k * 311, t.begin() + 2000 + k * 311 + len - 149); int64_t reuse = 0; const int ns = st.slots.size(); st.warm(); const int sp0 = st.spare.size();
    const double a = now_ms(); Slot* s = st.acquire(p, reuse); const double b = now_ms(); if (!s || !s->reserve_tokens(p.size() + 1024)) DIE("記憶體不足"); const double c = now_ms(); e.prefill(*s, p.data() + reuse, p.size() - reuse); const double d = now_ms(); s->prompt_end = p.size();
    int last = pick(e.h_val, e.h_idx, TOPN, s->n(), sp, nullptr, nullptr); for (int m = 0; m < 100;) { const int n = e.step(*s, last, sp, nullptr, o, 16); last = o[n - 1]; m += n; } st.release(s);
    printf("%2d：prompt %4zu，沿用 %4ld，slot %d→%zu（備用 %d）：acquire %6.2f，reserve %5.2f，prefill %6.2f ms\n", k, p.size(), (long)reuse, ns, st.slots.size(), sp0, b - a, c - b, d - c); }
  printf("快取共 %.1f GB\n", st.bytes() / 1e9);
}
