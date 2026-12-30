// 產生參考輸出並存下每個位置的 drafter 候選與分數，供離線調整建樹策略。用法：dump_draft <輸出> <n> <溫度> <prompt 檔...>
#include "../src/engine.h"
#include <fstream>
int main(int argc, char** argv) {
  FILE* fo = fopen(argv[1], "wb"); const int N = atoi(argv[2]); Sampling sp; sp.temperature = atof(argv[3]); sp.top_p = 0.95f; sp.top_k = 64; sp.seed = 7; Engine e; const std::string M = "models/"; e.load(M + "muse-glimmer-1.5-30b-nvfp4-uncensored", M + "muse-glimmer-1.5-30b-nvfp4-assistant");
  for (int a = 4; a < argc; a++) {
    std::ifstream in(argv[a]); std::vector<int> t; int x; while (in >> x) t.push_back(x); const int P = t.size(); int buf[128]; { Slot sl; e.prefill(sl, t.data(), P); t.push_back(pick(e.h_val, e.h_idx, TOPN, P, sp, nullptr)); while ((int)t.size() < P + N) { const int k = e.step(sl, t.back(), sp, nullptr, buf, 128); bool end = false; for (int i = 0; i < k && !end; i++) { t.push_back(buf[i]); end = buf[i] == TOK_EOT || buf[i] == TOK_EOS; } if (end) break; } }
    // 逐位置重跑 drafter：context 到 q-1，anchor 為 t[q]
    Slot s2; e.prefill(s2, t.data(), P); const int E = t.size(); std::vector<int> hdr{P, E}; std::vector<std::vector<float>> sc; std::vector<std::vector<int>> cd;
    // 目標特徵：分塊前向後逐 token 餵給 drafter
    for (int L = P; L < E - 1; L += 128) { const int T = std::min(128, E - 1 - L); s2.reserve_tokens(L + T + 64); for (int i = 0; i < T; i++) e.h_tok[i] = t[L + i], e.h_depth[i] = i; e.f.st.off(); forward(e.m, e.f, s2.kv, Batch{e.h_tok, e.h_depth, nullptr, T, L, nullptr, 0}, e.s); CK(cudaStreamSynchronize(e.s));
      for (int i = 0; i < T; i++) { const int q = L + i; draft_block(e.m, e.d, e.df, e.f, t[q], q, std::max<int64_t>(s2.dlo, 0), s2.dkv, e.s); CK(cudaMemcpyAsync(e.h_score, e.df.score, 15 * 256 * 4, cudaMemcpyDefault, e.s)); CK(cudaMemcpyAsync(e.h_cand, e.df.cand, 15 * 16 * 4, cudaMemcpyDefault, e.s)); CK(cudaStreamSynchronize(e.s)); sc.emplace_back(e.h_score, e.h_score + 15 * 256); cd.emplace_back(e.h_cand, e.h_cand + 15 * 16); e.h_src[0] = i; draft_ctx(e.d, e.df, e.f, e.h_src, 1, q, s2.dkv, e.s); CK(cudaStreamSynchronize(e.s)); s2.dn = q + 1; } }
    fwrite(hdr.data(), 4, 2, fo); fwrite(t.data(), 4, E, fo); for (size_t i = 0; i < sc.size(); i++) { fwrite(cd[i].data(), 4, 240, fo); fwrite(sc[i].data(), 4, 3840, fo); } printf("%s：%d + %d token\n", argv[a], P, E - P); fflush(stdout);
  }
  fclose(fo);
}
