// 讀 JSONL：{"text":..., "ids":[...]}，逐筆比對；之後量速度
#include "../src/tokenizer.h"
#include <chrono>
#include <iostream>
int main(int argc, char** argv) {
  auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; Tokenizer t; double a = now(); t.load(argv[1]); printf("載入 %.0f ms\n", now() - a); std::ifstream f(argv[2]); std::string l, all; int n = 0, bad = 0;
  while (std::getline(f, l)) { Json j = Json::parse(l); std::vector<int> o; const std::string& s = j["text"].str(); t.encode_special(s, o); all += s; { std::vector<int> o2; t.encode_special(s, o2); if (o2 != o) { printf("快取結果不同\n"); bad++; } } const auto& r = j["ids"].a; bool ok = o.size() == r.size(); for (size_t i = 0; ok && i < o.size(); i++) ok = o[i] == r[i].i64(); std::string back; for (int x : o) back += t.decode(x); if (back != s) { printf("解碼不可逆\n"); bad++; } n++; if (!ok && bad++ < 8) { printf("不符：%s\n  ours", Json(s).dump().substr(0, 200).c_str()); for (int x : o) printf(" %d", x); printf("\n  ref "); for (auto& x : r) printf(" %ld", (long)x.i64()); printf("\n"); } }
  std::vector<int> o; a = now(); t.encode(all, o); printf("%d 筆，%d 筆不符；%zu bytes -> %zu token，%.1f ms\n", n, bad, all.size(), o.size(), now() - a); return bad != 0;
}
