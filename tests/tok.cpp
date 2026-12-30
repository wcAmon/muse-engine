// 把文字檔包成一則使用者訊息並轉成 token（ref 檔格式：第一行個數、第二行 id），供精度測試用。用法：tok <tokenizer.json> <文字檔> <輸出檔> [最多 token 數]
#include "../src/tokenizer.h"
#include <fstream>
#include <sstream>
int main(int ac, char** av) {
  if (ac < 4) { fprintf(stderr, "用法：tok <tokenizer.json> <文字檔> <輸出檔> [最多 token 數]\n"); return 2; }
  Tokenizer tk; tk.load(av[1]); std::ifstream in(av[2]); std::stringstream ss; ss << in.rdbuf(); const std::string text = "Explain this file:\n\n" + ss.str();
  std::vector<int> t = {200000, 200022}; tk.encode("user", t); t.push_back(200023); tk.encode(text, t); const size_t cap = ac > 4 ? atoi(av[4]) : 3500; if (t.size() > cap) t.resize(cap);
  FILE* f = fopen(av[3], "w"); fprintf(f, "%zu\n", t.size()); for (size_t i = 0; i < t.size(); i++) fprintf(f, "%d%c", t[i], i + 1 < t.size() ? ' ' : '\n'); fclose(f); printf("%s：%zu token\n", av[3], t.size());
}
