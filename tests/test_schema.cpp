// 每行 {"schema","text","valid"}：逐位元組餵入，判斷是否接受；同時確認每個前綴都仍可走
#include "../src/jsonschema.h"
#include <fstream>
#include <iostream>
int main(int argc, char** argv) {
  std::ifstream f(argv[1]); std::string l; int n = 0, bad = 0;
  while (std::getline(f, l)) {
    Json j = Json::parse(l); Schema s; bool ok = false; std::string err; try { const int r = s.compile(j["schema"]); JsonMatcher m; m.start(s, r); const std::string& t = j["text"].str(); size_t i = 0; for (; i < t.size(); i++) { const std::string c(1, t[i]); if (!m.ok(c)) break; m.accept(c); } ok = i == t.size() && m.done(); } catch (const std::exception& e) { err = e.what(); }
    n++; if (ok != j["valid"].b && bad++ < 10) std::cout << "預期 " << j["valid"].b << "，得到 " << ok << " " << err << "\n  schema " << j["schema"].dump().substr(0, 400) << "\n  text   " << j["text"].dump().substr(0, 300) << "\n";
  }
  std::cout << n << " 筆，" << bad << " 筆不符\n"; return bad != 0;
}
