// 每行 {"messages","tools","effort","date","text"}：比對模板輸出；第二個檔案：解析器案例
#include "../src/chat.h"
#include <iostream>
int main(int argc, char** argv) {
  Tokenizer tk; if (argc > 2) tk.load(argv[2]);  // 給 tokenizer.json 時連 token 也比對
  std::ifstream f(argv[1]); std::string l; int n = 0, bad = 0;
  while (std::getline(f, l)) {
    Json j = Json::parse(l); ChatOpts o; o.effort = j["effort"].str_or("xhigh"); o.date = j["date"].str(); o.gen_prompt = j["gen"].boolean(true); if (j["schema"].is_obj()) o.schema = &j["schema"];
    std::string r; try { r = ChatRenderer{j["messages"], j["tools"], o, {}}.render().text; } catch (const ChatError& e) { r = std::string("ERR ") + e.what(); }
    const std::string& w = j["text"].str(); n++;
    if (argc > 2) { if (r.rfind("ERR", 0) == 0) continue; std::vector<int> o; tk.encode_special(r, o); const auto& q = j["ids"].a; bool ok = o.size() == q.size(); size_t i = 0; for (; ok && i < o.size(); i++) ok = o[i] == q[i].i64(); if (!ok && bad++ < 5) { std::cout << "第 " << n << " 筆 token 不同：" << o.size() << " 對 " << q.size() << "\n"; } continue; }
    if (r != w && !(r.rfind("ERR", 0) == 0 && w.rfind("ERR", 0) == 0)) { size_t i = 0; while (i < r.size() && i < w.size() && r[i] == w[i]) i++; if (bad++ < 5) std::cout << "第 " << n << " 筆不同，位置 " << i << "\n  ours: " << Json(r.substr(i > 40 ? i - 40 : 0, 160)).dump() << "\n  ref : " << Json(w.substr(i > 40 ? i - 40 : 0, 160)).dump() << "\n"; }
  }
  std::cout << n << " 筆，" << bad << " 筆不符\n"; return bad != 0;
}
