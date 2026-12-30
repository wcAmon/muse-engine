// Muse 的 tokenizer：正規表示式切詞（手寫比對，行為等同原本會回溯的正規表示式）+ byte-level BPE
#pragma once
#include "json.h"
#include "unicode_tab.h"
#include <string_view>
#include <unordered_map>
#include <queue>
#include <memory>
#include <mutex>
#include <fstream>
#include <sstream>

struct Tokenizer {
  std::vector<std::string> bytes_of;                        // id -> 原始位元組（特殊 token 為其文字）
  std::unordered_map<std::string, int> special; std::vector<uint8_t> is_special;
  static constexpr int NSPECIAL0 = 200000;

  void load(const std::string& path) {
    std::ifstream f(path, std::ios::binary); if (!f) throw std::runtime_error("無法開啟 " + path); std::stringstream ss; ss << f.rdbuf(); Json j = Json::parse(ss.str()); const Json& m = j["model"]; const Json& v = m["vocab"];
    // GPT-2 的位元組 <-> Unicode 對應
    std::vector<int> inv(512, -1); { int n = 0; for (int b = 0; b < 256; b++) { const bool pr = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255); inv[pr ? b : 256 + n++] = b; } }
    auto raw = [&](const std::string& s) { std::string r; for (size_t i = 0; i < s.size();) { uint32_t c; i += dec(s.data() + i, s.size() - i, c); if (c >= 512 || inv[c] < 0) throw std::runtime_error("vocab 含非 byte-level 字元"); r += (char)inv[c]; } return r; };
    size_t mx = 0; for (auto& [k, x] : v.o) mx = std::max<size_t>(mx, x.i64()); for (auto& x : j["added_tokens"].a) mx = std::max<size_t>(mx, x["id"].i64()); bytes_of.resize(mx + 1); is_special.assign(mx + 1, 0); vocab.reserve(v.o.size() * 2); std::unordered_map<std::string, int> byname; byname.reserve(v.o.size() * 2);
    for (auto& [k, x] : v.o) { const int id = x.i64(); bytes_of[id] = raw(k); vocab.emplace(bytes_of[id], id); byname.emplace(k, id); }
    for (auto& x : j["added_tokens"].a) { const int id = x["id"].i64(); bytes_of[id] = x["content"].str(); special[bytes_of[id]] = id; is_special[id] = 1; }
    for (int b = 0; b < 256; b++) { auto it = vocab.find(std::string(1, (char)b)); byte_id[b] = it == vocab.end() ? -1 : it->second; if (byte_id[b] < 0) throw std::runtime_error("vocab 缺少單一位元組"); }
    size_t cap = 1; while (cap < m["merges"].size() * 2) cap <<= 1; mg.assign(cap, {}); mask = cap - 1; int rank = 0;
    for (auto& e : m["merges"].a) { std::string a, b; if (e.is_arr()) { a = e[(size_t)0].str(); b = e[(size_t)1].str(); } else { const auto& s = e.str(); const size_t q = s.find(' '); a = s.substr(0, q); b = s.substr(q + 1); } const auto ia = byname.find(a), ib = byname.find(b), ic = byname.find(a + b); if (ia == byname.end() || ib == byname.end() || ic == byname.end()) throw std::runtime_error("merges 指到不存在的 token"); add(ia->second, ib->second, rank++, ic->second); }
    cls_.assign(0x110000, 0); const size_t n = sizeof UNI_TAB / 4; for (size_t i = 0; i < n; i++) { const uint32_t a = UNI_TAB[i] >> 3, b = i + 1 < n ? UNI_TAB[i + 1] >> 3 : 0x110000; memset(&cls_[a], UNI_TAB[i] & 7, b - a); }
  }
  // 不含特殊 token 的純文字
  void encode(std::string_view s, std::vector<int>& out) const { for (size_t i = 0; i < s.size();) { const size_t n = match(s, i); piece(s.substr(i, n), out); i += n; } }
  // 長段落的切分結果依內容快取：續接長對話時歷史訊息每次都一樣（12 萬 token 約省 12 ms）。以完整內容當鍵，不會認錯；分兩代，新的一代滿了就丟掉舊的
  void encode_cached(std::string_view s, std::vector<int>& out) const {
    if (s.size() < 512) return encode(s, out); std::string k(s); std::shared_ptr<const std::vector<int>> v; bool fresh = false;
    { std::lock_guard<std::mutex> g(seg.mu); if (auto a = seg.gen[0].find(k); a != seg.gen[0].end()) v = a->second, fresh = true; else if (auto b = seg.gen[1].find(k); b != seg.gen[1].end()) v = b->second; }
    if (!v) { auto n = std::make_shared<std::vector<int>>(); encode(s, *n); v = std::move(n); }
    if (!fresh) { std::lock_guard<std::mutex> g(seg.mu); if (seg.gen[0].emplace(std::move(k), v).second && (seg.bytes += s.size() + v->size() * 4) > (32u << 20)) { seg.gen[1] = std::move(seg.gen[0]); seg.gen[0].clear(); seg.bytes = 0; } }
    out.insert(out.end(), v->begin(), v->end());
  }
  // 文字中的特殊 token 會被辨識
  void encode_special(std::string_view s, std::vector<int>& out) const {
    size_t a = 0, i = 0; while ((i = s.find("<|", i)) != std::string_view::npos) { const size_t e = s.find("|>", i + 2); if (e == std::string_view::npos) break; auto it = special.find(std::string(s.substr(i, e + 2 - i))); if (it == special.end()) { i += 2; continue; } if (i > a) encode_cached(s.substr(a, i - a), out); out.push_back(it->second); a = i = e + 2; }
    if (a < s.size()) encode_cached(s.substr(a), out);
  }
  const std::string& decode(int id) const { static const std::string e; return id >= 0 && id < (int)bytes_of.size() ? bytes_of[id] : e; }

  static size_t dec(const char* p, size_t n, uint32_t& c) {  // 不合法的位元組當成單獨一個 U+FFFD
    const unsigned char* u = (const unsigned char*)p; const unsigned a = u[0]; auto ok = [&](size_t i) { return i < n && (u[i] & 0xC0) == 0x80; }; if (a < 0x80) { c = a; return 1; }
    if (a >= 0xC2 && a < 0xE0 && ok(1)) { c = (a & 31) << 6 | (u[1] & 63); return 2; } if (a >= 0xE0 && a < 0xF0 && ok(1) && ok(2)) { c = (a & 15) << 12 | (u[1] & 63) << 6 | (u[2] & 63); if (c >= 0x800 && (c < 0xD800 || c > 0xDFFF)) return 3; }
    if (a >= 0xF0 && a < 0xF5 && ok(1) && ok(2) && ok(3)) { c = (a & 7) << 18 | (u[1] & 63) << 12 | (u[2] & 63) << 6 | (u[3] & 63); if (c >= 0x10000 && c < 0x110000) return 4; } c = 0xFFFD; return 1;
  }
 private:
  struct SegCache { std::mutex mu; std::unordered_map<std::string, std::shared_ptr<const std::vector<int>>> gen[2]; size_t bytes = 0; }; mutable SegCache seg;
  struct M { uint64_t k = ~0ull; int rank = 0, id = 0; }; std::vector<M> mg; uint64_t mask = 0; std::unordered_map<std::string, int> vocab; int byte_id[256]; std::vector<uint8_t> cls_;
  enum { OT = 0, NL_ = 1, WS = 2, UP = 3, LO = 4, LX = 5, MK = 6, NU = 7 };
  static uint64_t hs(uint64_t k) { k *= 0x9e3779b97f4a7c15ull; return k ^ (k >> 29); }
  void add(int a, int b, int r, int id) { const uint64_t k = (uint64_t)a << 32 | (uint32_t)b; for (uint64_t i = hs(k) & mask;; i = (i + 1) & mask) { if (mg[i].k == k) return; if (mg[i].k == ~0ull) { mg[i] = {k, r, id}; return; } } }
  const M* get(int a, int b) const { const uint64_t k = (uint64_t)a << 32 | (uint32_t)b; for (uint64_t i = hs(k) & mask;; i = (i + 1) & mask) { if (mg[i].k == k) return &mg[i]; if (mg[i].k == ~0ull) return nullptr; } }
  static bool isU(int k) { return k == UP || k == LX || k == MK; }  // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
  static bool isW(int k) { return k == LO || k == LX || k == MK; }  // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
  struct Cur { const std::string_view s; const std::vector<uint8_t>& t; int at(size_t i, size_t& n) const { if (i >= s.size()) { n = 0; return -1; } uint32_t c; n = dec(s.data() + i, s.size() - i, c); return t[c]; } };
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)
  static size_t contraction(std::string_view s, size_t i) {
    if (i + 1 >= s.size() || s[i] != '\'') return 0; auto lc = [&](size_t j) { return j < s.size() ? (char)(s[j] >= 'A' && s[j] <= 'Z' ? s[j] + 32 : s[j]) : 0; }; const char a = lc(i + 1), b = lc(i + 2);
    if (a == 's' || a == 't') return 2; if (a == 'r' && b == 'e') return 3; if (a == 'v' && b == 'e') return 3; if (a == 'm') return 2; if (a == 'l' && b == 'l') return 3; if (a == 'd') return 2; if ((unsigned char)s[i + 1] == 0xC5 && i + 2 < s.size() && (unsigned char)s[i + 2] == 0xBF) return 3; return 0;  // ſ 摺疊為 s
  }
  // 從 i 開始比對字母類的兩個分支。回傳結尾（0 = 不符）
  size_t word1(const Cur& c, size_t i) const { size_t p = i, n, last = 0, lastn = 0; int k; while ((k = c.at(p, n)) >= 0 && isU(k)) { if (k != UP) last = p + 1, lastn = n; p += n; } if (k >= 0 && isW(k)) { while ((k = c.at(p, n)) >= 0 && isW(k)) p += n; return p; } return last ? last - 1 + lastn : 0; }
  size_t word2(const Cur& c, size_t i) const { size_t p = i, n; int k; while ((k = c.at(p, n)) >= 0 && isU(k)) p += n; if (p == i) return 0; while ((k = c.at(p, n)) >= 0 && isW(k)) p += n; return p; }
  size_t match(std::string_view s, size_t i) const {
    const Cur c{s, cls_}; size_t n0, n; const int k0 = c.at(i, n0); int k; const bool x = k0 != NL_ && !(k0 >= UP && k0 <= LX) && k0 != NU;  // 可當前綴的字元
    size_t e = 0; if (x) e = word1(c, i + n0); if (!e) e = word1(c, i); if (!e && x) e = word2(c, i + n0); if (!e) e = word2(c, i); if (e) return e + contraction(s, e) - i;
    if (k0 == NU) { size_t p = i + n0; for (int j = 0; j < 2 && c.at(p, n) == NU; j++) p += n; return p - i; }
    { size_t p = i + (s[i] == ' ' ? 1 : 0), q = p; while ((k = c.at(q, n)) >= 0 && (k == OT || k == MK)) q += n; if (q > p) { while (q < s.size() && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++; return q - i; } }
    size_t p = i, lastnl = 0, prev = i; while ((k = c.at(p, n)) == NL_ || k == WS) { if (k == NL_) lastnl = p + n; prev = p; p += n; } if (lastnl) return lastnl - i; if (p >= s.size()) return p - i; return prev > i ? prev - i : p - i;
  }
  void piece(std::string_view w, std::vector<int>& out) const {
    auto it = vocab.find(std::string(w)); if (it != vocab.end()) { out.push_back(it->second); return; } const int n = (int)w.size(); struct Sy { int id, prev, next; }; std::vector<Sy> y(n); for (int i = 0; i < n; i++) y[i] = {byte_id[(unsigned char)w[i]], i - 1, i + 1 < n ? i + 1 : -1};
    struct Q { int rank, pos, a, b, id; bool operator<(const Q& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; } }; std::priority_queue<Q> q; auto push = [&](int i) { if (i < 0 || y[i].next < 0) return; const int a = y[i].id, b = y[y[i].next].id; if (const M* m = get(a, b)) q.push({m->rank, i, a, b, m->id}); };
    for (int i = 0; i + 1 < n; i++) push(i); while (!q.empty()) { const Q t = q.top(); q.pop(); if (y[t.pos].id != t.a || y[t.pos].next < 0) continue; const int r = y[t.pos].next; if (y[r].id != t.b) continue; y[t.pos].id = t.id; y[t.pos].next = y[r].next; if (y[r].next >= 0) y[y[r].next].prev = t.pos; y[r].id = -1; push(y[t.pos].prev); push(t.pos); }
    for (int i = 0; i >= 0; i = y[i].next) out.push_back(y[i].id);
  }
};
