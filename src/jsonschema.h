// 依 JSON Schema 限制輸出：逐位元組前進的非決定性自動機。anyOf 等分歧同時保留多個狀態，走不通的就丟掉。
// 支援 type、properties、required、additionalProperties、items、prefixItems、min/maxItems、min/maxLength、enum、const、
// anyOf、oneOf、allOf（只有一個時）、$ref；pattern、format、數值範圍不檢查。
#pragma once
#include "json.h"
#include <algorithm>
#include <map>

struct SchemaNode {
  enum K { ANY, OBJ, ARR, STR, NUM, INT, LIT, ALT } k = ANY;
  std::vector<std::pair<std::string, int>> props; std::vector<bool> req; int extra = 0;  // OBJ：鍵以 JSON 跳脫後的文字存放；extra = -1 表示不允許其他鍵
  std::vector<int> kids; int items = 0; int64_t lo = 0, hi = INT64_MAX;                  // ALT 的分支、ARR 的 prefixItems；陣列或字串長度範圍
  std::vector<std::string> lits;                                                         // LIT：允許的 JSON 文字
};
struct Schema {
  std::vector<SchemaNode> n; std::map<std::string, int> refs; const Json* root = nullptr;
  Schema() { n.emplace_back(); }  // 0 號節點：任意值

  static std::string raw_key(const std::string& k) { std::string r; Json::quote(r, k); return r.substr(1, r.size() - 2); }
  int add(SchemaNode x) { n.push_back(std::move(x)); return (int)n.size() - 1; }
  int lit(std::vector<std::string> v) { SchemaNode x; x.k = SchemaNode::LIT; x.lits = std::move(v); return add(x); }
  int object_any() { SchemaNode x; x.k = SchemaNode::OBJ; return add(x); }
  // 固定值：物件與陣列展開成結構，容許任意空白與鍵的順序
  int fixed(const Json& v) {
    SchemaNode x; if (v.is_obj()) { x.k = SchemaNode::OBJ; x.extra = -1; for (auto& [k, e] : v.o) { x.props.emplace_back(raw_key(k), fixed(e)); x.req.push_back(true); } return add(x); }
    if (v.is_arr()) { x.k = SchemaNode::ARR; for (auto& e : v.a) x.kids.push_back(fixed(e)); x.lo = x.hi = v.a.size(); return add(x); }
    return lit({v.dump()});
  }
  int typed(const std::string& t, const Json& s) {
    SchemaNode x;
    if (t == "object") {
      x.k = SchemaNode::OBJ; const Json* ap = s.find("additionalProperties"); const int me = add(x);
      const int extra = !ap ? (s.has("properties") ? -1 : 0) : ap->is_bool() ? (ap->b ? 0 : -1) : build(*ap);
      std::vector<std::pair<std::string, int>> ps; std::vector<bool> rq;
      for (auto& [k, v] : s["properties"].o) { ps.emplace_back(raw_key(k), build(v)); bool r = false; for (auto& q : s["required"].a) r |= q.str() == k; rq.push_back(r); }
      n[me].props = std::move(ps); n[me].req = std::move(rq); n[me].extra = extra; return me;
    }
    if (t == "array") {
      x.k = SchemaNode::ARR; x.lo = s["minItems"].i64(0); x.hi = s["maxItems"].i64(INT64_MAX); for (auto& p : s["prefixItems"].a) x.kids.push_back(build(p));
      const Json* it = s.find("items"); x.items = it && it->is_obj() ? build(*it) : 0; if (it && it->is_bool() && !it->b) x.hi = std::min<int64_t>(x.hi, x.kids.size()); return add(x);
    }
    if (t == "string") { x.k = SchemaNode::STR; x.lo = s["minLength"].i64(0); x.hi = s["maxLength"].i64(INT64_MAX); return add(x); }
    if (t == "number") { x.k = SchemaNode::NUM; return add(x); }
    if (t == "integer") { x.k = SchemaNode::INT; return add(x); }
    if (t == "boolean") return lit({"true", "false"});
    if (t == "null") return lit({"null"});
    throw std::runtime_error("JSON schema 的 type 不支援：" + t);
  }
  int build(const Json& s) {
    if (n.size() > 20000) throw std::runtime_error("JSON schema 太大");
    if (!s.is_obj()) return 0;
    if (s["$ref"].is_str()) {
      const std::string& r = s["$ref"].s; auto it = refs.find(r); if (it != refs.end()) return it->second;
      const Json* t = r[0] == '#' ? root : nullptr; for (size_t p = 2; t && p <= r.size();) { const size_t q = std::min(r.find('/', p), r.size()); t = t->find(r.substr(p, q - p).c_str()); p = q + 1; }
      if (!t) throw std::runtime_error("JSON schema 找不到 " + r);
      SchemaNode x; x.k = SchemaNode::ALT; const int me = add(x); refs[r] = me; const int k = build(*t); n[me].kids.push_back(k); return me;  // 先登記再展開，允許遞迴
    }
    if (const Json* c = s.find("const")) return fixed(*c);
    if (s["enum"].is_arr()) {
      std::vector<std::string> v; SchemaNode x; x.k = SchemaNode::ALT; for (auto& e : s["enum"].a) if (e.is_obj() || e.is_arr()) x.kids.push_back(fixed(e)); else v.push_back(e.dump());
      if (x.kids.empty()) return lit(v); if (!v.empty()) x.kids.push_back(lit(v)); return add(x);
    }
    for (const char* k : {"anyOf", "oneOf"}) if (s[k].size()) { std::vector<int> v; for (auto& e : s[k].a) v.push_back(build(e)); SchemaNode x; x.k = SchemaNode::ALT; x.kids = v; return add(x); }
    if (s["allOf"].size() == 1) return build(s["allOf"][(size_t)0]);
    const Json& t = s["type"];
    if (t.is_str()) return typed(t.s, s);
    if (t.is_arr()) { std::vector<int> v; for (auto& e : t.a) v.push_back(typed(e.str(), s)); SchemaNode x; x.k = SchemaNode::ALT; x.kids = v; return add(x); }
    if (s.has("properties")) return typed("object", s);
    if (s.has("items")) return typed("array", s);
    return 0;
  }
  int compile(const Json& s) { root = &s; const int r = build(s); root = nullptr; return r; }
};

struct JsonMatcher {
  enum Op : uint8_t { VAL, STRING, LITERAL, NUMBER, OBJECT, ARRAY };
  // a：子狀態；b：計數或位置。OBJECT 的 a：0 剛開始、1 鍵內、2 等冒號、3 值之後、4 逗號之後
  struct F { Op op; uint8_t a = 0; int node = 0; int64_t b = 0; uint64_t used = 0; std::string key; };
  struct State { std::vector<F> st; int ws = 0; };
  const Schema* sc = nullptr; std::vector<State> cur;

  void start(const Schema& s, int root) { sc = &s; cur.assign(1, State{{F{VAL, 0, root}}, 0}); }
  bool done() const { for (auto& s : cur) if (s.st.empty() || (s.st.size() == 1 && s.st[0].op == NUMBER && num_end(s.st[0].a))) return true; return false; }
  static bool num_end(int a) { return a == 1 || a == 2 || a == 4 || a == 7; }
  static bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

  static void feed(const Schema& sc, std::vector<State>& v, const char* p, size_t n) {
    std::vector<State> o; for (size_t i = 0; i < n && !v.empty(); i++) { o.clear(); for (auto& s : v) step(sc, std::move(s), p[i], o, 0); if (o.size() > 64) o.resize(64); std::swap(v, o); }
  }
  bool ok(const std::string& b) const { if (b.empty()) return false; std::vector<State> v = cur; feed(*sc, v, b.data(), b.size()); return !v.empty(); }
  void accept(const std::string& b) { feed(*sc, cur, b.data(), b.size()); }

 private:
  static void begin(const Schema& sc, State s, int node, char c, std::vector<State>& o, int depth) {  // 堆疊頂端的 VAL 已移除，c 是值的第一個字元
    if (depth > 24) return; const SchemaNode& x = sc.n[node]; auto push = [&](F f) { State t = s; t.ws = 0; t.st.push_back(std::move(f)); o.push_back(std::move(t)); };
    switch (x.k) {
      case SchemaNode::ALT: for (int k : x.kids) begin(sc, s, k, c, o, depth + 1); break;
      case SchemaNode::LIT: for (size_t i = 0; i < x.lits.size(); i++) if (x.lits[i][0] == c) { if (x.lits[i].size() == 1) { State t = s; t.ws = 0; o.push_back(std::move(t)); } else push(F{LITERAL, 0, node, (int64_t)i, 1}); } break;
      case SchemaNode::STR: if (c == '"') push(F{STRING, 0, node}); break;
      case SchemaNode::OBJ: if (c == '{') push(F{OBJECT, 0, node}); break;
      case SchemaNode::ARR: if (c == '[') push(F{ARRAY, 0, node}); break;
      case SchemaNode::NUM: case SchemaNode::INT: if (c == '-') push(F{NUMBER, 0, node}); else if (c == '0') push(F{NUMBER, 1, node}); else if (c > '0' && c <= '9') push(F{NUMBER, 2, node}); break;
      case SchemaNode::ANY: {
        static const char* W[3] = {"true", "false", "null"};
        if (c == '"') push(F{STRING, 0, 0}); else if (c == '{') push(F{OBJECT, 0, 0}); else if (c == '[') push(F{ARRAY, 0, 0}); else if (c == '-') push(F{NUMBER, 0, 0}); else if (c == '0') push(F{NUMBER, 1, 0}); else if (c > '0' && c <= '9') push(F{NUMBER, 2, 0});
        else for (int i = 0; i < 3; i++) if (W[i][0] == c) push(F{LITERAL, 1, 0, i, 1});
      }
    }
  }
  // 目前物件還能不能用名稱以 k 開頭（full：恰為 k）的鍵；回傳值的節點，-1 表示不行
  static int key_node(const Schema& sc, const F& f, const std::string& k, bool full) {
    const SchemaNode& x = sc.n[f.node]; bool named = false;
    for (size_t i = 0; i < x.props.size(); i++) { const auto& nm = x.props[i].first; const bool used = i < 64 && (f.used >> i & 1); if (full ? nm == k : nm.compare(0, k.size(), k) == 0) { if (!used) return x.props[i].second; named |= full; } }
    return named ? -1 : x.k == SchemaNode::ANY ? 0 : x.extra;
  }
  static void step(const Schema& sc, State s, char c, std::vector<State>& o, int depth) {
    if (depth > 64) return;
    if (s.st.empty()) { if (is_ws(c) && s.ws < 4) { s.ws++; o.push_back(std::move(s)); } return; }
    F& f = s.st.back(); const SchemaNode& x = sc.n[f.node]; const bool ws = is_ws(c); auto keep = [&] { s.ws = 0; o.push_back(std::move(s)); }; auto space = [&] { if (s.ws < 96) { s.ws++; o.push_back(std::move(s)); } };
    switch (f.op) {
      case VAL: { if (ws) { space(); return; } const int nd = f.node; s.st.pop_back(); begin(sc, std::move(s), nd, c, o, 0); return; }
      case LITERAL: { static const char* W[3] = {"true", "false", "null"}; const char* w = f.a ? W[f.b] : x.lits[f.b].c_str(); if (w[f.used] != c) return; if (!w[++f.used]) s.st.pop_back(); keep(); return; }
      case STRING: {
        if (f.a == 1) { if (c == 'u') f.a = 2; else if (strchr("\"\\/bfnrt", c)) f.a = 0, f.b++; else return; keep(); return; }
        if (f.a >= 2) { if (!isxdigit((unsigned char)c)) return; if (f.a == 5) f.a = 0, f.b++; else f.a++; keep(); return; }
        if (c == '"') { if (x.k == SchemaNode::STR && f.b < x.lo) return; s.st.pop_back(); keep(); return; }
        if ((unsigned char)c < 0x20) return; if (((unsigned char)c & 0xC0) == 0x80) { keep(); return; }
        if (x.k == SchemaNode::STR && f.b >= x.hi) return; if (c == '\\') f.a = 1; else f.b++; keep(); return;
      }
      case NUMBER: {
        const bool d = c >= '0' && c <= '9', in = x.k == SchemaNode::INT; int a = f.a, t = -1;
        if (a == 0) t = c == '0' ? 1 : d ? 2 : -1; else if (a == 1) t = c == '.' && !in ? 3 : (c == 'e' || c == 'E') && !in ? 5 : -1; else if (a == 2) t = d ? 2 : c == '.' && !in ? 3 : (c == 'e' || c == 'E') && !in ? 5 : -1;
        else if (a == 3) t = d ? 4 : -1; else if (a == 4) t = d ? 4 : (c == 'e' || c == 'E') ? 5 : -1; else if (a == 5) t = d ? 7 : (c == '+' || c == '-') ? 6 : -1; else if (a >= 6) t = d ? 7 : -1;
        if (t >= 0) { if (++f.b > 40) return; f.a = t; keep(); return; }
        if (!num_end(a)) return; s.st.pop_back(); s.ws = 0; step(sc, std::move(s), c, o, depth + 1); return;  // 數字到此結束，這個字元交給外層
      }
      case OBJECT: {
        if (f.a == 1) {
          if (c == '"' && !(f.key.size() && f.key.back() == '\\' && f.b)) { const int nd = key_node(sc, f, f.key, true); if (nd < 0) return; for (size_t i = 0; i < x.props.size() && i < 64; i++) if (x.props[i].first == f.key) f.used |= 1ull << i; f.a = 2; f.b = nd; keep(); return; }
          if ((unsigned char)c < 0x20) return; f.b = c == '\\' && !(f.key.size() && f.key.back() == '\\' && f.b); f.key += c; if (key_node(sc, f, f.key, false) < 0) return; keep(); return;  // b：上一個反斜線尚未配對
        }
        if (ws) { space(); return; }
        if (f.a == 2) { if (c != ':') return; const int nd = (int)f.b; f.a = 3; s.st.push_back(F{VAL, 0, nd}); keep(); return; }
        if (c == '"' && (f.a == 0 || f.a == 4)) { f.a = 1; f.key.clear(); f.b = 0; if (key_node(sc, f, "", false) < 0) return; keep(); return; }
        if (c == ',' && f.a == 3) { f.a = 4; if (key_node(sc, f, "", false) < 0) return; keep(); return; }
        if (c == '}' && (f.a == 0 || f.a == 3)) { for (size_t i = 0; i < x.props.size() && i < 64; i++) if (x.req[i] && !(f.used >> i & 1)) return; s.st.pop_back(); keep(); return; }
        return;
      }
      case ARRAY: {
        if (ws) { space(); return; }
        if (c == ']' && (f.a == 0 || f.a == 1)) { if (x.k == SchemaNode::ARR && f.b < x.lo) return; s.st.pop_back(); keep(); return; }
        if (c == ',' && f.a == 1) { if (x.k == SchemaNode::ARR && f.b >= x.hi) return; f.a = 2; keep(); return; }
        if (f.a == 0 || f.a == 2) { if (x.k == SchemaNode::ARR && f.b >= x.hi) return; const int nd = x.k == SchemaNode::ARR ? (f.b < (int64_t)x.kids.size() ? x.kids[f.b] : x.items) : 0; f.b++; f.a = 1; s.ws = 0; begin(sc, std::move(s), nd, c, o, 0); }
        return;
      }
    }
  }
};
