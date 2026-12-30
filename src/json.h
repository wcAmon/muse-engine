// 小型 JSON：保留鍵的順序與數字原文（工具 schema 要原樣進模板）
#pragma once
#include <string>
#include <vector>
#include <utility>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <stdexcept>

struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool b = false; double n = 0; std::string s;               // Num 時 s 保留原文
  std::vector<Json> a; std::vector<std::pair<std::string, Json>> o;

  Json() {}
  Json(bool v) : type(Bool), b(v) {}
  Json(int v) : type(Num), n(v), s(std::to_string(v)) {}
  Json(long v) : type(Num), n((double)v), s(std::to_string(v)) {}
  Json(long long v) : type(Num), n((double)v), s(std::to_string(v)) {}
  Json(unsigned long v) : type(Num), n((double)v), s(std::to_string(v)) {}
  Json(double v) : type(Num), n(v) { char t[40]; if (!std::isfinite(v)) { type = Null; return; } snprintf(t, sizeof t, "%.17g", v); double w = strtod(t, nullptr); for (int p = 1; p < 17; p++) { char u[40]; snprintf(u, sizeof u, "%.*g", p, v); if (strtod(u, nullptr) == w) { strcpy(t, u); break; } } s = t; }
  Json(const char* v) : type(Str), s(v) {}
  Json(std::string v) : type(Str), s(std::move(v)) {}
  static Json arr() { Json j; j.type = Arr; return j; }
  static Json obj() { Json j; j.type = Obj; return j; }

  bool is_null() const { return type == Null; }
  bool is_str() const { return type == Str; }
  bool is_num() const { return type == Num; }
  bool is_arr() const { return type == Arr; }
  bool is_obj() const { return type == Obj; }
  bool is_bool() const { return type == Bool; }
  const Json* find(const char* k) const { if (type == Obj) for (auto& p : o) if (p.first == k) return &p.second; return nullptr; }
  bool has(const char* k) const { auto* p = find(k); return p && p->type != Null; }
  const Json& operator[](const char* k) const { static const Json nul; auto* p = find(k); return p ? *p : nul; }
  const Json& operator[](size_t i) const { static const Json nul; return type == Arr && i < a.size() ? a[i] : nul; }
  Json& set(const std::string& k, Json v) { type = Obj; for (auto& p : o) if (p.first == k) { p.second = std::move(v); return *this; } o.emplace_back(k, std::move(v)); return *this; }
  Json& push(Json v) { type = Arr; a.push_back(std::move(v)); return *this; }
  size_t size() const { return type == Arr ? a.size() : type == Obj ? o.size() : 0; }
  double num(double d = 0) const { return type == Num ? n : d; }
  int64_t i64(int64_t d = 0) const { return type == Num ? (s.find_first_of(".eE") == std::string::npos ? strtoll(s.c_str(), nullptr, 10) : (int64_t)n) : d; }
  bool boolean(bool d = false) const { return type == Bool ? b : d; }
  const std::string& str() const { static const std::string e; return type == Str ? s : e; }
  std::string str_or(const char* d) const { return type == Str ? s : d; }

  // ---- 輸出 ----
  static void quote(std::string& r, const std::string& v, bool ascii = false) {
    r += '"';
    for (size_t i = 0; i < v.size(); i++) { unsigned char c = v[i];
      switch (c) { case '"': r += "\\\""; break; case '\\': r += "\\\\"; break; case '\n': r += "\\n"; break; case '\r': r += "\\r"; break; case '\t': r += "\\t"; break; case '\b': r += "\\b"; break; case '\f': r += "\\f"; break;
        default: if (c < 0x20) { char t[8]; snprintf(t, 8, "\\u%04x", c); r += t; } else r += (char)c; } }
    r += '"'; (void)ascii;
  }
  // sep：項目與鍵值的分隔。Python json.dumps 預設是 ", " 與 ": "
  void dump(std::string& r, const char* item = ",", const char* kv = ":") const {
    switch (type) { case Null: r += "null"; break; case Bool: r += b ? "true" : "false"; break; case Num: r += s; break; case Str: quote(r, s); break;
      case Arr: r += '['; for (size_t i = 0; i < a.size(); i++) { if (i) r += item; a[i].dump(r, item, kv); } r += ']'; break;
      case Obj: r += '{'; for (size_t i = 0; i < o.size(); i++) { if (i) r += item; quote(r, o[i].first); r += kv; o[i].second.dump(r, item, kv); } r += '}'; break; }
  }
  std::string dump() const { std::string r; dump(r); return r; }
  std::string dump_py() const { std::string r; dump(r, ", ", ": "); return r; }

  // ---- 解析 ----
  static Json parse(const char* p, size_t n) { P q{p, p + n, 0}; Json j = q.val(); q.ws(); if (q.p != q.e) q.err("多餘的字元"); return j; }
  static Json parse(const std::string& t) { return parse(t.data(), t.size()); }
 private:
  struct P {
    const char *p, *e; int depth;
    [[noreturn]] void err(const char* m) { throw std::runtime_error(std::string("JSON: ") + m); }
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
    static void utf8(std::string& r, uint32_t c) { if (c < 0x80) r += (char)c; else if (c < 0x800) { r += (char)(0xC0 | c >> 6); r += (char)(0x80 | (c & 63)); } else if (c < 0x10000) { r += (char)(0xE0 | c >> 12); r += (char)(0x80 | ((c >> 6) & 63)); r += (char)(0x80 | (c & 63)); } else { r += (char)(0xF0 | c >> 18); r += (char)(0x80 | ((c >> 12) & 63)); r += (char)(0x80 | ((c >> 6) & 63)); r += (char)(0x80 | (c & 63)); } }
    uint32_t hex4() { if (e - p < 4) err("\\u 不完整"); uint32_t v = 0; for (int i = 0; i < 4; i++) { char c = *p++; v = v * 16 + (c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : (err("\\u 格式錯誤"), 0)); } return v; }
    std::string str() { std::string r; p++;
      for (;;) { const char* q = p; while (q < e && *q != '"' && *q != '\\' && (unsigned char)*q >= 0x20) q++; r.append(p, q - p); p = q; if (p >= e) err("字串沒有結尾");
        if (*p == '"') { p++; return r; } if (*p != '\\') err("字串內有控制字元"); p++; if (p >= e) err("跳脫不完整");
        char c = *p++; switch (c) { case 'n': r += '\n'; break; case 't': r += '\t'; break; case 'r': r += '\r'; break; case 'b': r += '\b'; break; case 'f': r += '\f'; break; case '/': case '\\': case '"': r += c; break;
          case 'u': { uint32_t u = hex4(); if (u >= 0xD800 && u < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') { const char* sv = p; p += 2; uint32_t v = hex4(); if (v >= 0xDC00 && v < 0xE000) u = 0x10000 + ((u - 0xD800) << 10) + (v - 0xDC00); else p = sv; } if (u >= 0xD800 && u < 0xE000) u = 0xFFFD; utf8(r, u); break; }
          default: err("未知的跳脫"); } } }
    Json val() { ws(); if (p >= e) err("提早結束"); if (++depth > 200) err("巢狀太深"); Json j; char c = *p;
      if (c == '{') { p++; j.type = Obj; ws(); if (p < e && *p == '}') p++; else for (;;) { ws(); if (p >= e || *p != '"') err("鍵必須是字串"); std::string k = str(); ws(); if (p >= e || *p++ != ':') err("缺少冒號"); Json v = val(); bool dup = false; if (j.o.size() < 64) for (auto& q : j.o) if (q.first == k) { q.second = std::move(v); dup = true; break; } if (!dup) j.o.emplace_back(std::move(k), std::move(v)); ws(); if (p >= e) err("物件沒有結尾"); if (*p == ',') { p++; continue; } if (*p == '}') { p++; break; } err("物件格式錯誤"); } }
      else if (c == '[') { p++; j.type = Arr; ws(); if (p < e && *p == ']') p++; else for (;;) { j.a.push_back(val()); ws(); if (p >= e) err("陣列沒有結尾"); if (*p == ',') { p++; continue; } if (*p == ']') { p++; break; } err("陣列格式錯誤"); } }
      else if (c == '"') { j.type = Str; j.s = str(); }
      else if (c == 't' && e - p >= 4 && !memcmp(p, "true", 4)) { p += 4; j.type = Bool; j.b = true; }
      else if (c == 'f' && e - p >= 5 && !memcmp(p, "false", 5)) { p += 5; j.type = Bool; j.b = false; }
      else if (c == 'n' && e - p >= 4 && !memcmp(p, "null", 4)) { p += 4; }
      else if (c == '-' || (c >= '0' && c <= '9')) { const char* q = p; if (*p == '-') p++; while (p < e && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) p++; j.type = Num; j.s.assign(q, p - q); char* end; j.n = strtod(j.s.c_str(), &end); if (*end || j.s == "-") err("數字格式錯誤"); }
      else err("無法辨識的值"); depth--; return j; }
  };
};
