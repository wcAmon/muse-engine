// 對話模板（與 chat_template.jinja 逐字相同）以及模型輸出的解析（推理／內容／工具呼叫）
#pragma once
#include "json.h"
#include "tokenizer.h"
#include <atomic>
#include <chrono>
#include <ctime>
#include <map>
#include <set>

struct ChatError : std::runtime_error { using std::runtime_error::runtime_error; };

// ---------------------------------------------------------------- 字串工具
inline std::string replace_all(std::string s, std::string_view a, std::string_view b) {
  size_t i = s.find(a);
  if (i == std::string::npos) return s;
  std::string r;
  r.reserve(s.size() + 64);
  size_t p = 0;
  for (; i != std::string::npos; i = s.find(a, p)) { r.append(s, p, i - p); r += b; p = i + a.size(); }
  r.append(s, p, std::string::npos);
  return r;
}
// 讓使用者文字裡的控制序列失效
inline std::string esc(const std::string& s) {
  if (s.find('<') == std::string::npos) return s;
  return replace_all(replace_all(replace_all(s, "<|", "< |"), "<image>", "< image>"), "<video>", "< video>");
}
inline std::string esc_header(const std::string& s) { return replace_all(replace_all(esc(s), "\r", " "), "\n", " "); }
inline std::string esc_attr(const std::string& s) {
  return replace_all(replace_all(replace_all(replace_all(replace_all(esc_header(s), "&", "&amp;"), "\"", "&quot;"), "'", "&#39;"), "<", "&lt;"), ">", "&gt;");
}
// Python 的 repr(float)
inline std::string py_float(double v) {
  if (v != v) return "NaN";
  if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
  char b[48];
  for (int p = 0; p < 17; p++) { snprintf(b, sizeof b, "%.*e", p, v); if (strtod(b, nullptr) == v) break; }
  std::string s = b, sign, dig;
  if (s[0] == '-') { sign = "-"; s.erase(0, 1); }
  const size_t e = s.find('e');
  const int x = atoi(s.c_str() + e + 1);
  for (size_t i = 0; i < e; i++) if (s[i] != '.') dig += s[i];
  while (dig.size() > 1 && dig.back() == '0') dig.pop_back();
  const int n = (int)dig.size();
  if (x < -4 || x >= 16) {
    snprintf(b, sizeof b, "e%c%02d", x < 0 ? '-' : '+', abs(x));
    return sign + dig[0] + (n > 1 ? "." + dig.substr(1) : "") + b;
  }
  if (x < 0) return sign + "0." + std::string(-x - 1, '0') + dig;
  if (n <= x + 1) return sign + dig + std::string(x + 1 - n, '0') + ".0";
  return sign + dig.substr(0, x + 1) + "." + dig.substr(x + 1);
}
inline std::string py_num(const Json& j) {
  if (j.s.find_first_of(".eE") != std::string::npos) return py_float(j.n);
  return j.s == "-0" ? "0" : j.s;
}
// json.dumps(x, ensure_ascii=False)
inline void tojson(const Json& j, std::string& r) {
  switch (j.type) {
    case Json::Num: r += py_num(j); break;
    case Json::Arr:
      r += '[';
      for (size_t i = 0; i < j.a.size(); i++) { if (i) r += ", "; tojson(j.a[i], r); }
      r += ']';
      break;
    case Json::Obj:
      r += '{';
      for (size_t i = 0; i < j.o.size(); i++) { if (i) r += ", "; Json::quote(r, j.o[i].first); r += ": "; tojson(j.o[i].second, r); }
      r += '}';
      break;
    default: j.dump(r);
  }
}
inline std::string tojson(const Json& j) { std::string r; tojson(j, r); return r; }
inline std::string qstr(const std::string& s) { std::string r; Json::quote(r, s); return r; }
inline std::string trim(const std::string& s) {
  const char* ws = " \t\n\r\f\v";
  const size_t a = s.find_first_not_of(ws);
  return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(ws) - a + 1);
}
inline std::string lower(std::string s) { for (char& c : s) if (c >= 'A' && c <= 'Z') c += 32; return s; }

// ---------------------------------------------------------------- 套模板
struct ChatOpts {
  std::string effort = "xhigh", date, cutoff = "2026-02-28";
  bool gen_prompt = true;
  const Json* schema = nullptr;  // response_format 的 json_schema
};
struct Rendered { std::string text; std::vector<const std::string*> images; };  // images：依出現順序的 image_url

struct ChatRenderer {
  const Json& msgs; const Json& tools; const ChatOpts& opt; Rendered out;

  static const Json& fn_of(const Json& tool) { const Json* f = tool.find("function"); return f ? *f : tool; }

  std::string content(const Json& c) {
    if (c.is_str()) return esc(c.s);
    std::string r;
    if (!c.is_arr()) { if (!c.is_null()) throw ChatError("content 必須是字串或陣列"); return r; }
    for (const Json& p : c.a) {
      if (p.is_str()) { r += esc(p.s); continue; }
      const std::string& t = p["type"].str();
      if (t == "image_url" || t == "input_image" || t == "image") {
        const Json& u = p.has("image_url") ? p["image_url"] : p["image"];
        const std::string& s = u.is_obj() ? u["url"].str() : u.str();
        if (s.empty()) throw ChatError("image_url 沒有內容");
        out.images.push_back(&s);
        r += "<|patch|>";
      } else if (t == "text" || t == "input_text" || t == "output_text") r += esc(p["text"].str());
      else if (t == "refusal") r += esc(p["refusal"].str());
      else throw ChatError("不支援的 content part：" + (t.empty() ? std::string("(缺少 type)") : t));
    }
    return r;
  }
  // 工具結果的純文字片段以換行相接（與 vLLM 的正規化一致）
  std::string tool_content(const Json& c) {
    if (!c.is_arr()) return content(c);
    std::string r;
    for (const Json& p : c.a) if (!p.is_str() && p["type"].str() != "text") return content(c);
    for (size_t i = 0; i < c.a.size(); i++) { if (i) r += "\n"; r += c.a[i].is_str() ? c.a[i].s : c.a[i]["text"].str(); }
    return esc(r);
  }
  static std::string fn_line(const std::string& name, const Json& fn) {
    const std::string desc = fn["description"].str();
    if (fn["defer_loading"].boolean())
      return "\n{\"name\": " + esc(qstr(name)) + ", \"description\": " + esc(qstr(desc + " [deferred: use tool_search to load full schema]")) + ", \"defer_loading\": true}";
    const Json& p = fn["parameters"];
    std::string ps;
    if (!p.is_obj() || p.o.empty()) ps = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    else { ps = tojson(p); if (!p.find("additionalProperties")) { ps.pop_back(); ps += ", \"additionalProperties\": false}"; } }
    return "\n{\"name\": " + esc(qstr(name)) + ", \"description\": " + esc(qstr(desc)) + ", \"parameters\": " + esc(ps) + "}";
  }
  std::string tool_defs() {
    std::string r =
      "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
      "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
      "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
      "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
      "Here are the functions available in JSONSchema format:\n"
      "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
    for (const Json& t : tools.a) {
      const Json& f = fn_of(t);
      if (t.has("type") && t["type"].str() != "function") throw ChatError("只支援 function 類型的工具");
      if (f["name"].str().empty()) throw ChatError("工具缺少 name");
      r += fn_line(f["name"].s, f);
    }
    r += "\n\n"
      "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
      "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
      "to=example_tool_name_1.example_function_name_1\n\n"
      "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
      "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>\n\n"
      "to=example_tool_name_2.example_function_name_2\n\n"
      "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
      "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
      "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>\n\n"
      "Tool Use Constraints:\n"
      "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return r;
  }
  std::string recipients() {
    std::string r = "Use the appropriate recipient for each message:\n\n"
      "- \"self\": private reasoning and tool planning.\n"
      "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    std::string list = "\"self\", \"commentary\"";
    if (tools.size()) { r += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"; list += ", \"" + esc_header("[func_name] (e.g., " + fn_of(tools.a[0])["name"].str() + ")") + "\""; }
    r += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    return r + "\n# Valid recipients: " + list + ", \"user\".";
  }
  std::string atem(const Json& fn) {
    // arguments 是 JSON 字串或物件；壞掉或不是物件時視為 {}，讓對話能繼續
    const Json& a = fn["arguments"]; Json args = Json::obj();
    if (a.is_obj()) args = a;
    else if (a.is_str() && !a.s.empty()) { try { Json p = Json::parse(a.s); if (p.is_obj()) args = std::move(p); } catch (const std::exception&) {} }
    std::string r = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(fn["name"].str()) + "\">\n";
    for (auto& [k, v] : args.o) {
      r += "<atem:parameter name=\"" + esc_attr(k) + "\">";
      if (v.is_bool()) r += v.b ? "true" : "false";
      else if (v.is_null()) r += "null";
      else if (v.is_str()) r += esc(v.s);
      else r += esc(tojson(v));
      r += "</atem:parameter>\n";
    }
    return r + "</atem:invoke>\n</atem:function_calls>";
  }
  std::string tool_name(const Json& m) {
    if (!m["name"].str().empty()) return m["name"].s;
    const Json& id = m["tool_call_id"]; std::string n = id.str();
    if (!id.is_str()) return n;
    for (const Json& q : msgs.a) for (const Json& tc : q["tool_calls"].a) if (tc["id"].is_str() && tc["id"].s == id.s) n = tc["function"]["name"].str();
    return n;
  }
  Rendered render() {
    static const std::map<std::string, int> EFF = {{"low", 8}, {"medium", 32}, {"high", 256}, {"xhigh", 512}};
    const auto ef = EFF.find(opt.effort);
    if (ef == EFF.end()) throw ChatError("Unsupported reasoning_effort: " + opt.effort + ". Expected one of: low, medium, high, xhigh.");
    if (!msgs.is_arr() || msgs.a.empty()) throw ChatError("messages 不可為空");
    std::string& t = out.text;
    size_t first = 0; std::string ins;
    const std::string& r0 = msgs[(size_t)0]["role"].str();
    if (r0 == "system" || r0 == "developer") {
      ins = content(msgs[(size_t)0]["content"]);
      ins = replace_all(replace_all(replace_all(replace_all(ins, "Reasoning effort", "Reasoning strength"), "Reasoning Effort", "Reasoning Strength"), "reasoning effort", "reasoning strength"), "REASONING EFFORT", "REASONING STRENGTH");
      first = 1;
    }
    t = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: " + opt.cutoff + ".";
    if (!opt.date.empty()) t += "\n\nCurrent date: " + opt.date + ".";
    if (!ins.empty()) t += "\n\n" + ins;
    if (tools.size()) t += "\n\n" + trim(tool_defs());
    if (opt.schema) t += "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: " + esc(tojson(*opt.schema));
    if (lower(ins).find("reasoning strength:") == std::string::npos) t += "\n\nReasoning strength: " + std::to_string(ef->second) + ".";
    t += "\n\n" + trim(recipients()) + "<|eot|>";
    for (size_t i = first; i < msgs.a.size(); i++) {
      const Json& m = msgs.a[i]; const std::string& role = m["role"].str();
      const char* end = i + 1 < msgs.a.size() && msgs.a[i + 1]["role"].str() == role ? "<|eom|>" : "<|eot|>";
      if (role == "system" || role == "developer") t += "<|start|>" + role + "<|message|>" + content(m["content"]) + "<|eot|>";
      else if (role == "user") t += "<|start|>user<|message|>" + content(m["content"]) + "<|eot|>";
      else if (role == "tool") {
        const std::string n = tool_name(m);
        if (n.empty()) throw ChatError("tool message has no name and no matching tool_call_id");
        t += "<|start|>tool " + esc_header(n) + "<|message|><tool_output name=\"" + esc_attr(n) + "\">\n"; t += tool_content(m["content"]); t += "\n</tool_output><|eot|>";
      } else if (role == "assistant") {
        const std::string& reason = m["reasoning_content"].str().empty() ? m["reasoning"].str() : m["reasoning_content"].s;
        if (!reason.empty()) t += "<|start|>assistant to=self<|message|>" + esc(reason) + "<|eom|>";
        std::string body = content(m["content"]);
        if (body.empty() && m["content"].size() == 0 && m["content"].str().empty()) body = esc(m["refusal"].str());
        const auto& tc = m["tool_calls"].a;
        if (!tc.empty()) {
          if (!body.empty()) t += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
          for (size_t k = 0; k < tc.size(); k++) {
            const Json& f = tc[k]["function"];
            if (!f.is_obj() || f["name"].str().empty()) throw ChatError("tool_calls 只支援 function 類型，且必須有 name");
            t += "<|start|>assistant to=" + esc_header(f["name"].s) + "<|message|>" + atem(f) + (k + 1 == tc.size() ? end : "<|eom|>");
          }
        } else if (!body.empty() || reason.empty()) t += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
      } else throw ChatError("不支援的 role：" + role);
    }
    if (opt.gen_prompt) t += "<|start|>assistant";
    return std::move(out);
  }
};
inline std::string today() { char b[16]; time_t t = time(nullptr); tm x; localtime_r(&t, &x); strftime(b, sizeof b, "%Y-%m-%d", &x); return b; }

// ---------------------------------------------------------------- 工具參數型別（依 JSON Schema 決定要不要解碼）
struct ParamTypes {
  using Set = std::set<std::string>;  // 空集合搭配 any = true 表示不限制
  struct T { bool any = true; Set s; };
  struct Tool { std::map<std::string, T> prop; T extra; };
  std::map<std::string, Tool> tools;

  static std::string type_of(const Json& v) {
    switch (v.type) { case Json::Null: return "null"; case Json::Bool: return "boolean"; case Json::Num: return v.s.find_first_of(".eE") == std::string::npos ? "integer" : "number"; case Json::Str: return "string"; case Json::Arr: return "array"; default: return "object"; }
  }
  static T walk(const Json& s, const Json& root, std::map<std::string, T>& refs, int depth = 0) {
    T r; if (!s.is_obj() || depth > 32) return r;
    auto meet = [&](T t) { if (t.any) return; if (t.s.count("number")) t.s.insert("integer"); if (r.any) { r = t; return; } Set x; for (auto& k : r.s) if (t.s.count(k)) x.insert(k); r.s = x; };
    const Json& ty = s["type"];
    if (ty.is_str()) meet({false, {ty.s}});
    else if (ty.is_arr()) { Set x; for (auto& k : ty.a) if (k.is_str()) x.insert(k.s); meet({false, x}); }
    if (const Json* c = s.find("const")) meet({false, {type_of(*c)}});
    if (s["enum"].is_arr()) { Set x; for (auto& k : s["enum"].a) x.insert(type_of(k)); meet({false, x}); }
    if (s["$ref"].is_str()) {
      const std::string& ref = s["$ref"].s;
      if (!refs.count(ref)) {
        refs[ref] = T{}; const Json* n = ref.rfind("#/", 0) == 0 ? &root : nullptr; size_t p = 2;
        while (n && p <= ref.size()) { const size_t q = std::min(ref.find('/', p), ref.size()); n = n->find(replace_all(replace_all(ref.substr(p, q - p), "~1", "/"), "~0", "~").c_str()); p = q + 1; }
        if (n) refs[ref] = walk(*n, root, refs, depth + 1);
      }
      meet(refs[ref]);
    }
    for (const char* k : {"anyOf", "oneOf"}) if (s[k].size()) { T u; u.any = false; for (auto& b : s[k].a) { T t = walk(b, root, refs, depth + 1); if (t.any) { u.any = true; break; } u.s.insert(t.s.begin(), t.s.end()); } meet(u); }
    for (auto& b : s["allOf"].a) meet(walk(b, root, refs, depth + 1));
    return r;
  }
  void load(const Json& ts) {
    for (const Json& t : ts.a) {
      const Json& f = ChatRenderer::fn_of(t); const Json& p = f["parameters"]; Tool x; std::map<std::string, T> refs;
      for (auto& [k, v] : p["properties"].o) x.prop[k] = walk(v, p, refs);
      x.extra = walk(p["additionalProperties"], p, refs); tools[f["name"].str()] = std::move(x);
    }
  }
  Json convert(const Tool* t, const std::string& key, const std::string& raw) const {
    static const T none; const T* a = &none;
    if (t) { auto it = t->prop.find(key); a = it != t->prop.end() ? &it->second : &t->extra; }
    if (!a->any && a->s.size() == 1 && a->s.count("string")) return Json(raw);
    Json v; try { v = Json::parse(raw); } catch (const std::exception&) { v = Json(raw); }
    if (a->any || !a->s.count("string")) return v;
    const std::string ty = type_of(v); return ty != "string" && a->s.count(ty) ? v : Json(raw);
  }
  // 模型可能把工具名寫成「NAME.後綴」，對回登記的名稱
  std::string registered(const std::string& n) const {
    if (tools.empty() || tools.count(n)) return n;
    const size_t d = n.find('.'); if (d == std::string::npos) return n;
    const std::string h = n.substr(0, d); if (!tools.count(h)) return n;
    if (n.substr(d + 1) != h) for (auto& [k, v] : tools) if (k.rfind(h + ".", 0) == 0) return n;
    return h;
  }
};

// ---------------------------------------------------------------- 輸出解析：逐 token 餵入，累積各頻道的增量
struct ToolCall { std::string id, name, args; };
struct OutParser {
  enum St { HEADER, REASON, CONTENT, TOOL, DROP } st = HEADER;
  const ParamTypes& types; bool framed = false; int hdr_tok = 0, reason_tok = 0;
  std::string buf;      // HEADER：標頭文字；TOOL：工具呼叫內容；其他：還不能送出的尾巴
  size_t tool_pos = 0;
  std::string reasoning, content; std::vector<ToolCall> calls;  // 尚未取走的增量
  bool tool_done = false;                                       // 剛結束一則工具訊息
  explicit OutParser(const ParamTypes& t) : types(t) {}

  static bool name_ch(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-'; }
  static std::string recipient(const std::string& h) {
    size_t e = h.size(); while (e && strchr(" \t\r\n", h[e - 1])) e--;
    size_t b = e; while (b && name_ch(h[b - 1])) b--;
    return b < e && b >= 3 && !h.compare(b - 3, 3, "to=") ? h.substr(b, e - b) : "";
  }
  // 結尾可能是下一則訊息標頭（to=NAME）或不完整的 UTF-8 時，要先保留
  static size_t hold(const std::string& s) {
    size_t n = s.size(), b = n; while (b && n - b < 256 && name_ch(s[b - 1])) b--;
    size_t cut = n;
    if (b >= 3 && !s.compare(b - 3, 3, "to=")) cut = b - 3;
    else if (n >= 2 && !s.compare(n - 2, 2, "to")) cut = n - 2;
    else if (n && s[n - 1] == 't') cut = n - 1;
    if (cut == n) { size_t i = n, k = 0; while (i && k < 3 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) i--, k++; if (i) { const unsigned char c = s[i - 1]; const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1; if (need > k + 1) cut = i - 1; } }
    return cut;
  }
  static void append_valid(std::string& d, const std::string& s) { for (size_t i = 0; i < s.size();) { uint32_t c; const size_t n = Tokenizer::dec(s.data() + i, s.size() - i, c); if (n == 1 && c == 0xFFFD) d += "\xEF\xBF\xBD"; else d.append(s, i, n); i += n; } }
  void emit(size_t n) { if (st == REASON) append_valid(reasoning, buf.substr(0, n)); else if (st == CONTENT) append_valid(content, buf.substr(0, n)); buf.erase(0, n); }
  void route(const std::string& r) { st = r.empty() || r == "self" ? REASON : r == "user" || r == "commentary" ? CONTENT : r == "developer" ? DROP : TOOL; buf.clear(); tool_pos = 0; framed = true; }
  void close() { if (st == TOOL) tool_done = true; if (st == REASON || st == CONTENT) emit(buf.size()); buf.clear(); st = HEADER; hdr_tok = 0; }

  void scan_tools() {
    for (;;) {
      const size_t a = buf.find("<atem:invoke", tool_pos); if (a == std::string::npos) return;
      const size_t e = buf.find("</atem:invoke>", a); if (e == std::string::npos) return;
      const std::string inv = buf.substr(a, e - a); tool_pos = e + 14;
      const size_t g = inv.find('>'); std::string name = attr(inv.substr(0, g)); if (g == std::string::npos || name.empty()) continue;
      name = types.registered(name); const auto it = types.tools.find(name); const ParamTypes::Tool* t = it == types.tools.end() ? nullptr : &it->second; Json args = Json::obj();
      for (size_t p = g + 1; (p = inv.find("<atem:parameter", p)) != std::string::npos;) {
        const size_t q = inv.find('>', p); if (q == std::string::npos) break; const size_t z = inv.find("</atem:parameter>", q); if (z == std::string::npos) break;
        const std::string k = attr(inv.substr(p, q - p)); if (!k.empty()) { std::string raw; append_valid(raw, inv.substr(q + 1, z - q - 1)); args.set(k, types.convert(t, k, raw)); } p = z + 17;
      }
      calls.push_back({new_id("call_"), name, tojson(args)});
    }
  }
  static std::string attr(const std::string& s) { const size_t a = s.find("name=\""); if (a == std::string::npos) return ""; const size_t b = s.find('"', a + 6); return b == std::string::npos ? "" : s.substr(a + 6, b - a - 6); }
  static std::string new_id(const char* pre) { static std::atomic<uint64_t> n{(uint64_t)std::chrono::system_clock::now().time_since_epoch().count()}; uint64_t x = n += 0x9e3779b97f4a7c15ull; x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 29; char b[32]; snprintf(b, sizeof b, "%016lx", (unsigned long)x); return std::string(pre) + b; }

  void token(int id, const std::string& bytes) {
    tool_done = false;
    if (id == 200022) { if (st != HEADER) close(); buf.clear(); hdr_tok = 0; return; }                            // <|start|>
    if (id == 200007 || id == 200008 || id == 200001) { if (st == HEADER && !framed) flush_unframed(); else if (st != HEADER) close(); return; }  // <|eom|> <|eot|> <|end_of_text|>
    if (id == 200023) {                                                                                         // <|message|>
      std::string r = recipient(buf);
      if (st == REASON || st == CONTENT) { const size_t k = r.empty() ? buf.size() : buf.rfind("to="); emit(k); }
      route(r); return;
    }
    if (id >= Tokenizer::NSPECIAL0) return;
    buf += bytes;
    if (st == REASON) reason_tok++;
    if (st == HEADER) { if (++hdr_tok > 64 && !framed) { st = CONTENT; emit(hold(buf)); } }
    else if (st == TOOL) { if (buf.find("</atem:invoke>", buf.size() > bytes.size() + 14 ? buf.size() - bytes.size() - 14 : 0) != std::string::npos) scan_tools(); }
    else if (st == DROP) buf.clear();
    else emit(hold(buf));
  }
  void flush_unframed() { st = CONTENT; emit(buf.size()); st = HEADER; }
  void finish() { if (st == REASON || st == CONTENT) emit(buf.size()); else if (st == HEADER && !framed) flush_unframed(); buf.clear(); }
};
