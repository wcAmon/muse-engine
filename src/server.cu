// OpenAI 相容伺服器：一個 GPU 工作執行緒，每條連線一個 CPU 執行緒（解析、套模板、解碼文字、寫 socket）
#include "chat.h"
#include "engine.h"
#include "http.h"
#include "jsonschema.h"
#include "media.h"
#include <condition_variable>
#include <csignal>
#include <deque>
#include <mutex>
#include <random>

static Tokenizer tk;
static ImageTable images; static bool vision_on = true;

// ---------------------------------------------------------------- 限制解碼：收件者（tool_choice）與最終回答的 JSON 格式
struct TurnConstraint : Constraint {
  Schema schema; int root = -1;               // root >= 0：to=user 的內容必須符合這個 schema
  std::vector<std::string> to;                // 允許的收件者
  bool need_tool = false, called = false;     // tool_choice 為 required 或指定工具時，沒呼叫之前不能結束
  enum St { HEADER, BODY, JSON_BODY, GAP } st = HEADER; std::string hdr; JsonMatcher jm; bool tool = false;

  bool header_ok(const std::string& h, bool full) const {
    for (auto& n : to) for (const char* pre : {" to=", "assistant to="}) { const std::string w = pre + n; if (full ? w == h : w.compare(0, h.size(), h) == 0) return true; }
    return false;
  }
  static bool is_end(int t) { return t == TOK_EOT || t == TOK_EOS; }
  bool ok(int t) override {
    if (st == HEADER) return t == TOK_MESSAGE ? header_ok(hdr, true) : t < Tokenizer::NSPECIAL0 && header_ok(hdr + tk.decode(t), false);
    if (st == GAP) return t == TOK_START;
    if (is_end(t)) return st == JSON_BODY ? jm.done() : !need_tool || called || tool;
    if (st == JSON_BODY) return t < Tokenizer::NSPECIAL0 && jm.ok(tk.decode(t));
    return true;
  }
  void accept(int t) override {
    if (t == TOK_START) { st = HEADER; hdr.clear(); return; }
    if (t == TOK_EOM) { called |= tool; tool = false; st = GAP; return; }
    if (t == TOK_MESSAGE) { const std::string r = OutParser::recipient(hdr); tool = !(r.empty() || r == "self" || r == "user" || r == "commentary"); st = r == "user" && root >= 0 ? JSON_BODY : BODY; if (st == JSON_BODY) jm.start(schema, root); return; }
    if (st == HEADER) hdr += tk.decode(t); else if (st == JSON_BODY && !is_end(t)) jm.accept(tk.decode(t));
  }
  int fallback() override {
    if (st == GAP) return TOK_START;
    if (st == HEADER) {
      if (header_ok(hdr, true)) return TOK_MESSAGE;
      for (auto& n : to) for (const char* pre : {" to=", "assistant to="}) { const std::string w = pre + n; if (w.size() > hdr.size() && w.compare(0, hdr.size(), hdr) == 0) { std::vector<int> o; tk.encode(w.substr(hdr.size()), o); return o[0]; } }
    }
    if (st == JSON_BODY) { if (jm.done()) return TOK_EOT; for (const char* p = "\"}],:{[0tfn-"; *p; p++) if (jm.ok(std::string(1, *p))) return byte(*p); for (int c = 32; c < 127; c++) if (jm.ok(std::string(1, (char)c))) return byte((char)c); }
    return TOK_EOM;
  }
  static int byte(char c) { std::vector<int> o; tk.encode(std::string(1, c), o); return o[0]; }
};

// ---------------------------------------------------------------- 工作
struct TokOut { int tok; float lp = 0; std::vector<std::pair<int, float>> top; };
struct Job {
  std::vector<int> prompt; std::vector<ImageSpan> imgs; int64_t sys_end = 0; int snap_kind = 2; Sampling sp; int max_new = 0, top_lp = -1; std::unique_ptr<Penalty> pen; std::unique_ptr<TurnConstraint> con; bool ignore_eos = false;
  std::mutex mu; std::condition_variable cv; std::deque<TokOut> q; bool done = false; std::string err; std::atomic<bool> cancel{false}, started{false}; std::atomic<int64_t> cached{0};
  // 只有工作執行緒使用
  Slot* sl = nullptr; int64_t pos = 0; int last = 0, made = 0, steps = 0; bool decoding = false; double t_in = now_ms(), t_run = 0, t_first = 0, t_vis = 0; int nvis = 0;

  void push(std::vector<TokOut> v) { { std::lock_guard<std::mutex> g(mu); for (auto& x : v) q.push_back(std::move(x)); } cv.notify_one(); }
  void finish(const std::string& e = "") { { std::lock_guard<std::mutex> g(mu); done = true; err = e; } cv.notify_one(); }
};
using JobP = std::shared_ptr<Job>;

static struct Stats { std::atomic<int64_t> running{0}, waiting{0}, prompt{0}, gen{0}, hit{0}, query{0}, ok{0}, drafts{0}, accepted{0}; std::atomic<double> kv{0}; double t0 = 0; } stats;

struct Worker {
  Engine e; SlotStore store{e}; Features feat; std::mutex mu; std::condition_variable cv; std::deque<JobP> queue; std::vector<JobP> active; int max_active = 4; int64_t ctx = MAX_CTX;

  void submit(const JobP& j) { { std::lock_guard<std::mutex> g(mu); queue.push_back(j); stats.waiting++; } cv.notify_one(); }
  TokOut out(const Job& j, int tok, int row) {
    TokOut o{tok}; if (j.top_lp < 0) return o; const float *v = e.h_val + row * TOPN, z = e.h_lse[row]; const int* id = e.h_idx + row * TOPN; o.lp = v[TOPN - 1] - z;
    for (int i = 0; i < TOPN; i++) if (id[i] == tok) o.lp = v[i] - z;
    for (int i = 0; i < j.top_lp; i++) o.top.emplace_back(id[i], v[i] - z);
    return o;
  }
  bool ended(const Job& j, int tok) const { return j.made >= j.max_new || (!j.ignore_eos && (tok == TOK_EOT || tok == TOK_EOS)); }

  bool start(Job& j) {
    int64_t reuse = 0; j.t_run = now_ms(); j.sl = store.acquire(j.prompt, reuse); if (!j.sl) return false;
    if (!j.sl->reserve_tokens((int64_t)j.prompt.size() + 1024)) { store.release(j.sl); j.sl = nullptr; return false; }
    j.pos = reuse; j.cached = reuse; j.started = true; stats.query += j.prompt.size(); stats.hit += reuse; stats.prompt += j.prompt.size(); return true;
  }
  // 接下來 T 個 token 裡的影像特徵，依塊內位置排進 feat.rows
  bool features(Job& j, int64_t T, const uint16_t*& mm) {
    for (auto& s : j.imgs) {
      const int64_t a = std::max(s.at, j.pos), b = std::min(s.at + s.ref->n(), j.pos + T); if (a >= b) continue;
      if (!feat.rows && cudaMalloc(&feat.rows, (size_t)e.chunk * DM * 2) != cudaSuccess) { feat.rows = nullptr; j.err = "記憶體不足，無法處理圖片"; return false; }
      const double t = now_ms(); const bool nw = !s.ref->feat; j.err = feat.ensure(s, store.min_free / 2, e.s); if (!j.err.empty()) return false; if (nw) j.nvis++, j.t_vis += now_ms() - t;
      CK(cudaMemcpyAsync(feat.rows + (a - j.pos) * DM, s.ref->feat + (a - s.at) * DM, (size_t)(b - a) * DM * 2, cudaMemcpyDeviceToDevice, e.s)); mm = feat.rows;
    }
    return true;
  }
  // 執行一個單位（一塊 prefill 或一步解碼）；回傳 false 表示這個工作結束
  bool advance(Job& j) {
    Slot& sl = *j.sl; const int64_t n = j.prompt.size();
    if (j.cancel) return false;
    if (!j.decoding) {
      const int T = e.next_chunk(n - j.pos, active.size() > 1); const bool last = T == n - j.pos; const uint16_t* mm = nullptr; if (!features(j, T, mm)) return false;
      const bool ctx = n - j.pos - T < DRING || (j.sys_end >= 256 && j.pos < j.sys_end && j.pos + T > j.sys_end - SWA);  // 系統提示結尾會做快照，它之前一個視窗的 context 也要
      e.prefill_chunk(sl, j.prompt.data() + j.pos, T, last, mm, ctx); j.pos += T;
      if (j.sys_end >= 256 && sl.n() >= j.sys_end && !sl.has_snap(j.sys_end) && sl.n() - j.sys_end < RING - SWA) sl.add_snap(sl.snapshot(j.sys_end, 0, e.s));
      if (!last) return true;
      const int t = pick(e.h_val, e.h_idx, TOPN, sl.n(), j.sp, j.pen.get(), j.con.get()); if (j.con) j.con->accept(t); if (j.pen) j.pen->add(t);
      j.last = t; j.made = 1; j.decoding = true; j.t_first = now_ms(); stats.gen++; j.push({out(j, t, 0)}); if (n - 1 >= 256) sl.add_snap(sl.snapshot(n - 1, j.snap_kind, e.s)); sl.prompt_end = n; return !ended(j, t);
    }
    if (!sl.reserve_tokens(sl.n() + 256)) { if (!store.make_room(64ull << 20, &sl, false) || !sl.reserve_tokens(sl.n() + 256)) { j.err = "KV 記憶體不足"; return false; } }
    int o[128]; const int k = e.step(sl, j.last, j.sp, j.pen.get(), o, std::min<int64_t>(j.max_new - j.made, 128), j.con.get(), j.top_lp >= 0); j.steps++; stats.drafts++; stats.accepted += e.st.accepted;
    std::vector<TokOut> v; bool end = false; for (int i = 0; i < k && !end; i++) { j.made++; stats.gen++; v.push_back(out(j, o[i], e.st.row[i])); end = ended(j, o[i]); } j.last = o[k - 1]; j.push(std::move(v)); return !end;
  }
  void loop() {
    CK(cudaSetDevice(0)); size_t rr = 0;
    for (;;) {
      { std::unique_lock<std::mutex> g(mu); if (active.empty() && queue.empty()) { g.unlock(); store.warm(); g.lock(); cv.wait(g, [&] { return !queue.empty(); }); }
        while (!queue.empty() && (int)active.size() < max_active) { active.push_back(queue.front()); queue.pop_front(); stats.waiting--; stats.running++; } }
      rr = rr % active.size(); JobP j = active[rr]; bool go = true;
      if (!j->sl && !j->cancel && !start(*j)) {
        bool others = false; for (auto& x : active) others |= x->sl != nullptr; if (others) { rr++; continue; }  // 等別的請求做完、讓出記憶體再試
        j->err = "記憶體不足，無法為這個請求配置 KV"; go = false;
      }
      if (go) go = advance(*j);
      if (go) { rr++; continue; }
      const double t = now_ms(), dt = t - j->t_first; char b[320], vb[64] = ""; if (j->nvis) snprintf(vb, sizeof vb, "（含 %d 張圖 %.0f ms）", j->nvis, j->t_vis);
      snprintf(b, sizeof b, "prompt %zu（快取 %ld）排隊 %.0f ms、首字 %.0f ms%s；輸出 %d 個，%d 步，%.1f tok/s%s%s", j->prompt.size(), (long)j->cached, j->t_run ? j->t_run - j->t_in : 0., j->t_first ? j->t_first - j->t_run : 0., vb, j->made, j->steps, j->made > 1 && dt > 0 ? (j->made - 1) / dt * 1000 : 0., j->cancel ? "（取消）" : "", j->err.empty() ? "" : "（失敗）");
      time_t now = time(nullptr); char ts[32]; strftime(ts, sizeof ts, "%m-%d %H:%M:%S", localtime(&now)); printf("[%s] %s\n", ts, b); fflush(stdout);
      if (j->sl) store.release(j->sl); e.f.st.stop(e.s); if (j->err.empty()) stats.ok++; j->finish(j->err); active.erase(active.begin() + rr); stats.running--; stats.kv = std::min(1., (double)store.bytes() / store.max_bytes);
    }
  }
};
static Worker* W;

// ---------------------------------------------------------------- HTTP 端
static std::string model_name = "muse-glimmer-1.5-30b"; static std::string err_json(const std::string& m, int code) { Json e = Json::obj(); e.set("message", m).set("type", code == 503 ? "ServiceUnavailableError" : code == 404 ? "NotFoundError" : "BadRequestError").set("param", Json()).set("code", code); Json r = Json::obj(); r.set("error", e); return r.dump(); }

struct ChatReq { Json body; ParamTypes types; ChatOpts opt; std::vector<int> prompt; std::vector<ImageSpan> imgs; bool stream = false, usage = false, one_tool = false, want_lp = false; std::vector<std::string> stop; JobP job; };

// 套模板並切 token
static void build_prompt(ChatReq& r) {
  const Json& b = r.body; const Json& kw = b["chat_template_kwargs"]; const Json* ef = kw.has("reasoning_effort") ? &kw["reasoning_effort"] : b.has("reasoning_effort") ? &b["reasoning_effort"] : b["reasoning"].has("effort") ? &b["reasoning"]["effort"] : nullptr;
  if (ef) { if (!ef->is_str()) throw ChatError("reasoning_effort 必須是字串"); r.opt.effort = ef->s; }
  r.opt.date = kw["current_date"].is_str() ? kw["current_date"].s : today(); r.opt.gen_prompt = b["add_generation_prompt"].boolean(true); const Json& rf = b["response_format"];
  if (rf["type"].str() == "json_schema" && rf["json_schema"]["schema"].is_obj()) r.opt.schema = &rf["json_schema"]["schema"];
  if (b.has("tools") && !b["tools"].is_arr()) throw ChatError("tools 必須是陣列");
  Rendered x = ChatRenderer{b["messages"], b["tools"], r.opt, {}}.render(); if (!x.images.empty() && !vision_on) throw ChatError("這個伺服器沒有啟用影像輸入");
  tk.encode_special(x.text, r.prompt); r.imgs = images.load(x.images); ImageTable::expand(r.prompt, r.imgs);
}
static float numf(const Json& b, const char* k, float d, float lo, float hi) { if (!b.has(k)) return d; if (!b[k].is_num() || b[k].n < lo || b[k].n > hi) throw ChatError(std::string(k) + " 超出範圍"); return (float)b[k].n; }

static JobP make_job(ChatReq& r) {
  const Json& b = r.body; auto j = std::make_shared<Job>(); Sampling& sp = j->sp;
  // 預設值來自模型的 generation_config.json
  sp.temperature = numf(b, "temperature", 1.f, 0, 100); sp.top_p = numf(b, "top_p", .95f, 0, 1); sp.top_k = (int)numf(b, "top_k", 64, -1, 1e9); sp.min_p = numf(b, "min_p", 0, 0, 1);
  sp.rep = numf(b, "repetition_penalty", 1, 1e-3f, 100); sp.freq = numf(b, "frequency_penalty", 0, -2, 2); sp.pres = numf(b, "presence_penalty", 0, -2, 2);
  static std::atomic<uint64_t> rs{std::random_device{}()}; sp.seed = b.has("seed") ? (uint64_t)b["seed"].i64() : mix64(rs += 0x9e3779b97f4a7c15ull);
  if (b["n"].i64(1) != 1) throw ChatError("只支援 n = 1");
  const int64_t n = r.prompt.size(), room = W->ctx - n; if (room < 1) throw ChatError("prompt 有 " + std::to_string(n) + " 個 token，超過上限 " + std::to_string(W->ctx));
  int64_t mx = b.has("max_completion_tokens") ? b["max_completion_tokens"].i64() : b.has("max_tokens") ? b["max_tokens"].i64() : room; if (mx < 1) throw ChatError("max_tokens 必須大於 0"); j->max_new = (int)std::min(mx, room);
  r.want_lp = b["logprobs"].boolean(); if (r.want_lp) { j->top_lp = (int)b["top_logprobs"].i64(0); if (j->top_lp < 0 || j->top_lp > 20) throw ChatError("top_logprobs 必須在 0 到 20 之間"); }
  if (sp.penal()) { j->pen = std::make_unique<Penalty>(); j->pen->seen.assign(VOCAB, false); for (int t : r.prompt) if (t >= 0) j->pen->seen[t] = true; }
  j->ignore_eos = b["ignore_eos"].boolean(); r.stream = b["stream"].boolean(); r.usage = b["stream_options"]["include_usage"].boolean(); r.one_tool = b.has("parallel_tool_calls") && !b["parallel_tool_calls"].boolean(true);
  if (b["stop"].is_str()) r.stop.push_back(b["stop"].s); for (auto& s : b["stop"].a) if (s.is_str() && !s.s.empty()) r.stop.push_back(s.s);
  // 工具與輸出格式的限制
  const Json &tools = b["tools"], &tc = b["tool_choice"]; r.types.load(tools); const std::string ty = b["response_format"]["type"].str(); std::string named; if (tc.is_obj()) named = tc["function"]["name"].str(); const bool req = tc.str() == "required" || !named.empty(), none = tc.str() == "none" && tools.size(), js = ty == "json_schema" || ty == "json_object";
  if (tc.is_obj() && !r.types.tools.count(named)) throw ChatError("tool_choice 指定的工具不存在"); if (req && !tools.size()) throw ChatError("tool_choice 需要 tools"); if (!ty.empty() && ty != "text" && !js) throw ChatError("不支援的 response_format：" + ty);
  if (req || none || js) {
    auto c = std::make_unique<TurnConstraint>(); c->to = {"self"}; c->need_tool = req;
    // 不准呼叫工具時也不允許 commentary：否則模型會一直說「正在查詢」
    if (tools.size() && !none) c->to.push_back("commentary");
    if (!req) c->to.push_back("user");
    if (!none) for (auto& [k, v] : r.types.tools) if (named.empty() || k == named) c->to.push_back(k);
    if (js) { try { c->root = ty == "json_object" ? c->schema.object_any() : c->schema.compile(b["response_format"]["json_schema"]["schema"]); } catch (const std::exception& x) { throw ChatError(x.what()); } }
    j->con = std::move(c);
  }
  // 快照位置：系統提示結尾（第二個 <|start|>）
  int c = 0; for (int64_t i = 0; i < n; i++) if (r.prompt[i] == TOK_START && ++c == 2) { j->sys_end = i; break; }
  const auto& ms = b["messages"].a; j->snap_kind = !ms.empty() && ms.back()["role"].str() == "user" ? 1 : 2; j->prompt = std::move(r.prompt); j->imgs = std::move(r.imgs); return j;
}
static Json lp_json(const TokOut& o) {
  auto one = [](int t, float lp) { const std::string& s = tk.decode(t); Json b = Json::arr(), j = Json::obj(); for (unsigned char c : s) b.push((int)c); std::string u; OutParser::append_valid(u, s); j.set("token", u).set("logprob", (double)lp).set("bytes", b); return j; };
  Json j = one(o.tok, o.lp), t = Json::arr(); for (auto& [i, l] : o.top) t.push(one(i, l)); j.set("top_logprobs", t); return j;
}
static Json usage_json(const Job& j, int made, int reason) {
  Json u = Json::obj(), p = Json::obj(), c = Json::obj(); p.set("cached_tokens", (long)j.cached.load()); c.set("reasoning_tokens", reason);
  return u.set("prompt_tokens", (long)j.prompt.size()).set("total_tokens", (long)j.prompt.size() + made).set("completion_tokens", made).set("prompt_tokens_details", p).set("completion_tokens_details", c);
}
static Json call_json(const ToolCall& c, int idx) { Json f = Json::obj(), t = Json::obj(); f.set("name", c.name).set("arguments", c.args); t.set("id", c.id).set("type", "function"); if (idx >= 0) t.set("index", idx); return t.set("function", f); }

static void chat(HttpConn& k, ChatReq& r) {
  JobP j = r.job = make_job(r); const std::string id = OutParser::new_id("chatcmpl-"); const long created = time(nullptr); OutParser ps(r.types); W->submit(j);
  std::string content, reasoning, pend, finish, stop_hit; std::vector<ToolCall> calls; Json lps = Json::arr(); int made = 0, stop_tok = -1; bool over = false;
  auto chunk = [&](Json delta, Json lp, const std::string& fin) {
    Json c = Json::obj(), o = Json::obj(), a = Json::arr(); c.set("index", 0).set("delta", std::move(delta)).set("logprobs", std::move(lp)).set("finish_reason", fin.empty() ? Json() : Json(fin));
    if (!fin.empty()) c.set("stop_reason", !stop_hit.empty() ? Json(stop_hit) : stop_tok >= 0 && fin != "length" ? Json(stop_tok) : Json()); a.push(c);
    o.set("id", id).set("object", "chat.completion.chunk").set("created", created).set("model", model_name).set("choices", a); return k.sse(o.dump());
  };
  bool begun = false; auto begin = [&] { if (r.stream && !begun) { begun = true; k.sse_begin(); Json d = Json::obj(); d.set("role", "assistant").set("content", ""); chunk(d, Json(), ""); } };
  while (!over) {
    std::vector<TokOut> v; bool done;
    { std::unique_lock<std::mutex> g(j->mu); j->cv.wait_for(g, std::chrono::milliseconds(200), [&] { return !j->q.empty() || j->done; }); v.assign(std::make_move_iterator(j->q.begin()), std::make_move_iterator(j->q.end())); j->q.clear(); done = j->done; }
    if (k.closed()) { j->cancel = true; std::unique_lock<std::mutex> g(j->mu); j->cv.wait(g, [&] { return j->done; }); return; }
    if (done && !j->err.empty()) { if (!begun) k.reply(503, err_json(j->err, 503)); else { k.sse(err_json(j->err, 503)); k.sse("[DONE]"); k.sse_end(); } return; }
    if (j->started) begin();
    Json lp = Json::arr();
    for (auto& o : v) {
      made++; if (r.want_lp) (r.stream ? lp : lps).push(lp_json(o)); ps.token(o.tok, tk.decode(o.tok)); if (o.tok == TOK_EOT || o.tok == TOK_EOS) stop_tok = o.tok;
      if (r.one_tool && ps.tool_done && (calls.size() || ps.calls.size())) { over = true; break; }
      if (!r.stop.empty()) { pend += ps.content; ps.content.clear(); size_t at = std::string::npos; for (auto& s : r.stop) { const size_t q = pend.find(s); if (q < at) at = q, stop_hit = s; } if (at != std::string::npos) { ps.content = pend.substr(0, at); pend.clear(); over = true; break; } }
    }
    if (done) { over = true; ps.finish(); }
    if (over && !done) j->cancel = true;
    if (!r.stop.empty()) { pend += ps.content; size_t hold = 0; if (!over) for (auto& s : r.stop) for (size_t n = std::min(s.size() - 1, pend.size()); n > hold; n--) if (!pend.compare(pend.size() - n, n, s, 0, n)) { hold = n; break; } ps.content = pend.substr(0, pend.size() - hold); pend.erase(0, pend.size() - hold); }
    const size_t c0 = calls.size(); for (auto& c : ps.calls) calls.push_back(c); ps.calls.clear(); if (over) finish = !calls.empty() ? "tool_calls" : stop_tok < 0 && stop_hit.empty() && made >= j->max_new ? "length" : "stop";
    if (r.stream) {
      // 每個增量一個 chunk；logprobs 附在這批的第一個 chunk
      auto lpj = [&] { if (!r.want_lp || lp.a.empty()) return Json(); Json x = Json::obj(); x.set("content", lp); lp = Json::arr(); return x; };
      if (!ps.reasoning.empty()) { Json d = Json::obj(); d.set("reasoning", ps.reasoning); chunk(d, lpj(), ""); }
      if (!ps.content.empty()) { Json d = Json::obj(); d.set("content", ps.content); chunk(d, lpj(), ""); }
      for (size_t i = c0; i < calls.size(); i++) { Json d = Json::obj(), a = Json::arr(); a.push(call_json(calls[i], (int)i)); d.set("tool_calls", a); chunk(d, lpj(), ""); }
      if (over || (r.want_lp && !lp.a.empty())) { begin(); chunk(Json::obj(), lpj(), finish); }
    } else { reasoning += ps.reasoning; content += ps.content; }
    ps.reasoning.clear(); ps.content.clear();
  }
  if (r.stream) {
    if (r.usage) { Json o = Json::obj(); o.set("id", id).set("object", "chat.completion.chunk").set("created", created).set("model", model_name).set("choices", Json::arr()).set("usage", usage_json(*j, made, ps.reason_tok)); k.sse(o.dump()); }
    k.sse("[DONE]"); k.sse_end(); return;
  }
  Json m = Json::obj(), c = Json::obj(), a = Json::arr(), o = Json::obj(); m.set("role", "assistant").set("content", content.empty() ? Json() : Json(content)).set("refusal", Json()); if (!calls.empty()) { Json t = Json::arr(); for (auto& x : calls) t.push(call_json(x, -1)); m.set("tool_calls", t); } m.set("reasoning", reasoning.empty() ? Json() : Json(reasoning));
  Json l; if (r.want_lp) { l = Json::obj(); l.set("content", lps); }
  c.set("index", 0).set("message", m).set("logprobs", l).set("finish_reason", finish).set("stop_reason", !stop_hit.empty() ? Json(stop_hit) : stop_tok >= 0 && finish != "length" ? Json(stop_tok) : Json()); a.push(c);
  o.set("id", id).set("object", "chat.completion").set("created", created).set("model", model_name).set("choices", a).set("usage", usage_json(*j, made, ps.reason_tok)); k.reply(200, o.dump());
}

static std::string metrics() {
  std::string r; char b[256]; auto m = [&](const char* n, const char* ty, double v, const char* ex = "") { snprintf(b, sizeof b, "# TYPE vllm:%s %s\nvllm:%s{engine=\"0\",model_name=\"%s\"%s} %.17g\n", n, ty, n, model_name.c_str(), ex, v); r += b; };
  m("num_requests_running", "gauge", stats.running); m("num_requests_waiting", "gauge", stats.waiting); m("kv_cache_usage_perc", "gauge", stats.kv); m("prefix_cache_queries_total", "counter", stats.query); m("prefix_cache_hits_total", "counter", stats.hit); m("prompt_tokens_total", "counter", stats.prompt); m("generation_tokens_total", "counter", stats.gen); m("generation_tokens_created", "gauge", stats.t0);
  m("request_success_total", "counter", stats.ok, ",finished_reason=\"stop\""); m("num_preemptions_total", "counter", 0); m("spec_decode_num_drafts_total", "counter", stats.drafts); m("spec_decode_num_accepted_tokens_total", "counter", stats.accepted);
  return r;
}
static void handle(HttpConn& k, HttpReq& q) {
  try {
    if (q.method == "GET") {
      if (q.path == "/health") { k.reply(200, "{}"); return; }
      if (q.path == "/metrics") { k.reply(200, metrics(), "text/plain; version=0.0.4; charset=utf-8"); return; }
      if (q.path == "/v1/models") { Json m = Json::obj(), a = Json::arr(), r = Json::obj(); m.set("id", model_name).set("object", "model").set("created", (long)stats.t0).set("owned_by", "muse-engine").set("max_model_len", (long)W->ctx); a.push(m); r.set("object", "list").set("data", a); k.reply(200, r.dump()); return; }
    }
    const bool ch = q.path == "/v1/chat/completions", tz = q.path == "/tokenize"; if (!ch && !tz) { k.reply(404, err_json("找不到 " + q.path, 404)); return; } if (q.method != "POST") { k.reply(405, err_json("只接受 POST", 405)); return; }
    ChatReq r; try { r.body = Json::parse(q.body); } catch (const std::exception& e) { throw ChatError(e.what()); } if (!r.body.is_obj()) throw ChatError("本文必須是 JSON 物件"); q.body.clear(); q.body.shrink_to_fit();
    if (r.body["model"].is_str() && r.body["model"].s != model_name) { k.reply(404, err_json("模型 " + r.body["model"].s + " 不存在", 404)); return; }
    if (tz && r.body["prompt"].is_str()) { if (r.body["add_special_tokens"].boolean(true)) r.prompt.push_back(TOK_BOS); tk.encode_special(r.body["prompt"].s, r.prompt); } else build_prompt(r);
    if (tz) { Json a = Json::arr(), o = Json::obj(); a.a.reserve(r.prompt.size()); for (int t : r.prompt) a.push(t < 0 ? TOK_PATCH : t); o.set("count", (long)r.prompt.size()).set("max_model_len", (long)W->ctx).set("tokens", std::move(a)); k.reply(200, o.dump()); return; }
    chat(k, r);
  } catch (const ChatError& e) { if (k.streaming) k.keep = false; else k.reply(400, err_json(e.what(), 400)); } catch (const std::exception& e) { fprintf(stderr, "[http] %s\n", e.what()); k.keep = false; if (!k.streaming) k.reply(500, err_json("內部錯誤", 500)); }
}

constexpr size_t MIN_START = 22000000000;  // 權重、工作緩衝與一段短對話
static const char* USAGE = R"(用法：muse-server [參數]
  --host <位址>        監聽位址（127.0.0.1）
  --port <port>        監聽 port（8000）
  --name <名稱>        對外的模型名稱（muse-glimmer-1.5-30b）
  --model <目錄>       目標模型（models/muse-glimmer-1.5-30b-nvfp4-uncensored）
  --draft <目錄>       DFlash-2 drafter（models/muse-glimmer-1.5-30b-nvfp4-assistant）
  --ctx <token>        context 上限（%ld，最大 %ld）
  --cache-gb <GB>      對話快取最多用多少顯示記憶體（%.0f）
  --slots <數量>       最多同時保留幾段對話的快取（%d）
  --min-free-gb <GB>   至少留多少顯示記憶體給別的程式（%.0f）
  --no-vision          不載入視覺編碼器
)";

int main(int argc, char** argv) {
  std::string model = "models/muse-glimmer-1.5-30b-nvfp4-uncensored", draft = "models/muse-glimmer-1.5-30b-nvfp4-assistant", host = "127.0.0.1"; int port = 8000; Worker w; W = &w;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i]; if (a == "-h" || a == "--help") { printf(USAGE, (long)w.ctx, (long)MAX_CTX, w.store.max_bytes / double(1ull << 30), (int)w.store.max_slots, w.store.min_free / double(1ull << 30)); return 0; } auto next = [&]() -> const char* { if (i + 1 >= argc) DIE("%s 缺少參數", a.c_str()); return argv[++i]; };
    if (a == "--model") model = next(); else if (a == "--draft") draft = next(); else if (a == "--host") host = next(); else if (a == "--port") port = atoi(next()); else if (a == "--name") model_name = next(); else if (a == "--ctx") w.ctx = std::min<int64_t>(MAX_CTX, atoll(next())); else if (a == "--cache-gb") w.store.max_bytes = (size_t)(atof(next()) * (1ull << 30)); else if (a == "--slots") w.store.max_slots = atoi(next()); else if (a == "--no-vision") vision_on = false; else if (a == "--min-free-gb") w.store.min_free = (size_t)(atof(next()) * (1ull << 30)); else DIE("不認得的參數 %s", a.c_str());
  }
  signal(SIGPIPE, SIG_IGN); for (int s : {SIGTERM, SIGINT}) signal(s, [](int) { _exit(0); });
  HttpServer srv; if (!srv.listen_on(host.c_str(), port)) { fprintf(stderr, "無法監聽 %s:%d：%s\n", host.c_str(), port, strerror(errno)); return 1; }
  size_t fr = 0, tot = 0; CK(cudaMemGetInfo(&fr, &tot)); if (fr < MIN_START) { fprintf(stderr, "顯示記憶體不足：只剩 %.1f GB，至少要 %.0f GB。用 nvidia-smi 看是哪個程式占用。\n", fr / 1e9, MIN_START / 1e9); return 1; }
  tk.load(model + "/tokenizer.json"); w.e.load(model, draft); if (vision_on) w.feat.v.load(model, w.e.s); { Slot s; std::vector<int> t(600, 1000); t[0] = TOK_BOS; w.e.prefill(s, t.data(), 600); int o[128]; w.e.step(s, 1000, Sampling{}, nullptr, o, 16); }  // 暖機
  stats.t0 = time(nullptr); std::thread([&] { w.loop(); }).detach(); printf("[server] 就緒：http://%s:%d，模型 %s，context 上限 %ld\n", host.c_str(), port, model_name.c_str(), (long)w.ctx); fflush(stdout); srv.serve(handle);
}
