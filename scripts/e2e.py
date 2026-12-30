# 端到端比較：e2e.py <port> [short|long|all]。模擬實際用法：短問答，以及 15 萬 token 的 agent 對話每次增加約 2,500 token
import json, sys, time, http.client, glob, os, random, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
port = int(sys.argv[1]); what = sys.argv[2] if len(sys.argv) > 2 else 'all'
def chat(msgs, n=300, temp=0.0, tools=None, **kw):
    b = dict(model='muse-glimmer-1.5-30b', messages=msgs, max_tokens=n, stream=True, stream_options={'include_usage': True}, **kw)
    if temp is not None: b['temperature'] = temp
    if tools: b['tools'] = tools
    body = json.dumps(b).encode(); c = http.client.HTTPConnection('127.0.0.1', port, timeout=900); t0 = time.perf_counter(); c.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'}); r = c.getresponse(); assert r.status == 200, r.read()[:500]
    first = last = None; txt = rs = ''; tc = 0; u = None
    for line in r:
        if not line.startswith(b'data: ') or line.startswith(b'data: [DONE]'): continue
        j = json.loads(line[6:]); u = j.get('usage') or u
        for ch in j['choices']:
            d = ch['delta']; x = d.get('content') or ''; y = d.get('reasoning_content') or d.get('reasoning') or ''
            if x or y or d.get('tool_calls'): last = time.perf_counter(); first = first or last
            txt += x; rs += y; tc += bool(d.get('tool_calls'))
    c.close(); k = u['completion_tokens']; cached = (u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
    return dict(ttft=(first - t0) * 1e3, tps=(k - 1) / max(1e-9, last - first), n=k, p=u['prompt_tokens'], cached=cached, total=last - t0, txt=txt, rs=rs, tc=tc)
U = lambda s: {'role': 'user', 'content': s}; A = lambda s: {'role': 'assistant', 'content': s}
SHORT = {'中文': [U('請詳細說明光合作用的過程，以及它對地球大氣的影響。')], '英文': [U('Explain how a transformer language model works, step by step.')], '程式': [U('用 Python 寫一個 LRU cache，支援 TTL，附上說明與測試。')], '數學': [U('求解：一個袋子裡有 5 顆紅球、3 顆藍球，不放回抽 3 顆，恰好 2 顆紅球的機率是多少？寫出完整步驟。')], '翻譯': [U('Translate into Traditional Chinese:\n\nThe memory hierarchy of a modern GPU consists of a large register file, a per-SM L1 data cache that is shared with scratchpad memory, a unified L2 cache, and off-chip DRAM. Because DRAM bandwidth has grown much more slowly than arithmetic throughput, most inference workloads are limited by the rate at which weights can be streamed from memory.')],
         '改寫': [U('把下面程式裡的變數 total 全部改名為 acc，其餘完全不動，只輸出程式碼：\n```python\n' + open('/usr/lib/python3.12/statistics.py').read()[24000:30000] + '\n```')]}
out = {}
if what in ('short', 'all'):
    chat([U('你好')], 32)
    for temp in (0.0, None):
        tot = [0, 0.0]
        for k, m in SHORT.items():
            r = chat(m, 400, temp, seed=7); w = k != '改寫'; tot[0] += w * (r['n'] - 1); tot[1] += w * (r['n'] - 1) / r['tps']; out[f'{k}/{temp}'] = r; print(f"{k} T={'預設' if temp is None else temp}：prompt {r['p']}，TTFT {r['ttft']:.0f} ms，{r['n']} token，{r['tps']:.1f} tok/s", flush=True)
        print(f"  短問答平均（不含改寫）{tot[0] / tot[1]:.1f} tok/s", flush=True)
if what in ('long', 'all'):
    fs = [f for f in sorted(glob.glob('/usr/lib/python3.12/*.py') + glob.glob('/usr/lib/python3.12/asyncio/*.py'), key=os.path.getsize, reverse=True)[3:]]; rnd = random.Random(5); msgs = [{'role': 'system', 'content': '你是程式助理。回答要簡短。'}]; codes = {}
    for i, f in enumerate(fs[:20]):
        s = open(f, errors='replace').read()[:27000]; code = rnd.randrange(10000, 99999); codes[os.path.basename(f)] = code; k = len(s) * rnd.randrange(10, 90) // 100; k = s.find('\n', k) + 1; s = s[:k] + f'# NOTE: the audit code of this file is {code}\n' + s[k:]
        msgs += [U(f'檔案 {os.path.basename(f)}：\n```python\n{s}\n```'), A('已讀完。')]
    q = list(codes)[1::3]; ask = U('只根據上面的檔案，列出下列檔案的 audit code，每行一個「檔名: 數字」，不要其他文字：' + '、'.join(q))
    r = chat(msgs + [ask], 3000); ok = sum(f'{k}: {codes[k]}' in r['txt'] for k in q); out['cold'] = r; print(f"長對話首次：prompt {r['p']}，快取 {r['cached']}，TTFT {r['ttft'] / 1e3:.1f} 秒（{(r['p'] - r['cached']) / r['ttft'] * 1e3:.0f} tok/s），{r['tps']:.1f} tok/s；密碼答對 {ok}/{len(q)}", flush=True)
    msgs += [ask, A(r['txt'])]; tt = []; tp = [0, 0.0]
    for i, f in enumerate(fs[30:36]):
        s = open(f, errors='replace').read()[:9500]; msgs.append(U(f'再看 {os.path.basename(f)}：\n```python\n{s}\n```\n用兩三句話說明這段程式的用途。')); r = chat(msgs, 200); msgs.append(A(r['txt'])); out[f'inc{i}'] = r; tt.append(r['ttft']); tp[0] += r['n'] - 1; tp[1] += (r['n'] - 1) / r['tps']
        print(f"  續接 {i + 1}：prompt {r['p']}（新 {r['p'] - r['cached']}），TTFT {r['ttft']:.0f} ms，{r['n']} token，{r['tps']:.1f} tok/s，共 {r['total']:.2f} 秒", flush=True)
    print(f"  續接平均：TTFT {sum(tt) / len(tt):.0f} ms，{tp[0] / tp[1]:.1f} tok/s")
json.dump(out, open(ROOT + f'build/e2e_{port}.json', 'w'), ensure_ascii=False, indent=1)
