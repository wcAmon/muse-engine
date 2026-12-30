#!/usr/bin/env python3
"""耐久測試：自己啟動一個快取很小的伺服器（迫使對話不斷淘汰），多個客戶端同時送各種請求（短問答、持續變長的多輪對話、分叉、圖片、JSON schema、工具、
不合法的請求、中途斷線），最後確認沒有錯誤、沒有殘留的請求，CPU 與 GPU 記憶體也沒有持續成長。用法：python3 scripts/soak.py [秒數] [並行數] [亂數種子]"""
import glob, http.client, json, os, random, socket, subprocess, sys, threading, time
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.dont_write_bytecode = True; sys.path.insert(0, 'scripts')
from imgapi import url
SEC, N, SEED = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((1, 90), (2, 6), (3, int(time.time()) % 100000))); P = 8123; NAME = 'muse-glimmer-1.5-30b'
SRC = [open(f, errors='replace').read() for f in sorted(glob.glob('/usr/lib/python3.12/*.py'), key=os.path.getsize, reverse=True)[:40]]; IMG = ['shot.png', 'j_small.jpg', 'w_alpha.webp', 'g.gif', 'p_rgba.png', 'wide.png', 'tall.png']
U = lambda s: {'role': 'user', 'content': s}; A = lambda s: {'role': 'assistant', 'content': s}
TOOL = [{'type': 'function', 'function': {'name': 'get_weather', 'description': '查天氣', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
SCH = {'type': 'object', 'properties': {'name': {'type': 'string', 'maxLength': 40}, 'age': {'type': 'integer', 'minimum': 0, 'maximum': 120}, 'tags': {'type': 'array', 'items': {'enum': ['a', 'b', 'c']}, 'minItems': 1, 'maxItems': 3}}, 'required': ['name', 'age', 'tags'], 'additionalProperties': False}
cnt, errs, lock, toks = {}, [], threading.Lock(), [0]

def post(body, raw=None):
    c = http.client.HTTPConnection('127.0.0.1', P, timeout=120); c.request('POST', '/v1/chat/completions', raw or json.dumps(body), {'Content-Type': 'application/json'}); r = c.getresponse(); d = json.loads(r.read()); c.close(); return r.status, d
def chat(rnd, msgs, n=120, **kw):
    s, d = post(dict(model=NAME, messages=msgs, max_tokens=n, reasoning_effort='low', seed=rnd.randrange(1 << 30), **kw)); assert s == 200, (s, d); toks[0] += d['usage']['completion_tokens']; return d['choices'][0]
def client(i, end):
    rnd = random.Random(SEED * 100 + i); hist = [{'role': 'system', 'content': f'你是第 {i % 3} 號助理，回答要簡短。' * 12}]
    while time.time() < end:
        k = rnd.choices(['短', '續接', '分叉', '圖片', 'schema', '工具', '錯誤', '斷線', '長輸出', '超長'], [4, 5, 2, 2, 2, 2, 1, 2, .5, .15])[0]
        try:
            if k == '短':
                o = {a: f() for a, f in (('temperature', lambda: rnd.choice([0, .3, 1, 1.5])), ('top_p', lambda: rnd.uniform(.1, 1)), ('top_k', lambda: rnd.randrange(1, 64)), ('min_p', lambda: rnd.random() * .2), ('repetition_penalty', lambda: rnd.uniform(1, 1.3)), ('presence_penalty', lambda: rnd.uniform(-1, 1)), ('frequency_penalty', lambda: rnd.uniform(-1, 1)), ('stop', lambda: ['。', '\n\n'])) if rnd.random() < .3}
                if rnd.random() < .3: o.update(logprobs=True, top_logprobs=rnd.randrange(0, 21))
                m = chat(rnd, [U(rnd.choice([f'{rnd.randrange(999)} 加 {rnd.randrange(999)} 是多少？', '寫一首短詩。', 'Explain recursion briefly.', '用 Python 寫費氏數列。']))], rnd.choice([1, 2, 17, 200, 600]), **o); assert 'logprobs' not in o or m['logprobs'], m
            elif k == '長輸出':  # 超過 drafter 環的長度，接著回退
                q = [U(f'從 {rnd.randrange(1, 50)} 數到 2000，每行一個數字，不要省略，不要其他文字。')]; chat(rnd, q, rnd.randrange(3000, 7000), temperature=0); chat(rnd, q + [A('好了。'), U('用一句話說說你剛才做了什麼。')], 100)
            elif k == '超長': s = ''.join(rnd.sample(SRC, 12))[:rnd.randrange(150000, 420000)]; chat(rnd, [U(s + '\n以上是什麼？一句話。')], 100)
            elif k == '續接':
                s = rnd.choice(SRC); a = rnd.randrange(max(1, len(s) - 9000)); hist.append(U('看這段程式，一句話說明：\n' + s[a:a + rnd.randrange(200, 9000)])); hist.append(A(chat(rnd, hist, 150)['message']['content'] or '（略）'))
                if sum(len(x['content']) for x in hist) > 90000: del hist[1:]
            elif k == '分叉': j = rnd.randrange(1, len(hist) + 1) | 1; chat(rnd, hist[:j] + [U('用一個詞總結到目前為止的內容。')], 80)
            elif k == '圖片': chat(rnd, [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url(rnd.choice(IMG))}}, {'type': 'text', 'text': '一句話描述。'}]}], 80)
            elif k == 'schema':
                c = chat(rnd, [U('隨便產生一個人的資料')], 700, response_format={'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': SCH}})
                if c['finish_reason'] == 'stop': o = json.loads(c['message']['content']); assert set(o) == {'name', 'age', 'tags'} and 0 <= o['age'] <= 120, o
            elif k == '工具': c = chat(rnd, [U('台北天氣如何？')], 400, tools=TOOL, tool_choice='required'); assert c['finish_reason'] in ('tool_calls', 'length'), c['finish_reason']
            elif k == '錯誤': s, d = post(None, rnd.choice(['{', '[]', '{"model":"%s"}' % NAME, '{"model":"%s","messages":[{"role":"user","content":3}]}' % NAME])); assert s == 400, (s, d)
            else:
                b = json.dumps(dict(model=NAME, messages=[U('寫一篇三千字的文章' if rnd.random() < .5 else rnd.choice(SRC)[:60000])], max_tokens=3000, stream=True)).encode(); q = socket.create_connection(('127.0.0.1', P)); q.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(b) + b); time.sleep(rnd.random() * .8); q.close()
        except Exception as e:
            with lock: errs.append(f'{k}：{type(e).__name__} {str(e)[:300]}')
        with lock: cnt[k] = cnt.get(k, 0) + 1

os.makedirs('build/test', exist_ok=True); log = open('build/test/soak.txt', 'w'); srv = subprocess.Popen(['build/muse-server', '--port', str(P), '--slots', '4', '--cache-gb', '4'], stdout=log, stderr=log)
def get(p): c = http.client.HTTPConnection('127.0.0.1', P, timeout=5); c.request('GET', p); return c.getresponse().read().decode()
def mem(): r = int(next(l for l in open(f'/proc/{srv.pid}/status') if l.startswith('VmRSS')).split()[1]) >> 10; g = [l.split(',') for l in subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.splitlines()]; return r, sum(int(m) for p, m in g if int(p) == srv.pid), len(os.listdir(f'/proc/{srv.pid}/fd')), len(os.listdir(f'/proc/{srv.pid}/task'))
try:
    for _ in range(300):
        try: get('/health'); break
        except OSError: time.sleep(.2)
    base = mem()[1]; t0 = time.time(); th = [threading.Thread(target=client, args=(i, t0 + SEC)) for i in range(N)]; [t.start() for t in th]; tr = []
    while any(t.is_alive() for t in th):
        time.sleep(1)
        if srv.poll() is not None: break
        if (time.time() - t0) * 6 // SEC > len(tr) and len(tr) < 6: tr.append(mem()); print(f'  {time.time() - t0:4.0f} 秒：RSS {tr[-1][0]} MB、GPU {tr[-1][1]} MiB、fd {tr[-1][2]}、執行緒 {tr[-1][3]}、完成 {sum(cnt.values())} 個請求', flush=True)
    [t.join() for t in th]; time.sleep(1.5); dead = srv.poll() is not None; m = {} if dead else {l.split('{')[0]: float(l.split()[-1]) for l in get('/metrics').splitlines() if l and l[0] != '#' and '{' in l}
    left = -1 if dead else m['vllm:num_requests_running'] + m['vllm:num_requests_waiting']; end = (0, 0, 0, 0) if dead else mem(); half = tr[len(tr) // 2] if tr else end
    peak = max(x[1] for x in tr + [end]); lim = base + 4096 + 900  # 對話快取上限 4 GB，外加一段備用的環狀區
    good = not dead and not errs and left == 0 and peak <= lim and end[2] <= tr[0][2] + 4 and end[0] <= half[0] + 100
    for e in errs[:10]: print('★', e)
    print(f"{'通過' if good else '★失敗'}：{sum(cnt.values())} 個請求（{'、'.join(f'{k} {v}' for k, v in sorted(cnt.items()))}），輸出 {toks[0]} 個 token，錯誤 {len(errs)}，殘留 {left:.0f}，結束時 RSS {end[0]} MB、GPU {end[1]} MiB（啟動時 {base}，最高 {peak}，上限 {lim}）、fd {end[2]}、執行緒 {end[3]}{'，伺服器已中止' if dead else ''}")
finally: srv.terminate(); srv.wait(30)
sys.exit(not good)
