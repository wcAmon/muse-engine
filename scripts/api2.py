# 補測：影像續接、壞圖、並行、取消、keep-alive、chunked
import json, http.client, time, threading, socket, sys
from imgapi import *
P = 8123; ok = bad = 0
def check(n, c, x=''):
    global ok, bad; ok += bool(c); bad += not c; print(('通過 ' if c else '★失敗 ') + n, str(x)[:200].replace('\n', ' '))
B = dict(model='muse-glimmer-1.5-30b', temperature=0, max_tokens=60, reasoning_effort='low')
def cached(d): return d['usage']['prompt_tokens_details']['cached_tokens']
# 影像續接：第二輪應該整段命中，不必重新編碼
m = msg('用一句話描述這張圖。', 'shot.png'); s, d, t = post(P, '/v1/chat/completions', dict(B, messages=m)); a = d['choices'][0]['message']; m2 = m + [{'role': 'assistant', 'content': a['content'] or '圖。'}, {'role': 'user', 'content': '天空是什麼顏色？'}]
s, d, t = post(P, '/v1/chat/completions', dict(B, messages=m2)); check('影像續接快取', cached(d) > 1300, (cached(d), d['usage']['prompt_tokens'], '%.2fs' % t, d['choices'][0]['message']['content']))
s, d, t = post(P, '/v1/chat/completions', dict(B, messages=msg('這兩張圖是同一個場景嗎？簡短回答。', 'j_exif6.jpg', 'w_big.webp'))); check('兩張圖', s == 200 and d['usage']['prompt_tokens'] > 1500, d['choices'][0]['message']['content'])
s, d, t = post(P, '/v1/chat/completions', dict(B, messages=msg('兩張圖一樣嗎？', 'p_rgb.png', 'p_rgb.png'))); check('同圖兩次', s == 200, d['choices'][0]['message']['content'])
im = lambda u: [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': u}}, {'type': 'text', 'text': '?'}]}]
for n, u in (('http 網址', 'https://example.com/a.png'), ('壞 base64', 'data:image/png;base64,@@@@'), ('不是圖', 'data:image/png;base64,aGVsbG8gd29ybGQgaGVsbG8gd29ybGQ='), ('截斷的 PNG', url('p_rgb.png')[:5000]), ('缺少 base64', 'data:image/png,abc')):
    s, d, t = post(P, '/v1/chat/completions', dict(B, messages=im(u))); check(n + ' 回 400', s == 400, d['error']['message'])
s, d, t = post(P, '/tokenize', dict(model='muse-glimmer-1.5-30b', messages=msg('x', 'shot.png'))); check('tokenize 沒有負值', min(d['tokens']) >= 0 and d['tokens'].count(200092) == 1196, d['count'])
# 工具與格式限制（曾被註解蓋掉的那段）
T = [{'type': 'function', 'function': {'name': 'get_weather', 'description': '查天氣', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]; q = [{'role': 'user', 'content': '你好，請自我介紹。'}]; w = [{'role': 'user', 'content': '台北天氣如何？'}]
s, d, t = post(P, '/v1/chat/completions', dict(B, messages=q, tools=T, tool_choice='required', max_tokens=300)); c = d['choices'][0]; check('required 一定呼叫', c['finish_reason'] == 'tool_calls', c['message'].get('tool_calls'))
s, d, t = post(P, '/v1/chat/completions', dict(B, messages=q, tools=T, tool_choice={'type': 'function', 'function': {'name': 'get_weather'}}, max_tokens=300)); c = d['choices'][0]; check('指定工具', c['finish_reason'] == 'tool_calls', c['message'].get('tool_calls'))
s, d, t = post(P, '/v1/chat/completions', dict(B, messages=w, tools=T, tool_choice='none', max_tokens=300)); c = d['choices'][0]; check('none 不呼叫', c['finish_reason'] == 'stop' and c['message']['content'] and not c['message'].get('tool_calls'), c['message']['content'])
s, d, t = post(P, '/v1/chat/completions', dict(B, messages=w, tools=T, max_tokens=300)); c = d['choices'][0]; check('auto 會呼叫', c['finish_reason'] == 'tool_calls', c['message'].get('tool_calls'))
sc = {'type': 'object', 'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}, 'tags': {'type': 'array', 'items': {'enum': ['a', 'b']}, 'minItems': 2, 'maxItems': 3}}, 'required': ['name', 'age', 'tags'], 'additionalProperties': False}
s, d, t = post(P, '/v1/chat/completions', dict(B, messages=[{'role': 'user', 'content': '隨便產生一個人的資料'}], response_format={'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': sc}}, max_tokens=400)); x = d['choices'][0]['message']['content']
try: o = json.loads(x); check('json_schema', set(o) == {'name', 'age', 'tags'} and isinstance(o['age'], int) and 2 <= len(o['tags']) <= 3, x)
except Exception as e: check('json_schema', False, x)
s, d, t = post(P, '/v1/chat/completions', dict(B, messages=[{'role': 'user', 'content': '列出三種水果，用 JSON'}], response_format={'type': 'json_object'}, max_tokens=400)); x = d['choices'][0]['message']['content']
try: json.loads(x); check('json_object', True, x)
except Exception: check('json_object', False, x)
# keep-alive：同一條連線連續三個請求；chunked 上傳
c = http.client.HTTPConnection('127.0.0.1', P, timeout=60); r = []
for i in range(3): c.request('POST', '/v1/chat/completions', json.dumps(dict(B, messages=[{'role': 'user', 'content': '說數字 %d' % i}], max_tokens=20)), {'Content-Type': 'application/json'}); x = c.getresponse(); r.append((x.status, len(x.read())))
check('keep-alive', all(a == 200 for a, _ in r), r)
def gen():
    b = json.dumps(dict(B, messages=[{'role': 'user', 'content': '嗨'}], max_tokens=20)).encode()
    for i in range(0, len(b), 17): yield b[i:i + 17]
c.request('POST', '/v1/chat/completions', gen(), {'Content-Type': 'application/json', 'Transfer-Encoding': 'chunked'}, encode_chunked=True); x = c.getresponse(); check('chunked 上傳', x.status == 200, x.read()[:80])
# 並行：6 個請求同時（上限 4 個執行中），結果要和單獨跑的一致
qs = ['用一句話介紹%s。' % x for x in ('台北', '東京', '巴黎', '紐約', '倫敦', '柏林')]; one = [post(P, '/v1/chat/completions', dict(B, messages=[{'role': 'user', 'content': q}]))[1]['choices'][0]['message'] for q in qs]; res = [None] * 6
def go(i): res[i] = post(P, '/v1/chat/completions', dict(B, messages=[{'role': 'user', 'content': qs[i]}]))[1]['choices'][0]['message']
t = time.time(); th = [threading.Thread(target=go, args=(i,)) for i in range(6)]; [x.start() for x in th]; [x.join() for x in th]; same = sum((a['content'], a['reasoning']) == (b['content'], b['reasoning']) for a, b in zip(one, res)); check('6 個並行請求', all(res) and all((r['content'] or r['reasoning']) for r in res), '與單獨執行相同 %d/6，%.1f 秒' % (same, time.time() - t))
# 一次輸出超過 4,096 個 token（drafter 環的長度）之後，下一輪回到 prompt 結尾附近接著算
m = [{'role': 'user', 'content': '從 1 數到 2000，每行一個數字，不要省略，不要其他文字。'}]; s, d, t = post(P, '/v1/chat/completions', dict(B, messages=m, max_tokens=6000)); n = d['usage']['completion_tokens']
m += [{'role': 'assistant', 'content': '好了。'}, {'role': 'user', 'content': '用一句話說說你剛才做了什麼。'}]; s, d, t = post(P, '/v1/chat/completions', dict(B, messages=m, max_tokens=200)); check('長輸出後回退再續接', s == 200 and n > 4200 and cached(d) > 30 and d['usage']['completion_tokens'] > 5, (n, cached(d), d['choices'][0]['message']['content']))
# 取消：串流到一半斷線，伺服器應立刻停止
b = json.dumps(dict(B, messages=[{'role': 'user', 'content': '寫一篇三千字的文章'}], max_tokens=4000, stream=True)).encode(); k = socket.create_connection(('127.0.0.1', P)); k.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(b) + b); time.sleep(1.5); k.recv(4096); k.close(); time.sleep(.8)
c = http.client.HTTPConnection('127.0.0.1', P); c.request('GET', '/metrics'); mt = c.getresponse().read().decode(); run = [l for l in mt.splitlines() if l.startswith('vllm:num_requests_running')][0]; check('斷線即取消', run.endswith(' 0'), run)
print('通過 %d，失敗 %d' % (ok, bad))
