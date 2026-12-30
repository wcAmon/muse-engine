# 影像輸入測試：同一張圖同一個問題，分別送給列出的每個伺服器。用法：python3 scripts/imgapi.py 8123[,其他 port]
import json, http.client, base64, time, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
S = ROOT + 'testdata/vit/in/'
MT = {'png': 'image/png', 'jpg': 'image/jpeg', 'gif': 'image/gif', 'webp': 'image/webp'}
def url(f, d=S): return 'data:%s;base64,%s' % (MT[f.rsplit('.', 1)[1]], base64.b64encode(open(d + f, 'rb').read()).decode())
def post(port, path, body, timeout=120):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout); t = time.time(); c.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'}); r = c.getresponse(); d = r.read(); return r.status, json.loads(d), time.time() - t
def stream(port, body, timeout=120):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout); t = time.time(); c.request('POST', '/v1/chat/completions', json.dumps(dict(body, stream=True, stream_options={'include_usage': True})), {'Content-Type': 'application/json'}); r = c.getresponse(); first = None; txt = rs = ''; u = None
    if r.status != 200: return r.status, r.read()[:300], None, None, None
    for l in r:
        if not l.startswith(b'data: ') or l.strip() == b'data: [DONE]': continue
        o = json.loads(l[6:]); u = o.get('usage') or u
        for ch in o.get('choices', []):
            d = ch['delta']; x = (d.get('content') or '') + (d.get('reasoning') or '')
            if x and first is None: first = time.time() - t
            txt += d.get('content') or ''; rs += d.get('reasoning') or ''
    return 200, txt, rs, first, u
def msg(q, *fs): return [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url(f)}} for f in fs] + [{'type': 'text', 'text': q}]}]
if __name__ == '__main__':
    ports = [int(x) for x in sys.argv[1].split(',')]
    for f, q in (('shot.png', '這張截圖裡是什麼畫面？列出你看到的主要文字。'), ('j_ss2.jpg', '描述這張圖。'), ('w_alpha.webp', '描述這張圖的顏色與內容。'), ('big.jpg', '描述這張圖。'), ('tall.png', '描述這張圖。')):
        for p in ports:
            b = dict(model='muse-glimmer-1.5-30b', messages=msg(q, f), max_tokens=220, temperature=0, reasoning_effort='low'); s, tk, _ = post(p, '/tokenize', b); st, txt, rs, first, u = stream(p, b)
            print('==', f, p, 'token', tk.get('count'), '首字 %.0f ms' % (first * 1000) if first else st, u and u['prompt_tokens'], '|', (str(txt) or '（推理）' + (rs or ''))[:330].replace('\n', ' '))
