#!/usr/bin/env python3
"""全部的正確性檢查，自動判定是否通過。用法：python3 scripts/test_all.py [cpu] [gpu] [api]（預設全部）

cpu：tokenizer、對話模板、JSON schema、圖片解碼、取樣統計、圖片模糊測試（不需要 GPU）
gpu：tensor core 指令、注意力、快照／回退、視覺編碼器、與 vLLM logprob 對照、樹狀解碼、與 f32 精確注意力對照（每項各載入一份模型，約 17 GB，依空閒記憶體決定同時跑幾項）
api：在 port 8123 啟動伺服器，測工具呼叫、schema、圖片、並行、取消與 12.6 萬 token 的長對話
各項的完整輸出在 build/test/<名稱>.txt。"""
import concurrent.futures as cf, os, re, subprocess, sys, time, urllib.request
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.dont_write_bytecode = True; os.makedirs('build/test', exist_ok=True)
M = 'models/muse-glimmer-1.5-30b-nvfp4-uncensored'; TK = M + '/tokenizer.json'; PORT = 8123; F = lambda p, s: [float(x) for x in re.findall(p, s)]

def ok(rc, s): return rc == 0, ''
def image2(rc, s):  # 這四張我們刻意與 PIL 不同：16 位元灰階取高位元組（PIL 會飽和成全白），2 位元灰階的透明色依規格處理
    bad = {l.split()[0] for l in s.splitlines() if '★' in l}; return bad <= {'a0_g16.png', 'a1_g16.png', 'a0_gtr2.png', 'a1_gtr2.png'}, f'{len(bad)} 張已知差異'
def sample(rc, s): return rc == 0 and '異常 0' in s, s.strip().splitlines()[-1]
def mma(rc, s): e = [l for l in s.splitlines() if '相對誤差' in l and 'OK' not in l]; return rc == 0 and not e and not re.search(r'錯 [1-9]', s), f"{s.count('OK')} 組相符"
def attn(lim): 
    def f(rc, s): e = F(r'整體 ([\d.]+)', s); return rc == 0 and len(e) > 0 and max(e) <= lim, f'與 float64 的相對誤差最大 {max(e, default=9):.4f}（上限 {lim}）'
    return f
def session(rc, s): r = re.findall(r'(\S+ vs \S+)\s+top-64 相同 (\d+)/64', s); return rc == 0 and len(r) >= 4 and all(n == '64' for _, n in r) and '相同 1' in s and '★' not in s and '回退後接著解碼' in s, f'{len(r)} 項逐位元相同'
def vit(rc, s): a = F(r'l24 +餘弦相似度 平均 ([\d.]+)', s); return rc == 0 and len(a) > 0 and min(a) > .9995 and 'NaN' not in s, f'第 24 層餘弦相似度最低 {min(a, default=0):.5f}'
def logits(rc, s): d = [a - b for a, b in zip(F(r'：NLL ([\d.]+)（', s), F(r'同位置 vLLM ([\d.]+)', s))]; return rc == 0 and len(d) > 0 and max(map(abs, d)) < .045 and not re.search(r'溢出 [1-9]', s), f'NLL 與 vLLM 的差 {min(d, default=9):+.3f}～{max(d, default=9):+.3f}'
def tree(rc, s): a = F(r'平均 \|差\| ([\d.]+)', s); return rc == 0 and len(a) > 0 and max(a) < .25, f'樹狀與一般解碼的 |Δlogp| 平均 {max(a, default=9):.3f}'
def exact(rc, s): a = F(r'本引擎 \d+ − 精確 896 +NLL 差 ([+-][\d.]+)', s); return rc == 0 and len(a) == 2 and max(map(abs, a)) < .03, 'NLL 差 ' + '、'.join(f'{x:+.4f}' for x in a)
def api2(rc, s): return rc == 0 and '失敗 0' in s, s.strip().splitlines()[-1] if s.strip() else ''
def e2e(rc, s): m = re.search(r'密碼答對 (\d)/7', s); return rc == 0 and bool(m) and m[1] == '7', '；'.join(re.findall(r'TTFT [\d.]+ 秒（\d+ tok/s）|密碼答對 \d/7|續接平均.*', s))

R = lambda *n: ' '.join(f'testdata/ref_{x}.txt' for x in n)
CPU = [('tokenizer', f'build/test_tok {TK} testdata/tokref.jsonl', ok), ('對話模板', 'build/test_chat testdata/chatref.jsonl', ok), ('對話模板的 token', f'build/test_chat testdata/chatref.jsonl {TK}', ok), ('JSON schema', 'build/test_schema testdata/schemaref.jsonl', ok),
       ('圖片解碼', 'build/test_image testdata/vit/in testdata/vit/out', ok), ('圖片解碼（罕見格式）', 'build/test_image testdata/vit/in2 testdata/vit/out2', image2), ('圖片模糊測試', f'build/fuzz_image testdata/vit/in 15 {int(time.time()) % 10000}', ok), ('取樣統計', 'build/test_sample', sample)]
GPU = [('與精確注意力對照（中文）', f'build/test_exact {R("xzh1")}', exact), ('與精確注意力對照（程式）', f'build/test_exact {R("xcpp")}', exact), ('與 vLLM 對照（中文）', f'build/test_logits 32 64 96 128 512 896 {R("xzh1", "xzh2")}', logits), ('與 vLLM 對照（英文、程式）', f'build/test_logits 32 64 96 128 512 896 {R("xen", "xcode")}', logits),
       ('快照、分叉、回退', 'ATTN_SPLITS=1 build/test_session testdata/long20k.txt', session), ('視覺編碼器', f'build/test_vit {M} testdata/vit/out shot.png tall.png wide.png j_small.jpg', vit)] + [(f'樹狀解碼（{t}）', f'build/test_tree testdata/long20k.txt 2100 2600 64 {t}', tree) for t in ('16 pf', '96 pf', '64 nopf')] + [
       ('tensor core 指令', 'build/test_mma', mma), ('全域層注意力', 'build/bench_attn 0,100,5000 1,16,100,512 check', attn(.06)), ('視窗層注意力', 'build/bench_attn 0,100,5000 1,16,100,512 check swa', attn(.002))]
API = [('API 基本功能', f'python3 scripts/api.py {PORT}', ok), ('API 影像／並行／取消', 'python3 scripts/api2.py', api2), ('12.6 萬 token 長對話', f'python3 scripts/e2e.py {PORT} long', e2e)]

res = []; skip = []  # 公開的 repo 不含全部測試資料，缺檔的項目略過
def one(t):
    n, cmd, f = t; a = time.time(); lack = [x for x in re.findall(r'testdata/[\w./]+', cmd) + ['testdata/vit/in'] * ('api2' in cmd) if not os.path.exists(x)]
    if lack: skip.append(n); print(f'略過 {n}：缺 {"、".join(lack)}', flush=True); return
    p = subprocess.run(['bash', '-c', cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}); s = p.stdout.decode(errors='replace')
    open('build/test/' + re.sub(r'[ ／（）、,]+', '_', n) + '.txt', 'w').write(s); good, note = f(p.returncode, s); res.append(good); print(f"{'通過' if good else '★失敗'} {n}（{time.time() - a:.0f} 秒）{note}", flush=True)
def group(ts, k):
    with cf.ThreadPoolExecutor(k) as ex: list(ex.map(one, ts))

want = set(sys.argv[1:]) or {'cpu', 'gpu', 'api'}; t0 = time.time()
b = sorted({re.search(r'build/\w+', c)[0] for _, c, _ in (CPU if 'cpu' in want else []) + (GPU if 'gpu' in want else [])}) + (['build/muse-server'] if 'api' in want else [])
if subprocess.run(['make', '-s', f'-j{os.cpu_count() // 2}'] + b, stdout=subprocess.DEVNULL).returncode: sys.exit('編譯失敗')
free = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0]) if want & {'gpu', 'api'} else 0
if want & {'gpu', 'api'} and free < 24000: sys.exit(f'GPU 只剩 {free} MiB，至少要 24000')
with cf.ThreadPoolExecutor(2) as ex:  # CPU 與 GPU 的測試互不相干，同時進行
    list(ex.map(lambda x: group(*x), ([(CPU, 8)] if 'cpu' in want else []) + ([(GPU, max(1, min(3, free // 24000)))] if 'gpu' in want else [])))
if 'api' in want:
    log = open('build/test/server.txt', 'w'); srv = subprocess.Popen(['build/muse-server', '--port', str(PORT)], stdout=log, stderr=log)
    try:
        for _ in range(300):
            if srv.poll() is not None: sys.exit('伺服器沒有啟動，見 build/test/server.txt')
            try: urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=1); break
            except OSError: time.sleep(.2)
        group(API, 1)
    finally: srv.terminate(); srv.wait(30)
print(f'{len(res)} 項，失敗 {res.count(False)}，略過 {len(skip)}，{time.time() - t0:.0f} 秒'); sys.exit(res.count(False) > 0)
