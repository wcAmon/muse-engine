# 產生長文字的 token 檔（測試快照、回退、樹狀解碼用）：Python 標準函式庫的原始碼。用法：python3 scripts/mklong.py [token 數] [輸出檔]
import os, sys
from tokenizers import Tokenizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000; out = sys.argv[2] if len(sys.argv) > 2 else ROOT + f'testdata/long{n // 1000}k.txt'
t = Tokenizer.from_file(ROOT + 'models/muse-glimmer-1.5-30b-nvfp4-uncensored/tokenizer.json'); ids = [t.token_to_id('<|begin_of_text|>')]; D = os.path.dirname(os.__file__) + '/'
for f in ('typing', 'argparse', 'subprocess', 'tarfile', 'inspect', 'doctest', 'zipfile/__init__', 'locale', 'ast', 'pickle', 'turtle', 'datetime', '_pydecimal', 'ipaddress'):
    if len(ids) < n and os.path.exists(D + f + '.py'): ids += t.encode(open(D + f + '.py', encoding='utf-8').read(), add_special_tokens=False).ids
if len(ids) < n: sys.exit(f'文字不夠長：只有 {len(ids)} 個 token')
open(out, 'w').write(' '.join(map(str, ids[:n])) + '\n'); print(out, n)
