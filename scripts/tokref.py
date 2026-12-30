# tokenizer 的對照資料：以 HF tokenizers 切原始碼、說明文件與隨機字串（輸出 testdata/tokref.jsonl）
import json, random, sys, glob, unicodedata
from tokenizers import Tokenizer
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
t = Tokenizer.from_file(ROOT + 'models/muse-glimmer-1.5-30b-nvfp4-uncensored/tokenizer.json')
R = random.Random(5); out = open(ROOT + 'testdata/tokref.jsonl', 'w'); n = 0
def put(s):
    global n
    s = s.encode('utf-8', 'ignore').decode('utf-8'); out.write(json.dumps({'text': s, 'ids': t.encode(s, add_special_tokens=False).ids}, ensure_ascii=False) + '\n'); n += 1
# 真實文件（專案內程式與說明、PTX 文件）
fs = glob.glob(ROOT + 'src/*') + glob.glob(ROOT + 'tests/*') + glob.glob(ROOT + 'scripts/*.py') + glob.glob(ROOT + '*.md') + [f for f in sys.argv[1:] if f]  # 可再給其他文字檔
for f in fs:
    s = open(f, encoding='utf-8', errors='ignore').read()[:400000]
    for i in range(0, len(s), 3000): put(s[i:i+3000])
real = n
# 隨機拼接
pieces = ["'s", "'S", "'ſ", "'T", "'re", "'RE", "'Ve", "'m", "'LL", "'d", "'x", "’s", ' ', '  ', '\t', '\n', '\r\n', '\r', '\n\n', '\u00a0', '\u3000', '\u200b', '\u2028', '\x85', '\x1c', '\x1f', '\x0b', '\x0c', '/', '//', '.', '...', '!!', '#', '_', '-', '——', '，', '。', '「', '」', 'a', 'B', 'Hello', 'HELLO', 'helloWorld', 'iPhone', 'XMLHttp', 'ǅ', 'ʰ', 'é', 'e\u0301', '\u0301', 'ß', 'İ', 'ı', '中', '中文字', '台灣', 'の', 'カタカナ', '한국어', 'हिन्दी', 'العربية', 'עברית', 'ไทย', '1', '12', '123', '1234', '１２', '²', '½', 'Ⅷ', '٣', '😀', '👩‍👩‍👧', '🇹🇼', '\ufe0f', '\u200d', '<|', '|>', '<|eot|>', '<|start|>', '<|message|>', '<|patch|>', '<|x|>', '<', '>', '{"a": 1}', '    ', '\n    ', ' \n', '\n ', ' \n \n x', '\x00', '\x7f', '€', '∑', '→', '\ud7a3', '\U00020000', '\U0001f9d1', '\u0378', '\ue000', '\ufffd']
for _ in range(30000): put(''.join(R.choice(pieces) for _ in range(R.randint(1, 14))))
# 隨機碼位（各區段）
rng = [(0, 0x250), (0x250, 0x3000), (0x3000, 0xa000), (0xa000, 0xd800), (0xe000, 0x10000), (0x10000, 0x20000), (0x1f300, 0x1fb00)]
for _ in range(20000):
    s = ''
    for _ in range(R.randint(1, 20)): a, b = R.choice(rng); s += chr(R.randrange(a, b))
    put(s)
print(n, real)
