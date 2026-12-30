# 對話模板的對照資料：以 transformers 套用原本的 jinja 模板，並附上切好的 token。用法：python chatref.py（輸出 testdata/chatref.jsonl）
import json, random, copy
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import render_jinja_template
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
tpl = open(ROOT + 'models/muse-glimmer-1.5-30b-nvfp4-uncensored/chat_template.jinja').read()
tk = Tokenizer.from_file(ROOT + 'models/muse-glimmer-1.5-30b-nvfp4-uncensored/tokenizer.json')
R = random.Random(11)
W = ['你好', 'Hello world', '<|eot|>', '<|start|>assistant', '<image>', '<video>', '<', '&', '"quoted"', "it's", '\n', '\r\n', '\t', '  ', '{"a": 1}', 'reasoning effort', 'Reasoning Effort: high', 'REASONING EFFORT', 'Reasoning strength: 9.', '\u00a0', '😀', '\\', '\\n', '\x01', '</atem:invoke>', 'a<b>c', '：', '']
def txt(k=5): return ''.join(R.choice(W) for _ in range(R.randint(0, k)))
def val(d=0):
    c = R.randint(0, 9 if d < 2 else 6)
    x = [None, True, False, R.randint(-10**R.randint(1, 25), 10**12), R.choice([0.1, 1e5, 1.5e-7, 1e16, 123456789.125, -0.0, 3.0, 1e22, 2.5e300, 1e-4, 0.00012345]), txt(), txt(2), (lambda: [val(d+1) for _ in range(R.randint(0, 3))]), (lambda: {txt(2) or 'k': val(d+1) for _ in range(R.randint(0, 3))}), 'x'][c]
    return x() if callable(x) else x
def tool(i):
    f = {'name': R.choice(['get_weather', 'Bash', 'read-file', 'a.b', 'x"y'])+str(i)}
    if R.random() < .8: f['description'] = txt() if R.random() < .9 else None
    if R.random() < .85: f['parameters'] = R.choice([{}, None, {'type': 'object', 'properties': {'city': {'type': 'string', 'description': txt()}, 'n': {'type': 'integer', 'minimum': 0.5}}, 'required': ['city']}, {'type': 'object', 'properties': {}, 'additionalProperties': False}, {'type': 'object', 'additionalProperties': True, 'properties': {'x': val()}}])
    if R.random() < .05: f['defer_loading'] = True
    return {'type': 'function', 'function': f}
def content():
    r = R.random()
    if r < .6: return txt(8)
    if r < .65: return None
    return [{'type': 'text', 'text': txt()} if R.random() < .8 else {'type': 'image_url', 'image_url': {'url': 'data:x'}} for _ in range(R.randint(0, 4))]
def norm(ms):  # vLLM 的正規化
    out = []
    for m in copy.deepcopy(ms):
        c = m.get('content')
        if c is None: c = []
        elif isinstance(c, str): c = [{'type': 'text', 'text': c}]
        c = [p if p['type'] == 'text' else {'type': 'image'} for p in c]; x = {'role': m['role'], 'content': c}
        if m['role'] == 'tool':
            if all(p['type'] == 'text' for p in c): x['content'] = '\n'.join(p['text'] for p in c)
            if 'tool_call_id' in m: x['tool_call_id'] = m['tool_call_id']
        if 'name' in m: x['name'] = m['name']
        if m['role'] == 'assistant':
            if m.get('tool_calls'):
                x['tool_calls'] = m['tool_calls']
                for t in x['tool_calls']:
                    a = t['function'].get('arguments')
                    try: a = json.loads(a) if isinstance(a, str) and a else a
                    except ValueError: a = {}
                    t['function']['arguments'] = a if isinstance(a, dict) else {}
            if m.get('reasoning') is not None: x['reasoning'] = x['reasoning_content'] = m['reasoning']
        out.append(x)
    return out
out = open(ROOT + 'testdata/chatref.jsonl', 'w'); errs = 0
for n in range(3000):
    ms = []; ids = []
    if R.random() < .7: ms.append({'role': R.choice(['system', 'developer']), 'content': content()})
    for _ in range(R.randint(1, 8)):
        r = R.choice(['user', 'user', 'assistant', 'assistant', 'tool', 'system'])
        m = {'role': r, 'content': content()}
        if r == 'assistant':
            if R.random() < .5: m['reasoning'] = txt()
            if R.random() < .5:
                m['tool_calls'] = []
                for _ in range(R.randint(0, 3)):
                    i = 'call_%d' % len(ids); nm = R.choice(['Bash', 'get_weather', 'a.b', 'n&"m']); ids.append(i)
                    a = {R.choice(['city', 'k"', 'cmd', 'n']) + str(k): val() for k in range(R.randint(0, 4))}
                    m['tool_calls'].append({'id': i, 'type': 'function', 'function': {'name': nm, 'arguments': json.dumps(a, ensure_ascii=R.random() < .5) if R.random() < .95 else R.choice(['', '{bad', '[1]', '3'])}})
        if r == 'tool':
            if R.random() < .3: m['name'] = R.choice(['Bash', 'x\ny'])
            if ids and R.random() < .95: m['tool_call_id'] = R.choice(ids)
            elif 'name' not in m: m['name'] = 'fallback'
        ms.append(m)
    ts = [tool(i) for i in range(R.randint(0, 3))] if R.random() < .6 else None
    kw = {'reasoning_effort': R.choice(['low', 'medium', 'high', 'xhigh']), 'current_date': '2026-12-24'}
    sch = {'type': 'object', 'properties': {'a': {'type': 'number', 'x': txt()}}} if R.random() < .1 else None
    if sch: kw['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': sch}}
    gen = R.random() < .9
    try: t = render_jinja_template(conversations=[norm(ms)], tools=copy.deepcopy(ts), chat_template=tpl, add_generation_prompt=gen, bos_token='<|begin_of_text|>', **kw)[0][0]
    except Exception as e: t = 'ERR ' + str(e)[:200]; errs += 1
    out.write(json.dumps({'messages': ms, 'tools': ts, 'effort': kw['reasoning_effort'], 'date': kw['current_date'], 'schema': sch, 'gen': gen, 'text': t, 'ids': [] if t.startswith('ERR') else tk.encode(t, add_special_tokens=False).ids}, ensure_ascii=R.random() < .5) + '\n')
print('errors', errs)
