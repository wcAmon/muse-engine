# JSON schema 的對照資料：隨機產生 schema 與（可能被改壞的）文字，以 jsonschema 判斷是否合法（輸出 testdata/schemaref.jsonl）
import json, random, re, jsonschema
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
R = random.Random(3)
KEYS = ['name', 'age', 'a', 'ab', 'abc', '名稱', 'x"y', 'list', 'n1', 'n2']
def sch(d=0):
    c = R.choice(['object', 'object', 'array', 'string', 'number', 'integer', 'boolean', 'null', 'enum', 'const', 'anyOf', 'types', 'ref', 'any'] if d < 3 else ['string', 'number', 'integer', 'boolean', 'null', 'enum'])
    if c == 'object':
        ks = R.sample(KEYS, R.randint(0, 5)); s = {'type': 'object', 'properties': {k: sch(d+1) for k in ks}, 'additionalProperties': R.choice([False, False, True, {'type': 'integer'}])}
        s['required'] = [k for k in ks if R.random() < .6]; return s
    if c == 'array':
        s = {'type': 'array', 'items': sch(d+1)}
        if R.random() < .4: s['minItems'] = R.randint(0, 2)
        if R.random() < .4: s['maxItems'] = R.randint(2, 4)
        return s
    if c == 'string':
        s = {'type': 'string'}
        if R.random() < .3: s['minLength'] = R.randint(0, 3)
        if R.random() < .3: s['maxLength'] = R.randint(3, 6)
        return s
    if c == 'enum': return {'enum': R.sample(['red', 'green', 're', 1, 12, True, None, 'x"y', '中'], R.randint(1, 4))}
    if c == 'const': return {'const': R.choice(['k', 5, False, {'a': [1]}])}
    if c == 'anyOf': return {'anyOf': [sch(d+1) for _ in range(R.randint(1, 3))]}
    if c == 'types': return {'type': R.sample(['string', 'integer', 'null', 'boolean'], 2)}
    if c == 'ref': return {'$ref': '#/$defs/T'}
    if c == 'any': return {}
    return {'type': c}
def rnd(d=0):
    c = R.randint(0, 6 if d < 2 else 4)
    x = [None, R.randint(-99, 99), R.choice([1.5, -0.25, 1e30, 3e-7]), R.choice(['', 'a', '中文', 'q"\\\n', 'é', 'abcdefgh']), True, (lambda: [rnd(d+1) for _ in range(R.randint(0, 3))]), (lambda: {k: rnd(d+1) for k in R.sample(KEYS, R.randint(0, 3))})][c]
    return x() if callable(x) else x
def inst(s, root, d=0):
    if d > 6 or R.random() < .04: return rnd()
    if '$ref' in s: return inst(root['$defs']['T'], root, d+1)
    if 'const' in s: return s['const']
    if 'enum' in s: return R.choice(s['enum'])
    if 'anyOf' in s: return inst(R.choice(s['anyOf']), root, d+1)
    t = s.get('type')
    if isinstance(t, list): t = R.choice(t)
    if t == 'object':
        o = {}; ks = [k for k in s['properties'] if k in s['required'] or R.random() < .5]; R.shuffle(ks)
        for k in ks: o[k] = inst(s['properties'][k], root, d+1)
        if s['additionalProperties'] is not False and R.random() < .4: o['extra'] = 7
        return o
    if t == 'array': return [inst(s['items'], root, d+1) for _ in range(R.randint(s.get('minItems', 0), s.get('maxItems', 3)))]
    if t == 'string': return R.choice(['', 'a', 'abc', '中文字', 'q"\\\n', '\u0001x', 'abcdef'])
    if t == 'integer': return R.choice([0, -1, 10, 123456789])
    if t == 'number': return R.choice([0, -1.5, 1e21, 2.5e-9, 7])
    if t == 'boolean': return R.random() < .5
    if t == 'null': return None
    return rnd()
def exp_int(s, t):  # 整數寫成 1e30：jsonschema 算合法，限制解碼則刻意不允許這種寫法，不測
    return 'integer' in json.dumps(s) and re.search(r'\d[eE][+-]?\d', t)
out = open(ROOT + 'testdata/schemaref.jsonl', 'w'); nv = 0; N = 12000
for i in range(N):
    s = sch(); s = {'$defs': {'T': R.choice([{'type': 'string'}, {'type': 'object', 'properties': {'next': {'anyOf': [{'$ref': '#/$defs/T'}, {'type': 'null'}]}, 'v': {'type': 'integer'}}, 'required': ['next'], 'additionalProperties': False}])}, **s}
    x = inst(s, s); t = json.dumps(x, ensure_ascii=False, indent=R.choice([None, None, 2]), separators=R.choice([None, (',', ':')]))
    if R.random() < .4 and t:
        p = R.randrange(len(t)); t = R.choice([t[:p] + t[p+1:], t[:p] + R.choice('{}[]",:01a \n.-e\\') + t[p:], t[:p] + t[p+1:p+2] + t[p:p+1] + t[p+2:]])
    if exp_int(s, t): continue
    def nodup(p):
        k = [a for a, _ in p]
        if len(set(k)) != len(k): raise ValueError('dup')
        return dict(p)
    def bad_const(c): raise ValueError(c)
    try:
        v = json.loads(t, object_pairs_hook=nodup, parse_constant=bad_const, parse_float=lambda f: float(f) if not float(f).is_integer() or 'e' in f.lower() else float(f) + .5); jsonschema.Draft202012Validator(s).validate(v); ok = True
    except (ValueError, jsonschema.ValidationError): ok = False
    nv += ok; out.write(json.dumps({'schema': s, 'text': t, 'valid': ok}, ensure_ascii=False) + '\n')
print(N, 'valid', nv)
