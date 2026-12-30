import json,urllib.request,sys,time
B='http://127.0.0.1:%s'%(sys.argv[1] if len(sys.argv)>1 else 8123)
def post(b,path='/v1/chat/completions'):
    r=urllib.request.Request(B+path,json.dumps(b).encode(),{'Content-Type':'application/json'})
    try: return urllib.request.urlopen(r,timeout=120).read().decode()
    except urllib.error.HTTPError as e: return 'HTTP %d '%e.code+e.read().decode()
T=[{"type":"function","function":{"name":"get_weather","description":"查詢天氣","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]
base={'model':'muse-glimmer-1.5-30b','temperature':0,'max_tokens':300,'chat_template_kwargs':{'reasoning_effort':'low'}}
def show(n,x): print('==',n,x[:1500],'\n')
show('一般',post({**base,'messages':[{'role':'user','content':'說一句早安'}]}))
show('工具',post({**base,'messages':[{'role':'user','content':'台北未來 3 天天氣如何？'}],'tools':T}))
s=post({**base,'messages':[{'role':'user','content':'台北未來 3 天天氣如何？'}],'tools':T,'stream':True,'stream_options':{'include_usage':True}}); show('串流工具',s[-1500:])
show('logprobs',post({**base,'messages':[{'role':'user','content':'1+1=? 只答數字'}],'logprobs':True,'top_logprobs':2,'max_tokens':5}))
show('stop',post({**base,'messages':[{'role':'user','content':'從 1 數到 20，用逗號分隔'}],'stop':['7']}))
sc={'type':'object','properties':{'name':{'type':'string'},'age':{'type':'integer'},'tags':{'type':'array','items':{'enum':['a','b','c']},'minItems':2}},'required':['name','age','tags'],'additionalProperties':False}
show('schema',post({**base,'messages':[{'role':'user','content':'隨便給我一個人的資料，用條列說明'}],'response_format':{'type':'json_schema','json_schema':{'name':'p','schema':sc}}}))
show('json_object',post({**base,'messages':[{'role':'user','content':'介紹台灣的三座山'}],'response_format':{'type':'json_object'}}))
show('required',post({**base,'messages':[{'role':'user','content':'你好嗎？'}],'tools':T,'tool_choice':'required'}))
show('none',post({**base,'messages':[{'role':'user','content':'台北天氣如何？'}],'tools':T,'tool_choice':'none'}))
show('penalty',post({**base,'messages':[{'role':'user','content':'寫一句關於海的短詩'}],'repetition_penalty':1.1,'frequency_penalty':0.3,'temperature':0.8,'seed':5}))
show('錯誤1',post({**base,'messages':[{'role':'tool','content':'x'}]})); show('錯誤2',post({**base,'messages':[]})); show('錯誤3',post({**base,'model':'x','messages':[{'role':'user','content':'a'}]}))
show('tokenize',post({'model':'muse-glimmer-1.5-30b','messages':[{'role':'user','content':'說一句早安'}]},'/tokenize'))
for p in ('/health','/v1/models','/metrics'): print(p,urllib.request.urlopen(B+p).read().decode()[:1200],'\n')
