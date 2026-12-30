# 從 vLLM 取對照資料（testdata/ref_*.txt）：每段文字的 token 與每個位置的 top-20 logprob。用法：python3 scripts/mkref.py <vLLM 的 port> <模型名> [輸出目錄]
import json,urllib.request,sys,os
PORT,NAME=sys.argv[1:3]; OUT=sys.argv[3] if len(sys.argv)>3 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/testdata'
def post(p,b):
    r=urllib.request.Request(f'http://127.0.0.1:{PORT}'+p,json.dumps(b).encode(),{'Content-Type':'application/json'})
    return json.loads(urllib.request.urlopen(r,timeout=300).read())
texts={
 'zh':[{"role":"user","content":"請用三句話介紹台灣的夜市文化。"},{"role":"assistant","content":"台灣的夜市是庶民生活的縮影，從傍晚開始攤販便陸續擺開，空氣中瀰漫著鹽酥雞、蚵仔煎與臭豆腐的香氣。人們在擁擠的人潮中邊走邊吃，順便玩套圈圈、撈金魚等遊戲。對許多人而言，逛夜市不只是為了填飽肚子，更是與家人朋友相聚、感受在地人情味的重要時光。"}],
 'code':[{"role":"user","content":"Write a Python function that merges overlapping intervals."},{"role":"assistant","content":"```python\ndef merge_intervals(intervals):\n    \"\"\"Merge overlapping intervals.\"\"\"\n    if not intervals:\n        return []\n    intervals.sort(key=lambda x: x[0])\n    merged = [intervals[0]]\n    for start, end in intervals[1:]:\n        last_end = merged[-1][1]\n        if start <= last_end:\n            merged[-1][1] = max(last_end, end)\n        else:\n            merged.append([start, end])\n    return merged\n```\n\nThis runs in O(n log n) time because of the sort, and uses O(n) extra space for the output list."}],
}
src=open('/usr/lib/python3.12/argparse.py').read()
texts['long']=[{"role":"user","content":"Explain this file:\n\n"+src[:14000]}]
for k,m in texts.items():
    t=post('/tokenize',{"model":NAME,"messages":m,"add_generation_prompt":False})['tokens']
    r=post('/v1/completions',{"model":NAME,"prompt":t,"max_tokens":1,"temperature":0,"prompt_logprobs":20})
    pl=r['choices'][0]['prompt_logprobs']
    with open(f'{OUT}/ref_{k}.txt','w') as f:
        f.write(f"{len(t)}\n"+' '.join(map(str,t))+'\n')
        for i in range(1,len(t)):
            e=sorted(((int(a),b['logprob'],b['rank']) for a,b in pl[i].items()),key=lambda x:x[2])
            f.write(f"{len(e)} "+' '.join(f"{a} {b:.6f}" for a,b,_ in e)+'\n')
    print(k,len(t))
