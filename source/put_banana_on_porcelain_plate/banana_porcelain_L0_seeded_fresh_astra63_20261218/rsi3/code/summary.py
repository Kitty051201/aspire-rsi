import sys,json,pathlib
p=pathlib.Path
v=sys.argv[1]
s=json.load(open('status.json'))
result={}
for f in sorted(p(v).glob('series/*/development/state_*/evaluation.json')):
 a=json.load(f.open());result[a['development_case_index']]=[a['reason'],a['steps']]
print(v,result)
if s.get('version')==v:
 s.update(completed=sorted(result),untested=sorted(set(range(10))-set(result)),successful=[i for i,k in result.items() if k[0]=='success'],invalid=[i for i,k in result.items() if k[0] in ['technical_error','initialization_error']],consumed=result)
 s['failed']=sorted(set(result)-set(s['successful']+s['invalid']))
 json.dump(s,open('status.json','w'),indent=2)
