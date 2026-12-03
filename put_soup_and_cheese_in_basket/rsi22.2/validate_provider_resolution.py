from pathlib import Path
import os,subprocess,json,hashlib
b=Path(__file__).resolve().parent
repo=b.parent.parent/"ASPIRE"
launcher=b/"launcher_static_check.sh"
source=launcher.read_text()
embedded=source.split("<<'PY'\n",1)[1].split("\nPY\n)",1)[0]
resolver="/data20t/embodied/why/aspire/tools/python/cpython-3.11.18-linux-x86_64-gnu/bin/python3.11"
env={**os.environ,"PYTHONPATH":str(repo/"src"),"PYTHONDONTWRITEBYTECODE":"1"}
r=subprocess.run([resolver,"-B","-",str(repo),"2","sam3,contact_graspnet,pyroki,curobo"],input=embedded,text=True,capture_output=True,env=env,timeout=60)
assert r.returncode==0,r.stderr
rows=[]
for line in r.stdout.strip().splitlines():
 name,venv,module,port,gpu,concurrency=line.split("|")
 executable=repo/venv/"bin/python"
 assert executable.is_file() and os.access(executable,os.X_OK),str(executable)
 rows.append(dict(name=name,interpreter=str(executable),module=module,port=int(port),gpu=gpu,concurrency=int(concurrency),service_command=[str(executable),"-m",module,"--port",port]))
assert {x["name"]:x["port"] for x in rows}=={"sam3":8334,"contact_graspnet":8335,"pyroki":8336,"curobo":8338}
curobo=next(x for x in rows if x["name"]=="curobo")
assert curobo["module"]=="rsi22_2_curobo_service"
assert subprocess.run(["bash","-n",str(launcher)],capture_output=True).returncode==0
check="import fastapi; import rsi22_2_curobo_service as m; from cap_harness.providers.curobo import service; print(m.__file__); print(service.__file__); print(fastapi.__file__)"
env.update(PYTHONPATH=str(b)+":"+str(repo/"src"),CAP_HARNESS_CUROBO_PANDA_CONFIG=str(b/"panda_collision.yml"),CAP_HARNESS_CUROBO_DISABLE_COLLISION="0",CUDA_VISIBLE_DEVICES="")
r=subprocess.run([curobo["interpreter"],"-B","-c",check],capture_output=True,text=True,env=env,cwd=repo,timeout=60)
assert r.returncode==0,r.stderr
result={"embedded_resolver":"executed exact embedded Python only; no provider startup","resolver_interpreter":resolver,"providers":rows,"bash_syntax":"passed","curobo_import":"passed","import_stdout":r.stdout,"simulation_started":False,"services_started":False,"dependencies_installed":False}
(b/"provider_static_validation.json").write_text(json.dumps(result,indent=2)+"\n")
p=b/"RSI22_2_provenance.json";v=json.loads(p.read_text());v["validation"]["service_environment_curobo_import"]=True;v["validation"]["all4_actual_embedded_provider_resolution"]=True;v["validation"]["provider_validation_file"]="provider_static_validation.json";p.write_text(json.dumps(v,indent=2)+"\n")
print(json.dumps(result,indent=2))
