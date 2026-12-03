import pathlib,subprocess,time,socket,urllib.request,urllib.error,json,os,signal
r=pathlib.Path('/data20t/embodied/why/aspire');state=r/'deploy/provider_smoke.json'
report={'status':'starting','ports':{},'formal_rsi_started':False}
def save():state.write_text(json.dumps(report,indent=2))
for port in [8114,8115,8116,8118]:
 s=socket.socket();occupied=s.connect_ex(('127.0.0.1',port))==0;s.close()
 if occupied:raise RuntimeError(f'port {port} occupied')
subprocess.run([str(r/'envs/deploy/bin/python'),str(r/'deploy/write_profile.py'),'6'],check=True)
f=(r/'logs/verify_provider_supervisor.log').open('w')
p=subprocess.Popen(['bash','-lc',f'source {r}/env.sh; cd {r}/ASPIRE; exec bash scripts/supervise_services.sh --profile why-rtx4090 --providers sam3,contact_graspnet,pyroki,curobo --log-dir {r}/logs/providers --ready-timeout 600'],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
try:
 save();end=time.time()+700
 while time.time()<end:
  if p.poll() is not None:raise RuntimeError(f'supervisor exited {p.returncode}')
  for port in [8114,8115,8116,8118]:
   if str(port) in report['ports']:continue
   try:
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/openapi.json',timeout=2) as response:data=json.load(response)
    report['ports'][str(port)]={'status':'ready','routes':list(data.get('paths',{}))};save()
   except Exception:pass
  if len(report['ports'])==4:break
  time.sleep(3)
 else:raise RuntimeError('provider readiness timeout')
 report['status']='checking_functions';save()
 def post(port,route,data):
  req=urllib.request.Request(f'http://127.0.0.1:{port}{route}',data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
  try:
   with urllib.request.urlopen(req,timeout=300) as resp:return json.load(resp)
  except urllib.error.HTTPError as e:raise RuntimeError(f'{port}{route}: {e.code}: '+e.read().decode()[:3000])
 q=[0.0,-0.4,0.0,-2.0,0.0,1.6,0.8]
 pyro=post(8116,'/ik',{'target_pose_wxyz_xyz':[0,1,0,0,0.4,0,0.4],'prev_cfg':q+[0.04]})
 report['pyroki_ik']=pyro;save()
 base={'model':'panda','base_frame':'panda_link0','joint_positions':{'primary':q},'joint_names':{'primary':[f'panda_joint{i}' for i in range(1,8)]},'base_transforms':{'primary':[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},'end_effector_links':{'primary':'panda_hand'},'arm':'primary'}
 plan=post(8118,'/plan',{**base,'target':{'type':'joints','joint_positions':[0.05,-0.4,0,-2,0,1.6,0.8]}})
 report['curobo_plan']={'response_keys':list(plan),'dt_s':plan.get('dt_s'),'trajectory_encoded_bytes':len(plan.get('joint_positions_base64',''))};save()
 assert len(plan.get('joint_positions_base64',''))>0
 report['status']='passed' 
except Exception as e:report['status']='failed';report['error']=repr(e)
finally:
 if p.poll() is None:
  os.killpg(p.pid,signal.SIGTERM)
  try:p.wait(timeout=40)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
 f.close();report['services_left_running']=False;save()
