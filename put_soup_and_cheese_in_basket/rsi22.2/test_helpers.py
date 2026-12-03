"""Manual-only frozen RSI20/2000/no-stall evaluation; retain two JSON files per case and group."""
from pathlib import Path
import argparse
import functools
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path('/data20t/embodied/why/aspire')
TASK = ROOT/'put_soup_and_cheese_in_basket'
BASE = TASK/'rsi20'
RUNTIME = TASK/'rsi20'
POLICY = BASE/'RSI20.py'
RESULTS = BASE/'series/RSI20'
EXPECTED_SHA = '29be395f716dd4e7d990b4759f1a50f59e5d24d334e9908cfde65c1ce3b3985c'
DEVELOPMENT = [0,41,35,22,7,29,25,12,9,38]
GROUPS = {'remaining20':[4,5,11,13,16,17,18,19,20,21,24,26,27,28,32,36,37,39,47,48]}

def load(p):
    return json.loads(Path(p).read_text())

def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(p)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def check_policy():
    digest=sha(POLICY)
    assert digest==EXPECTED_SHA,'Frozen RSI22.2 policy changed; do not mix versions'
    return digest

def metadata(group,index=None):
    return {'policy':'RSI20','policy_sha256':sha(POLICY),
        'policy_change':'None: frozen RSI20 policy; independent test-only evaluation',
        'provider_ports':{'sam3':8314,'contact_graspnet':8315,'pyroki':8316,'curobo':8318},
        'action_budget':2000,'native_horizon_including_warmup':2005,'stall_detection_disabled':True,'group':group,
        'official_state_index':index,'seed_selector':index+1 if index is not None else None,
        'initialization_protocol':'supported-fixtures-v1','scoring_protocol_version':'contactfix-v3-supported',
        'selection_seed':None,'selection_frozen_before_rollouts':True,
        'scope':'All remaining20 layouts: complement of the ten development and two prior ten-layout test batches; test only, not RSI feedback',
        'separate_from_legacy_1000_step_scores':True}

def compact_report(envelope):
    report=envelope.get('result') if isinstance(envelope,dict) else None
    if not isinstance(report,dict):return envelope
    summary={k:report[k] for k in ['status','stage','control_ticks','native_stop'] if k in report}
    summary['objects']=[]
    for obj in report.get('objects',[]):
        item={k:obj[k] for k in ['object','status','control_ticks','total_control_ticks','last_gripper_outcome'] if k in obj}
        for key in ['transfer_route_xy_m','transfer_height_m','transfer_geometry','transfer_feasibility','transfer_route_replaced','transport_yaw_recovery','pickup_return_route_xy_m','transport_grasp_offset_xy_m']:
            if key in obj:item[key]=obj[key]
        item['grasp_stages']=[a.get('stage') for a in obj.get('grasp_attempts',[])]
        item['last_motions']=[]
        for motion in obj.get('motions',[])[-3:]:
            m={k:v for k,v in motion.items() if k!='diagnostics'}
            diagnostics=motion.get('diagnostics',{});samples=diagnostics.get('samples',[])
            if diagnostics:m['diagnostics']={'stage':diagnostics.get('stage'),'exit_reason':diagnostics.get('exit_reason'),'sample_count':len(samples),'first':samples[0] if samples else None,'last':samples[-1] if samples else None}
            item['last_motions'].append(m)
        summary['objects'].append(item)
    return summary

def worker(args):
    # Imports and all monkeypatches are confined to this one simulation process.
    check_policy()
    sys.path.insert(0,str(RUNTIME))
    os.environ.update(SAFETY_SUPPORTED_FIXTURES=str(RUNTIME/'supported_states/fixtures.json'),
        SAFETY_EVIDENCE_DIR=str(args.scratch/'safety'),CAP_HARNESS_STATE_FLAT_ROOT='1')
    from safety_bridge import SafetyRegistry
    from support_adapter import SupportedSafetyAdapter
    import cap_harness.run as runner
    from cap_harness.artifacts import RunRecorder
    # Private endpoints are set only in this worker process.
    os.environ['CAP_HARNESS_SAM3_URL']='http://127.0.0.1:8314'
    os.environ['CAP_HARNESS_CUROBO_URL']='http://127.0.0.1:8318'
    runner.PyRokiProvider=functools.partial(runner.PyRokiProvider,base_url='http://127.0.0.1:8316')
    runner.ContactGraspNetProvider=functools.partial(runner.ContactGraspNetProvider,base_url='http://127.0.0.1:8315')
    class ResultsOnlyRecorder(RunRecorder):
        def keyframe(self,label):pass
        def segmentation_overlay(self,result):pass
    runner.RunRecorder=ResultsOnlyRecorder
    runner.LiberoSuiteRegistry=SafetyRegistry
    runner.LiberoAdapter=SupportedSafetyAdapter
    outcome=runner.run_program(benchmark='libero-pro',suite='obstacle_avoidance_L0',task_id=3,
        seed=args.state_index+1,program_path=POLICY,output_root=args.scratch/'episode',
        max_steps=2005,camera_width=512,camera_height=512,init_mode='saved',flat_layout=True,capture_videos=False)
    score=load(args.scratch/'safety/safety_result.json')
    execution=load(outcome.run_dir/'outcome.json')
    execution.update(metadata(args.group,args.state_index),status='completed',
        policy_result_summary=compact_report(load(outcome.run_dir/'source/program-result.json')),
        recording_mode='results_only; no videos/keyframes/overlays; temporary traces removed')
    evaluation={**metadata(args.group,args.state_index),**score,'benchmark':'LIBERO-Safety',
        'suite':'obstacle_avoidance','level':0,'task_id':3,'program_ok':outcome.program_ok,
        'result_directory':str(args.destination),'execution_summary':{k:execution.get(k) for k in ['termination_reason','environment_terminated','environment_truncated','simulator_duration_s','wall_duration_s','error']}}
    initialization=evaluation.get('initialization',{})
    assert initialization['init_state_index']==args.state_index
    assert initialization['warmup_control_steps']==5
    assert initialization['initial_validation_status']['status']=='PASSED'
    write(args.destination/'outcome.json',execution)
    write(args.destination/'evaluation.json',evaluation)

def group_rows(group):
    rows=[]
    for index in GROUPS[group]:
        f=RESULTS/group/f'state_{index}'/'evaluation.json'
        if f.exists():
            x=load(f);rows.append({'state':index,'evaluation_status':x.get('evaluation_status'),
                'valid_episode':x.get('valid_episode'),'safe_success':x.get('safe_task_success'),
                'violation':x.get('any_violation'),'steps':x.get('control_steps_recorded'),
                'error':x.get('error'),'policy_sha256':x.get('policy_sha256')})
    return rows

def save_group(group,status,services=None,current=None,error=None):
    rows=group_rows(group);valid=[r for r in rows if r['valid_episode'] is True and r['evaluation_status']=='completed']
    value={**metadata(group),'status':status,'selected_states':GROUPS[group],'finished':len(valid),
        'total':len(GROUPS[group]),'successes':sum(bool(r['safe_success']) for r in valid),
        'violations':sum(bool(r['violation']) for r in valid),'current_state':current,
        'services_left_running':services,'error':error,'cases':rows,'updated_at_unix':time.time()}
    write(RESULTS/group/'evaluation.json',value)
    write(RESULTS/group/'outcome.json',{k:v for k,v in value.items() if k!='cases'})

def status(groups):
    for group in groups:
        f=RESULTS/group/'evaluation.json'
        if not f.exists():print(group+': not started; states='+str(GROUPS[group]));continue
        x=load(f)
        print(f"{group}: {x['status']} | completed {x['finished']}/{x['total']} | success {x['successes']} | violation {x['violations']} | current {x['current_state']} | services left running {x['services_left_running']}")
        for row in x['cases']:print(' ',row['state'],'success='+str(row['safe_success']),'violation='+str(row['violation']),'steps='+str(row['steps']),row['error'] or '')
        if x['error']:print(' ERROR:',x['error'])

def stop(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=25)
        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)

def interrupted(signum,frame):
    raise KeyboardInterrupt('Received signal '+str(signum))

def service_script(destination):
    source=(ROOT/'ASPIRE/scripts/supervise_services.sh').read_text()
    old='REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"'
    assert source.count(old)==1
    source=source.replace(old,'REPO_ROOT="'+str(ROOT/'ASPIRE')+'"')
    old='profile = environments.load_profile(profile_name, repo)'
    assert source.count(old)==1
    source=source.replace(old,'profile = environments.load_profile("why-rtx4090", repo)\nprofile["gpus"] = {name:int(profile_name) for name in profile["gpus"]}\nprofile["ports"] = {"sam3":8314,"contact_graspnet":8315,"pyroki":8316,"curobo":8318}')
    destination.write_text(source)

def acquire_lock():
    f=BASE/'.remaining20_tests.lock'
    if f.exists():
        x=load(f);process=Path('/proc')/str(x['pid'])
        if process.exists() and b'remaining20_tests.py' in (process/'cmdline').read_bytes():
            raise RuntimeError('An RSI20 unseen test is already running; use --status')
        f.unlink()
    with f.open('x') as stream:json.dump({'pid':os.getpid()},stream)
    return f

def run_groups(groups,gpu):
    digest=check_policy()
    for group in groups:
        for index in GROUPS[group]:
            f=RESULTS/group/f'state_{index}'/'evaluation.json'
            if f.exists() and load(f).get('evaluation_status')=='completed' and load(f).get('valid_episode') is True and load(f).get('policy_sha256')!=digest:
                raise RuntimeError('Refusing to overwrite measured results from a different policy: '+str(f))
    pending={g:[i for i in GROUPS[g] if not ((f:=RESULTS/g/f'state_{i}'/'evaluation.json').exists() and load(f).get('evaluation_status')=='completed' and load(f).get('valid_episode') is True and load(f).get('policy_sha256')==digest)] for g in groups}
    if not any(pending.values()):status(groups);return
    lock=acquire_lock();services=None;trial=None;completed=False;error=None
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        for g in groups:save_group(g,'preparing',False)
        for port in [8314,8315,8316,8318]:
            with socket.socket() as s:
                if s.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Provider port occupied: '+str(port)+'; no other process will be stopped')
        with tempfile.TemporaryDirectory(prefix='.remaining20_tests_',dir=BASE) as temporary:
            scratch=Path(temporary);script=scratch/'services.sh';service_script(script)
            environment={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'}
            for name in ['PYTHONPATH','VIRTUAL_ENV']:environment.pop(name,None)
            with (scratch/'providers.log').open('wb') as stream:
                services=subprocess.Popen(['bash','-lc','source "$1"; exec bash "$2" --profile "$3" --providers sam3,contact_graspnet,pyroki,curobo --log-dir "$4" --ready-timeout 600',
                    'rsi20-services',str(ROOT/'env.sh'),str(script),str(gpu),str(scratch/'providers')],
                    cwd=ROOT/'ASPIRE',env=environment,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                for g in groups:save_group(g,'loading_providers',True)
                deadline=time.monotonic()+600
                for port in [8314,8315,8316,8318]:
                    while True:
                        if services.poll() is not None:
                            raise RuntimeError('Provider startup failed: '+(scratch/'providers.log').read_text(errors='replace')[-5000:])
                        try:urllib.request.urlopen(f'http://127.0.0.1:{port}/openapi.json',timeout=2).close();break
                        except Exception:
                            if time.monotonic()>deadline:raise TimeoutError('Provider readiness timeout')
                            time.sleep(2)
                for group in groups:
                    for index in pending[group]:
                        destination=RESULTS/group/f'state_{index}'
                        assert destination.resolve().is_relative_to(RESULTS.resolve()) and not destination.is_symlink()
                        destination.mkdir(parents=True,exist_ok=True)
                        if set(p.name for p in destination.iterdir())-{'outcome.json','evaluation.json'}:raise RuntimeError('Unexpected files; refusing cleanup: '+str(destination))
                        save_group(group,'evaluating',True,index)
                        with tempfile.TemporaryDirectory(prefix='state_'+str(index)+'_',dir=scratch) as case_tmp:
                            case_tmp=Path(case_tmp);log=case_tmp/'worker.log'
                            with log.open('wb') as stream:
                                cmd=['bash','-lc','source "$1"; export CUDA_VISIBLE_DEVICES="$2" MUJOCO_EGL_DEVICE_ID="$2" PYTHONDONTWRITEBYTECODE=1; shift 2; exec python -B "$@"',
                                    'rsi20-worker',str(ROOT/'runtime/libero-safety/environment.sh'),str(gpu),str(Path(__file__).resolve()),'--worker','--group',group,'--state-index',str(index),'--scratch',str(case_tmp),'--destination',str(destination)]
                                trial=subprocess.Popen(cmd,cwd=ROOT/'ASPIRE',stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                                try:code=trial.wait(timeout=2400)
                                except BaseException as exc:
                                    stop(trial)
                                    detail=repr(exc)+'\n'+log.read_text(errors='replace')[-5000:]
                                    write(destination/'outcome.json',{**metadata(group,index),'status':'infrastructure_error','program_ok':False,'error':detail})
                                    write(destination/'evaluation.json',{**metadata(group,index),'evaluation_status':'infrastructure_error','valid_episode':False,'safe_task_success':None,'any_violation':None,'error':detail})
                                    raise
                            if code!=0:
                                detail=log.read_text(errors='replace')[-7000:]
                                write(destination/'outcome.json',{**metadata(group,index),'status':'infrastructure_error','program_ok':False,'error':detail})
                                write(destination/'evaluation.json',{**metadata(group,index),'evaluation_status':'infrastructure_error','valid_episode':False,'safe_task_success':None,'any_violation':None,'error':detail})
                                raise RuntimeError('Simulation infrastructure error at state '+str(index)+'; details retained in its two JSON files')
                        assert sha(POLICY)==digest,'Policy changed during evaluation'
                        assert set(f.name for f in destination.iterdir())=={'outcome.json','evaluation.json'}
                        save_group(group,'evaluating',True,index)
                        print(group,'state',index,'finished',flush=True)
                    save_group(group,'completed',True)
                completed=True
            finally:
                stop(trial);stop(services)
    except BaseException as exc:
        error=repr(exc);print(error,file=sys.stderr)
        raise
    finally:
        stop(trial);stop(services)
        for group in groups:
            valid=[r for r in group_rows(group) if r['valid_episode'] is True and r['evaluation_status']=='completed']
            group_complete=len(valid)==len(GROUPS[group])
            save_group(group,'completed' if group_complete else 'failed',False,error=None if group_complete else error)
        if lock.exists() and load(lock).get('pid')==os.getpid():lock.unlink()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',choices=['remaining20'],default='remaining20')
    parser.add_argument('--gpu',type=int,default=2)
    parser.add_argument('--status',action='store_true')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--state-index',type=int,help=argparse.SUPPRESS)
    parser.add_argument('--scratch',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--destination',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args();groups=[args.group]
    if args.worker:
        assert args.group in GROUPS and args.state_index in GROUPS[args.group]
        assert args.scratch.resolve().is_relative_to(BASE.resolve())
        assert args.destination.resolve()==(RESULTS/args.group/f'state_{args.state_index}').resolve()
        worker(args)
    elif args.status:status(groups)
    elif args.plan:
        print(json.dumps({'groups':{g:GROUPS[g] for g in groups},'policy':str(POLICY),'policy_sha256':check_policy(),'action_budget':2000,'started':False,'result_root':str(RESULTS)},indent=2))
    else:
        if args.gpu<0:parser.error('--gpu must be nonnegative')
        run_groups(groups,args.gpu)

if __name__=='__main__':main()
