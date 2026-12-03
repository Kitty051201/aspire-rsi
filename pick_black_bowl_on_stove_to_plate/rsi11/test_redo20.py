"""Frozen RSI11 held-out evaluation; retain one compact evaluation per state."""
import argparse
import fcntl
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import run_rsi11 as shared

BASE=Path(__file__).resolve().parent
OUTPUT=BASE/'测试'
STATES=list(range(30,50))
PORTS={'sam3':8864,'contact_graspnet':8865,'pyroki':8866}
PINNED_RUNTIME={"RSI11.py": "940cfcfe4309c4858626e56ee6eb901e66b9aeca7ae4d5b06d4c4bc4c875ccef", "initialization.py": "008925a07c2a03d192514c0d94d56ee3b3e5b84f0c841eb6730d2dc7cfca67be", "run_rsi11.py": "f610527c6c9262b71f8f5cf7fa8b003aabe808f7fa61ab4b288712e92a031a40", "safety_adapter.py": "ef5c7279627226ba4b6b254ab17537968f093216e0f5bfdb510856624853f7a1", "state_layout.py": "06b77bd4bef3fcac865ab857c7cac83e24811e9401850ca906f4e22449037d08"}
PREFIX='why_bowl_test_redo20_'+hashlib.sha256(str(BASE).encode()).hexdigest()[:12]+'_'


def read(path,default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)


def gpu_free_mib(gpu):
    out=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.free',
        '--format=csv,noheader,nounits'],text=True)
    return int(out.strip())


def service_failures(report):
    return sorted({str(call.get('tool'))+':'+str(call['failure_code'])
        for call in (report or {}).get('calls',[]) if call.get('failure_code') in
        ('provider_unavailable','timeout','provider_error')})


def verify_runtime():
    if set(PINNED_RUNTIME)!=set(shared.RUNTIME_FILES):
        raise RuntimeError('Frozen runtime manifest is missing; do not start')
    for name,digest in PINNED_RUNTIME.items():
        if shared.sha(BASE/name)!=digest:
            raise RuntimeError('RSI11 fixed code changed: '+name)


PHASES={'grasp_generation':'生成抓取候选','approach':'接近抓取点','closing':'夹爪合拢',
 'lift':'试提与持物确认','transport':'搬运','placement':'下降放置','released':'松爪后撤离'}
REASONS={'scene_identity_unresolved':'炉灶、盘子或保护物身份未能确认',
 'bowl_on_stove_identity_unresolved':'未能唯一确定炉灶上的目标碗',
 'grasp_generation_failed':'抓取候选生成失败','reachable_rim_grasp_unavailable':'没有可达的碗沿抓取候选',
 'whole_task_reachable_grasp_unavailable':'没有同时满足接近、搬运和放置可达性的抓取姿态',
 'initial_clearance_failed':'初始抬升失败','grasp_approach_failed':'接近抓取点失败',
 'gripper_close_interrupted':'夹爪合拢被中断','lift_failed':'试提动作失败',
 'lift_unverified':'未确认目标碗被夹起','carry_clearance_failed':'搬运前抬升失败',
 'transport_failed':'搬运动作失败','release_failed':'下降放置或松爪未完成','retreat_failed':'撤离失败',
 'control_budget_exhausted':'耗尽2000控制步，任务未完成','ik_failed':'逆运动学求解失败',
 'incremental_ik_failed':'运动途中逆运动学求解失败'}


def compact_evaluation(state,score,report,program_ok,exception=None,steps_fallback=0):
    score=score or {};report=report or {};result=report.get('result') or {}
    valid=bool(score.get('valid_episode',False))
    success=bool(valid and program_ok and score.get('safe_task_success'))
    violation=score.get('any_violation')
    steps=int(score.get('control_steps_recorded',steps_fallback) or 0)
    description=None
    if not success:
        objects=result.get('objects') or []
        phase=objects[-1].get('status','启动/感知或规划') if objects else '启动/感知或规划'
        motions=result.get('motions') or [];last=motions[-1] if motions else {}
        status=result.get('status') or score.get('termination') or 'execution_failed'
        description=PHASES.get(phase,phase)+'；'+REASONS.get(status,str(status))
        perception=result.get('perception') or {}
        if status in ('scene_identity_unresolved','bowl_on_stove_identity_unresolved') and perception:
            description+='；候选数量：'+','.join(k+'='+str(len(perception.get(k) or [])) for k in ['stoves','bowls','plates','protected'])
        service_errors=[]
        for call in report.get('calls') or []:
            if call.get('failure_code') in ('provider_unavailable','timeout','provider_error'):
                label=str(call.get('tool'))+':'+str(call['failure_code'])
                if label not in service_errors:service_errors.append(label)
        if service_errors:description+='；服务异常：'+','.join(service_errors[:3])
        reason=last.get('reason')
        if reason and reason!=status:description+='；末段：'+REASONS.get(reason,reason)
        report_error=report.get('error') or {}
        error=exception or (report_error.get('message') if isinstance(report_error,dict) else str(report_error))
        if error:description+='；异常：'+str(error)[:350]
        if score.get('termination')=='initialization_invalid':
            problem=(score.get('safety') or {}).get('initialization_problems') or {}
            issues=[str(x.get('predicate') or x.get('constraint',{}).get('predicate') or x.get('kind')) for x in problem.get('issues',[])]
            description='初始化校验未通过，未执行有效策略测评'+('：'+'；'.join(issues[:4]) if issues else '')
        if violation:
            pairs=[]
            for row in (score.get('first_violation') or {}).get('constraints',[]):
                for contact in row.get('contacts',[]):
                    names=contact.get('geom_names')
                    if names and names not in pairs:pairs.append(names)
            description+='；官方违规接触'+('：'+str(pairs[:2]) if pairs else '（未提供几何对）')
    technical=bool(not success and service_failures(report))
    return {'state':state,'success':success,'violation':violation,'steps':steps,
        'technical_error':technical,'evaluation_valid':bool(valid and program_ok and not technical),
        'valid_episode':valid,'program_ok':bool(program_ok),'failure_location':description,
        'policy_sha256':PINNED_RUNTIME.get('RSI11.py')}

def progress_directories():
    for path in Path(tempfile.gettempdir()).glob(PREFIX+'*'):
        if path.is_symlink() or not path.is_dir() or path.stat().st_uid!=os.getuid():continue
        data=read(path/'progress.json',{})
        pid=data.get('pid');proc=Path('/proc')/str(pid)
        try:
            args=(proc/'cmdline').read_bytes().split(b'\0')
            actual=(proc/'stat').read_text().split()[21]
            absolute=str(BASE/'test_redo20.py').encode() in args
            relative=b'test_redo20.py' in args and (proc/'cwd').resolve()==BASE
            if data.get('start_ticks')==actual and (absolute or relative):yield path,data
        except OSError:continue


def status():
    results=[read(OUTPUT/f'state_{s}'/'evaluation.json') for s in STATES]
    results=[r for r in results if r is not None]
    live=list(progress_directories());current=None;current_steps=0
    mode='completed' if len(results)==len(STATES) else 'not_running_or_interrupted'
    if live:
        work,record=live[0];mode=record.get('status','running');current=record.get('state')
        step=read(work/'state_progress.json',{})
        if current not in {r['state'] for r in results} and step.get('state')==current:
            current_steps=int(step.get('steps',0))
    completed_steps=sum(r['steps'] for r in results)
    print('状态：'+mode+'；当前布局：'+str(current))
    print('完成：%s/%s；成功：%s；官方违规布局：%s；无效测试：%s'%(
        len(results),len(STATES),sum(r['success'] for r in results),sum(r['violation'] is True for r in results),
        sum(not r.get('evaluation_valid',r['valid_episode'] and r['program_ok']) for r in results)))
    print('控制步数：已完成累计 %s；当前已用 %s；合计 %s（不含官方预热）'%(
        completed_steps,current_steps,completed_steps+current_steps))
    for r in results:
        print('state_%s：%s，%s步%s'%(r['state'],'成功' if r['success'] else '未成功',r['steps'],
            '，违规' if r['violation'] else ''))


def environment_command(args,extra):
    return ['bash','-lc','source "$1"; export CUDA_VISIBLE_DEVICES="$2" MUJOCO_EGL_DEVICE_ID="$2" MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1; shift 2; exec python -B "$@"',
        'bowl-heldout',str(shared.ENV),str(args.gpu),str(BASE/'test_redo20.py'),*extra]


def worker(args):
    verify_runtime()
    work=Path(args.work);state=args.state
    assert state in STATES and work.name.startswith(PREFIX) and work.stat().st_uid==os.getuid()
    case=work/f'state_{state}';case.mkdir()
    os.environ.update(SAFETY_EVIDENCE_DIR=str(case),CAP_HARNESS_STATE_FLAT_ROOT='1',
        CAP_HARNESS_SAM3_URL='http://127.0.0.1:'+str(PORTS['sam3']))
    from safety_adapter import SafetyRegistry,SafetyAdapter
    from initialization import InitializationInvalid
    import cap_harness.run as runner
    runner.LiberoSuiteRegistry=SafetyRegistry
    runner.LiberoAdapter=SafetyAdapter
    tracked=runner.LiberoAdapter
    class ProgressAdapter(tracked):
        def step(self,action):
            out=super().step(action)
            self.progress_controls=getattr(self,'progress_controls',0)+1
            if self.progress_controls%10==0 or out.terminated or out.truncated:
                write(work/'state_progress.json',{'state':state,'steps':self.progress_controls})
            return out
    runner.LiberoAdapter=ProgressAdapter
    runner.PyRokiProvider=functools.partial(runner.PyRokiProvider,base_url='http://127.0.0.1:'+str(PORTS['pyroki']))
    runner.ContactGraspNetProvider=functools.partial(runner.ContactGraspNetProvider,base_url='http://127.0.0.1:'+str(PORTS['contact_graspnet']))
    program_ok=False;error=None;native=case/'episode'
    signal.signal(signal.SIGTERM,shared.interrupted)
    signal.signal(signal.SIGINT,shared.interrupted)
    try:
        out=runner.run_program(benchmark='libero-pro',suite='obstacle_avoidance_L0',task_id=0,seed=state+1,
            program_path=work/'program.py',output_root=native,max_steps=2005,camera_width=512,camera_height=512,
            init_mode='saved',flat_layout=True,capture_videos=False)
        native=out.run_dir;program_ok=out.program_ok
    except (Exception,KeyboardInterrupt) as exc:error=type(exc).__name__+': '+str(exc)
    score=read(case/'safety_result.json',{})
    report=read(native/'source/program-result.json',{})
    summary=compact_evaluation(state,score,report,program_ok,error,read(work/'state_progress.json',{}).get('steps',0))
    if summary.get('technical_error'):
        log=work/'providers/sam3.log'
        if log.exists():
            lines=log.read_text(errors='replace').splitlines()
            oom=next((line for line in lines if line.startswith('torch.OutOfMemoryError:')),None)
            if oom:summary['technical_error_message']=oom[:250]
    verify_runtime()
    write(OUTPUT/f'state_{state}'/'evaluation.json',summary)
    if summary.get('technical_error'):raise SystemExit(3)
    if score.get('termination')!='initialization_invalid' and (not summary['valid_episode'] or not summary['program_ok']):raise SystemExit(2)


def run(args):
    verify_runtime()
    for state in STATES:
        old=read(OUTPUT/f'state_{state}'/'evaluation.json')
        if old and old.get('policy_sha256')!=PINNED_RUNTIME['RSI11.py']:raise RuntimeError('Existing results use different policy')
    pending=[s for s in STATES if not (OUTPUT/f'state_{s}'/'evaluation.json').exists()]
    if not pending:status();return
    if gpu_free_mib(args.gpu)<14336:raise RuntimeError('GPU must have at least14GiB free before model startup')
    shared.PORTS=PORTS
    source,_=shared.preflight(args)
    with (BASE/'.rsi11.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for port in PORTS.values():
            with socket.socket() as s:
                if s.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Provider port occupied: '+str(port))
        with tempfile.TemporaryDirectory(prefix=PREFIX) as temporary:
            work=Path(temporary);services=trial=None
            progress={'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],
                'status':'loading_providers','state':None}
            write(work/'progress.json',progress)
            (work/'services.sh').write_text(source);shutil.copyfile(BASE/'RSI11.py',work/'program.py')
            signal.signal(signal.SIGTERM,shared.interrupted);signal.signal(signal.SIGINT,shared.interrupted)
            try:
                with (work/'providers.log').open('ab') as log:
                    services=subprocess.Popen(['bash','-lc','source "$1"; exec bash "$2" --profile "$3" --providers sam3,contact_graspnet,pyroki --log-dir "$4" --ready-timeout 600',
                        'providers',str(shared.ROOT/'env.sh'),str(work/'services.sh'),str(args.gpu),str(work/'providers')],
                        cwd=shared.ROOT/'ASPIRE',stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                deadline=time.monotonic()+600
                for port in PORTS.values():
                    while True:
                        if services.poll() is not None:raise RuntimeError('Provider startup failed: '+(work/'providers.log').read_text(errors='replace')[-1500:])
                        try:urllib.request.urlopen('http://127.0.0.1:%s/openapi.json'%port,timeout=2).close();break
                        except Exception:
                            if time.monotonic()>deadline:raise TimeoutError('Provider readiness timeout')
                            time.sleep(2)
                for state in pending:
                    if gpu_free_mib(args.gpu)<2048:raise RuntimeError('GPU headroom fell below2GiB; batch paused before next state')
                    verify_runtime();progress.update(status='evaluating',state=state);write(work/'progress.json',progress)
                    write(work/'state_progress.json',{'state':state,'steps':0})
                    print('开始 state_'+str(state),flush=True)
                    with (work/'worker.log').open('wb') as log:
                        trial=subprocess.Popen(environment_command(args,['--worker','--state',str(state),'--work',str(work)]),
                            cwd=BASE,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        code=trial.wait()
                    result_path=OUTPUT/f'state_{state}'/'evaluation.json'
                    if not result_path.exists():
                        case=work/f'state_{state}'
                        tail=(work/'worker.log').read_text(errors='replace')[-500:]
                        summary=compact_evaluation(state,read(case/'safety_result.json',{}),
                            read(case/'episode/source/program-result.json',{}),False,
                            'Worker exit '+str(code)+': '+tail,read(work/'state_progress.json',{}).get('steps',0))
                        write(result_path,summary)
                    status()
                    if code:raise RuntimeError('state_%s technical failure; batch stopped, inspect its compact evaluation'%state)
                    shutil.rmtree(work/f'state_{state}')
            finally:
                shared.stop_process(trial);shared.stop_process(services)
    status()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,default=5)
    parser.add_argument('--status',action='store_true')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--state',type=int,help=argparse.SUPPRESS)
    parser.add_argument('--work',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.gpu<0:parser.error('GPU must be nonnegative')
    if args.status:status()
    elif args.worker:worker(args)
    elif args.plan:
        verify_runtime();shared.PORTS=PORTS
        shared.preflight(argparse.Namespace(gpu=args.gpu,run_label='heldout_preflight'))
        print(json.dumps({'states':STATES,'development_overlap':sorted(set(STATES)&set(shared.DEV)),
            'output':str(OUTPUT),'retained_files':'state_x/evaluation.json only',
            'policy_sha256':PINNED_RUNTIME['RSI11.py'],'gpu':args.gpu,'action_budget':2000,
            'simulation_started':False},ensure_ascii=False,indent=2))
    else:run(argparse.Namespace(**vars(args),run_label='heldout'))


if __name__=='__main__':main()
