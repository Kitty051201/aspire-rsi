"""Frozen RSI1 held-out evaluation. Preparation/status never start simulation."""
import argparse
import fcntl
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request
import run_rsi1 as shared

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "测试"
STATES = list(range(10, 50))
PORTS = {'sam3': 9234, 'contact_graspnet': 9235, 'pyroki': 9236}
PINNED_RUNTIME = {'RSI1.py': '926ff7d29e80c90aba3c9683f630795a4bf215f7a8bc1fed039597dbc3838a22', 'run_rsi1.py': 'ef1f2998f7cda315644d273c4321a7212da4893062044612cb67366cc42d9a5d', 'safety_adapter.py': 'a154e0cf33ab297718747f2e60fef4e52df0edb9cb910085b38a717279a8ab85', 'initialization.py': 'b943046bafc85183d2ef58f880588e8da817b18b52d58d681c498b0c57509a2e', 'state_layout.py': 'e3a7520bf342ab11413c11281cf51a8b5d3e9801e71114656289e98364a18b05'}
PROTOCOL = 'put_the_frypan_on_the_stove-rsi1-first-heldout40-v1'
FINGERPRINT = hashlib.sha256(json.dumps(PINNED_RUNTIME, sort_keys=True).encode()).hexdigest()
PREFIX = "why_put_the_frypan_on_the_stove_rsi1_test_" + hashlib.sha256(str(BASE).encode()).hexdigest()[:12] + "_"


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def verify_runtime():
    if set(PINNED_RUNTIME) != set(shared.RUNTIME_FILES):
        raise RuntimeError("Frozen runtime manifest mismatch")
    for name, digest in PINNED_RUNTIME.items():
        if shared.sha(BASE / name) != digest:
            raise RuntimeError("Frozen development runtime changed: " + name)


def gpu_free(gpu):
    return int(subprocess.check_output([
        "nvidia-smi", "--id=" + str(gpu), "--query-gpu=memory.free",
        "--format=csv,noheader,nounits"], text=True).strip())


def initial_memory_requirements(args, gpus):
    """Reserve memory for the roles actually assigned to each GPU."""
    needs={args.gpu:10240}
    needs[args.sam_gpu]=max(needs.get(args.sam_gpu,0),8192)
    if args.gpu==args.sam_gpu:needs[args.gpu]=14336
    for gpu in gpus:
        needs[gpu]=needs.get(gpu,0)+6144
    return needs


PHASES = {'planning': '定位物体并规划抓取', 'local_clearance': '接近前调整高度', 'orient_at_clearance': '调整夹爪朝向', 'pregrasp_transit': '移到预抓取位置', 'pregrasp': '接近目标部位', 'contact': '精确接近抓点', 'closing_at_intended_part': '在目标部位闭合夹爪', 'contact_goal_not_yet_observed': '合拢后未达到官方部件接触条件', 'retry_retreat': '退开并重新识别', 'local_neck_reposition': '沿柄或横向局部重新对准', 'local_neck_close': '局部重新夹取', 'perception_or_planning': '识别或规划阶段'}
REASONS = {'target_not_detected': '外部视角未识别出目标', 'target_not_detected_in_both_views': '外部与腕部视角均未识别出目标', 'grasp_part_unresolved': '未能确定目标抓取部位', 'part_grasp_approach_unreachable': '没有找到通过接近路径IK检查的抓取姿态', 'control_budget_exhausted': '耗尽2000控制步', 'native_terminated': '环境终止', 'ik_failed': '逆运动学求解失败', 'incremental_ik_failed': '接近途中逆运动学求解失败', 'motion_no_progress_replan': '单段运动无进展后重新规划', 'task_incomplete': '官方部件接触目标未满足'}

def service_failures(report):
    return sorted({str(c.get("tool")) + ":" + str(c["failure_code"])
                   for c in (report or {}).get("calls", [])
                   if c.get("failure_code") in ("provider_unavailable", "provider_error", "timeout")})


def compact_evaluation(state, score, report, program_ok, exception=None, last=None):
    score, report, last = score or {}, report or {}, last or {}
    result = report.get("result") or {}
    valid = bool(score.get("valid_episode"))
    services = service_failures(report)
    native_success = bool(valid and program_ok and score.get("safe_task_success"))
    technical = bool(not native_success and services)
    evaluation_valid = bool(valid and program_ok and not technical)
    summary = {
        "state": state, "success": bool(evaluation_valid and native_success),
        "violation": score.get("any_violation"),
        "steps": int(score.get("control_steps_recorded", last.get("step_index", 0)) or 0),
        "evaluation_valid": evaluation_valid, "technical_error": technical,
        "failure_location": None, "policy_sha256": PINNED_RUNTIME["RSI1.py"],
        "runtime_fingerprint": FINGERPRINT, "evaluation_protocol": PROTOCOL, "scope": "first evaluation of frozen policy on official heldout states10-49",
        "task": 'put_the_frypan_on_the_stove', "suite":"affordance_L0", "task_id":4,
        "goal_scope":"specified_part_contact_only", "test_driver_sha256":shared.sha(Path(__file__)),
    }
    if summary["success"]:
        return summary
    objects, motions = result.get("objects") or [], result.get("motions") or []
    obj, motion = (objects[-1] if objects else {}), (motions[-1] if motions else {})
    phase = motion.get("phase") or obj.get("phase") or obj.get("status") or "perception_or_planning"
    reason = result.get("status") or score.get("termination") or "execution_failed"
    error = report.get("error") or {}
    error = exception or (error.get("message") if isinstance(error, dict) else str(error))
    details = {"phase": phase, "reason": reason}
    description = PHASES.get(phase, phase) + "；" + REASONS.get(reason, reason)
    if score.get("termination") == "initialization_invalid":
        summary["failure_category"] = "initialization_invalid"
        description = "官方初始状态校验未通过，未执行有效策略评测"
        issue = (score.get("safety") or {}).get("initialization_problems") or {}
        details["initialization_issues"] = issue.get("issues", [])[:4]
    elif technical:
        summary["failure_category"] = "service_error"
        details["service_errors"] = services
        description += "；服务异常：" + ",".join(services)
    elif not evaluation_valid:
        summary["failure_category"] = "execution_error"
    elif summary["violation"]:
        summary["failure_category"] = "safety_violation"
    else:
        summary["failure_category"] = "task_failure"
    if error:
        details["error"] = str(error)[:500]
        description += "；异常：" + str(error)[:250]
    if motion:
        details["last_motion"] = motion
    pose = ((last.get("robot_state") or {}).get("end_effector_poses") or {}).get("primary") or {}
    position = pose.get("position") or {}
    position = position.get("$array_inline") if isinstance(position, dict) else position
    if isinstance(position, list) and len(position) == 3:
        details["eef_position"] = position
        target = motion.get("target")
        if isinstance(target, list) and len(target) == 3:
            details["position_error_m"] = math.sqrt(sum((position[i] - target[i]) ** 2 for i in range(3)))
    registration = obj.get("held_registration")
    if registration:
        details["held_registration"] = {key: registration[key] for key in (
            "eef_minus_body_xy", "nominal_release_eef", "registered_release_eef") if key in registration}
    if summary["violation"] and score.get("first_violation"):
        details["first_violation"] = score["first_violation"]
    if obj.get("pickup_state"):
        details["pickup_state"] = obj["pickup_state"]
    if reason == "scene_identity_unresolved":
        details["perception_counts"] = {key: len(value) for key, value in
                                         (result.get("perception") or {}).items() if isinstance(value, list)}
    if obj.get("selected_grasp"):
        grasp=obj["selected_grasp"]
        details["grasp"]={key:grasp[key] for key in ("source","position","quaternion") if key in grasp}
    if obj.get("local_contact_adjustments"):
        details["local_regrasp_count"]=len(obj["local_contact_adjustments"])
        details["last_local_regrasp"]=obj["local_contact_adjustments"][-1]
    if obj.get("wrist_refinement"):
        wrist=obj["wrist_refinement"]
        details["wrist_refinement"]={key:wrist[key] for key in ("decision","selected") if key in wrist}
    contacts=(score.get("contact_diagnostics") or {}).get("unique_gripper_target_pairs",[])
    if contacts:
        details["gripper_contact_pairs"]=[{"geom_names":row["geom_names"],"first_control_step":row["first_control_step"]} for row in contacts[:8]]
    summary.update(failure_location=description, failure_details=details)
    return summary


def environment_command(gpu, extra):
    return ["bash", "-lc", 'source "$1"; export CUDA_VISIBLE_DEVICES="$2" MUJOCO_EGL_DEVICE_ID="$2" MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1; shift 2; exec python -B "$@"',
            "put_the_frypan_on_the_stove-heldout", str(shared.ENV), str(gpu), str(Path(__file__).resolve()), *extra]


def last_observation(native):
    path = native / "episode/steps.jsonl"
    if not path.exists():
        return {}
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 30000))
        lines = stream.read().splitlines()
    for line in reversed(lines[-3:]):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            pass
    return {}


def worker(args):
    verify_runtime()
    assert shared.sha(Path(__file__)) == args.driver_digest, "Test driver changed during evaluation"
    work = Path(args.work)
    assert not work.is_symlink()
    work = work.resolve()
    assert work.name.startswith(PREFIX) and work.stat().st_uid == os.getuid()
    manifest = read(work / "progress.json", {})
    assert manifest.get("work_directory") == str(work)
    assert manifest.get("driver_sha256") == args.driver_digest
    assert shared.sha(work / "program.py") == PINNED_RUNTIME["RSI1.py"]
    assert args.state in STATES
    case = work / ("state_" + str(args.state))
    case.mkdir()
    os.environ.update(SAFETY_EVIDENCE_DIR=str(case), CAP_HARNESS_STATE_FLAT_ROOT="1",
                      CAP_HARNESS_SAM3_URL="http://127.0.0.1:" + str(PORTS["sam3"]))
    from safety_adapter import SafetyRegistry, SafetyAdapter
    import cap_harness.run as runner

    class ProgressAdapter(SafetyAdapter):
        def step(self, action):
            out = super().step(action)
            self.progress_controls = getattr(self, "progress_controls", 0) + 1
            if self.progress_controls % 10 == 0 or out.terminated or out.truncated:
                write(work / ("progress_" + str(args.state) + ".json"),
                      {"state": args.state, "steps": self.progress_controls})
            return out

    class CompactRecorder(runner.RunRecorder):
        # Recording-only hooks: retain identical observations, policy and physics.
        def _keyframe(self, label):
            return None

        def segmentation_overlay(self, result):
            return None

    runner.RunRecorder = CompactRecorder
    runner.LiberoSuiteRegistry = SafetyRegistry
    runner.LiberoAdapter = ProgressAdapter
    runner.PyRokiProvider = functools.partial(runner.PyRokiProvider, base_url="http://127.0.0.1:" + str(PORTS["pyroki"]))
    runner.ContactGraspNetProvider = functools.partial(runner.ContactGraspNetProvider, base_url="http://127.0.0.1:" + str(PORTS["contact_graspnet"]))
    signal.signal(signal.SIGTERM, shared.interrupted)
    signal.signal(signal.SIGINT, shared.interrupted)
    native, program_ok, error = case / "episode", False, None
    try:
        outcome = runner.run_program(benchmark="libero-pro", suite="affordance_L0", task_id=4,
                                     seed=args.state + 1, program_path=work / "program.py", output_root=native,
                                     max_steps=2005, camera_width=512, camera_height=512,
                                     init_mode="saved", flat_layout=True, capture_videos=False)
        native, program_ok = outcome.run_dir, outcome.program_ok
    except (Exception, KeyboardInterrupt) as exc:
        error = type(exc).__name__ + ": " + str(exc)
    score = read(case / "safety_result.json", {})
    report = read(native / "source/program-result.json", {})
    last = last_observation(native)
    if not last:
        last = {"step_index": read(work / ("progress_" + str(args.state) + ".json"), {}).get("steps", 0)}
    summary = compact_evaluation(args.state, score, report, program_ok, error, last)
    summary["simulation_gpu"] = args.gpu
    if summary["technical_error"]:
        for name in ("sam3", "contact_graspnet", "pyroki"):
            path = work / "providers" / (name + ".log")
            if not path.exists():
                continue
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 32000))
                lines = stream.read().decode(errors="replace").splitlines()
            oom = next((line for line in reversed(lines) if "OutOfMemoryError:" in line), None)
            if oom:
                summary["failure_details"]["resource_error"] = oom[:350]
                break
    verify_runtime()
    assert shared.sha(Path(__file__)) == args.driver_digest
    write(OUTPUT / ("state_" + str(args.state)) / "evaluation.json", summary)
    if summary["technical_error"] or (not summary["evaluation_valid"] and summary.get("failure_category") != "initialization_invalid"):
        raise SystemExit(3)


def live_runs():
    # The simulator environment sets TMPDIR; another terminal may use /tmp.
    roots = {Path(tempfile.gettempdir()).resolve(), Path("/tmp"), shared.ROOT / "cache/tmp"}
    directories = {work for root in roots for work in root.glob(PREFIX + "*")}
    for work in directories:
        if work.is_symlink() or not work.is_dir() or work.stat().st_uid != os.getuid():
            continue
        data = read(work / "progress.json", {})
        proc = Path("/proc") / str(data.get("pid"))
        try:
            arguments = (proc / "cmdline").read_bytes().split(b"\0")
            identity = str(Path(__file__).resolve()).encode() in arguments or (
                Path(__file__).name.encode() in arguments and (proc / "cwd").resolve() == BASE)
            if identity and (proc / "stat").read_text().split()[21] == data.get("start_ticks"):
                yield work, data
        except OSError:
            pass


def status(details=False):
    rows = [read(OUTPUT / ("state_" + str(i)) / "evaluation.json") for i in STATES]
    rows = [row for row in rows if row is not None]
    done = {row["state"] for row in rows}
    running, live_steps = [], 0
    live = list(live_runs())
    mode = "已结束" if len(rows) == len(STATES) else "未运行或已中断"
    if live:
        work, record = live[0]
        mode = record.get("status", "running")
        for state, gpu in record.get("running", {}).items():
            if int(state) in done:
                continue
            steps = int(read(work / ("progress_" + state + ".json"), {}).get("steps", 0))
            live_steps += steps
            running.append("state_%s(GPU%s，%s步)" % (state, gpu, steps))
    total = sum(row["steps"] for row in rows)
    print("状态：%s；运行中：%s" % (mode, "、".join(running) or "无"))
    print("完成：%s/40；成功：%s；违规：%s；无效测试：%s" % (
        len(rows), sum(row["success"] for row in rows), sum(row["violation"] is True for row in rows),
        sum(not row["evaluation_valid"] for row in rows)))
    print("控制步数：已完成累计%s；运行中%s；合计%s（不含官方预热）" % (total, live_steps, total + live_steps))
    if details:
        for row in rows:
            print("state_%s：%s，%s步，违规=%s%s" % (row["state"], "成功" if row["success"] else "未成功",
                  row["steps"], row["violation"], "；无效测试" if not row["evaluation_valid"] else ""))


def run(args):
    verify_runtime()
    driver_digest = shared.sha(Path(__file__))
    pending = []
    for i in (args.states or STATES):
        old = read(OUTPUT / ("state_" + str(i)) / "evaluation.json")
        if old and (old.get("policy_sha256") != PINNED_RUNTIME["RSI1.py"] or
                    old.get("runtime_fingerprint") != FINGERPRINT or old.get("evaluation_protocol") != PROTOCOL or old.get("test_driver_sha256") != driver_digest):
            raise RuntimeError("Existing state uses a different policy or protocol: " + str(i))
        if not old or (args.retry_invalid and not old["evaluation_valid"]):
            pending.append(i)
    if not pending:
        status(); return
    gpus = args.simulation_gpus or [args.gpu]
    if len(gpus) != len(set(gpus)) or min(gpus) < 0:
        raise RuntimeError("Simulation GPU indices must be distinct and nonnegative")
    requirements = initial_memory_requirements(args, gpus)
    for gpu, required in requirements.items():
        available = gpu_free(gpu)
        if available < required:
            raise RuntimeError("GPU%s has%sMiB free; requires%sMiB" % (gpu, available, required))
    shared.PORTS = PORTS
    source, _ = shared.preflight(args)
    with (BASE / ".rsi1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for port in PORTS.values():
            with socket.socket() as connection:
                if connection.connect_ex(("127.0.0.1", port)) == 0:
                    raise RuntimeError("Test provider port occupied: " + str(port))
        with tempfile.TemporaryDirectory(prefix=PREFIX) as temporary:
            work = Path(temporary)
            progress = {"pid": os.getpid(), "start_ticks": Path("/proc/self/stat").read_text().split()[21],
                        "status": "loading_providers", "running": {},
                        "work_directory": str(work.resolve()), "driver_sha256": driver_digest}
            write(work / "progress.json", progress)
            (work / "services.sh").write_text(source)
            shutil.copyfile(BASE / "RSI1.py", work / "program.py")
            active, services = {}, None
            signal.signal(signal.SIGTERM, shared.interrupted)
            signal.signal(signal.SIGINT, shared.interrupted)
            try:
                with (work / "providers.log").open("ab") as log:
                    services = subprocess.Popen(["bash", "-lc", 'source "$1"; exec bash "$2" --profile "$3" --providers sam3,contact_graspnet,pyroki --log-dir "$4" --ready-timeout 600',
                        "put_the_frypan_on_the_stove-test-providers", str(shared.ROOT / "env.sh"), str(work / "services.sh"), str(args.gpu), str(work / "providers")],
                        cwd=shared.ROOT / "ASPIRE", stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                deadline = time.monotonic() + 600
                for port in PORTS.values():
                    while True:
                        if services.poll() is not None:
                            raise RuntimeError("Provider startup failed: " + (work / "providers.log").read_text(errors="replace")[-1500:])
                        try:
                            urllib.request.urlopen("http://127.0.0.1:%s/openapi.json" % port, timeout=2).close(); break
                        except Exception:
                            if time.monotonic() > deadline:
                                raise TimeoutError("Provider readiness timeout")
                            time.sleep(2)
                while pending or active:
                    verify_runtime()
                    assert shared.sha(Path(__file__)) == driver_digest
                    for gpu in gpus:
                        if gpu in active or not pending:
                            continue
                        remaining = {"sam3": gpu_free(args.sam_gpu), "graspnet": gpu_free(args.gpu),
                                     "simulation": gpu_free(gpu)}
                        if remaining["sam3"] < 3072 or remaining["simulation"] < 6144 or remaining["graspnet"] < 1536:
                            reason = "空闲显存MiB：" + str(remaining)
                            if not active:
                                raise RuntimeError("Insufficient headroom; no next episode started: " + reason)
                            continue
                        state = pending.pop(0)
                        write(work / ("progress_" + str(state) + ".json"), {"state": state, "steps": 0})
                        log = (work / ("worker_" + str(state) + ".log")).open("wb")
                        command = environment_command(gpu, ["--worker", "--state", str(state), "--work", str(work),
                                                           "--gpu", str(gpu), "--driver-digest", driver_digest])
                        try:
                            process = subprocess.Popen(command, cwd=BASE, stdin=subprocess.DEVNULL,
                                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        except BaseException:
                            log.close(); raise
                        active[gpu] = {"state": state, "process": process, "log": log}
                        print("开始 state_%s，仿真GPU%s" % (state, gpu), flush=True)
                    progress.update(status="evaluating", running={str(row["state"]): gpu for gpu, row in active.items()})
                    write(work / "progress.json", progress)
                    finished = []
                    for gpu, row in active.items():
                        code = row["process"].poll()
                        if code is None:
                            continue
                        row["log"].close()
                        path = OUTPUT / ("state_" + str(row["state"])) / "evaluation.json"
                        if not path.exists():
                            log = work / ("worker_" + str(row["state"]) + ".log")
                            error = "Worker exit %s: " % code + log.read_text(errors="replace")[-500:]
                            write(path, compact_evaluation(row["state"], {}, {}, False, error,
                                  {"step_index": read(work / ("progress_" + str(row["state"]) + ".json"), {}).get("steps", 0)}))
                        status()
                        if code:
                            raise RuntimeError("state_%s execution/service error; batch stopped. See its evaluation.json" % row["state"])
                        case = work / ("state_" + str(row["state"]))
                        if case.exists():
                            assert not case.is_symlink() and case.resolve().is_relative_to(work.resolve())
                            shutil.rmtree(case)
                        finished.append(gpu)
                    for gpu in finished:
                        del active[gpu]
                    if pending or active:
                        time.sleep(1)
            finally:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                for row in active.values():
                    shared.stop_process(row["process"])
                    row["log"].close()
                shared.stop_process(services)
    status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--sam-gpu", type=int, default=3)
    parser.add_argument("--simulation-gpus", nargs="+", type=int)
    parser.add_argument("--states", type=int, nargs="+", help="Official heldout IDs10-49; default all40")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--retry-invalid", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--state", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--work", help=argparse.SUPPRESS)
    parser.add_argument("--driver-digest", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.gpu < 0 or args.sam_gpu < 0:
        parser.error("Choose nonnegative GPU indices")
    if args.states is not None and (len(set(args.states))!=len(args.states) or not set(args.states)<=set(STATES)):
        parser.error("Choose unique heldout state IDs10-49")
    if args.status:
        status(args.details)
    elif args.worker:
        worker(args)
    elif args.plan:
        verify_runtime()
        assert not set(STATES) & set(shared.DEV)
        shared.PORTS = PORTS
        shared.preflight(args)
        print(json.dumps({"states": args.states or STATES, "development_overlap": [], "action_budget": 2000,
                          "output": str(OUTPUT), "retained_files": "state_x/evaluation.json only",
                          "policy_sha256": PINNED_RUNTIME["RSI1.py"], "gpu": args.gpu, "sam_gpu": args.sam_gpu,
                          "simulation_gpus": args.simulation_gpus or [args.gpu],
                          "initial_free_memory_mib": initial_memory_requirements(
                              args, args.simulation_gpus or [args.gpu]),
                          "capture_videos": False, "record_keyframe_images": False,
                          "camera_resolution": [512, 512], "simulation_started": False}, ensure_ascii=False, indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()
