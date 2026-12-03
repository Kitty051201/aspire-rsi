"""Frozen RSI5 held-out evaluation. Preparation/status never start simulation."""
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
import run_rsi5 as shared

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "测试"
STATES = list(range(10, 50))
PORTS = {"sam3": 9014, "contact_graspnet": 9015, "pyroki": 9016}
PINNED_RUNTIME = {'RSI5.py': 'c799dff924477e6a61e9b92b1a22ec159508650852f9aa570cff15b8042f5991', 'run_rsi5.py': '7034736a04cba122821831bba8bb0c09381531e05e37b9d7465eb7f3148e09af', 'safety_adapter.py': '01b6c21a5931e38d42f5dafcd9568685f2f2b54cb380a824c19a829e61d6102c', 'initialization.py': 'f25dc540e9793ddbcd568995893709d2ec4a36101ddc36b098cccc52b0985281', 'state_layout.py': '06b77bd4bef3fcac865ab857c7cac83e24811e9401850ca906f4e22449037d08', 'instance_tracker.py': 'b9b5a021a74dd41d33777b99f2de547edb68c1dbd36ac29c840817826356da5c'}
PROTOCOL = "book-rsi5-feedback-informed-retest40-v1"
FINGERPRINT = hashlib.sha256(json.dumps(PINNED_RUNTIME, sort_keys=True).encode()).hexdigest()
PREFIX = "why_book_rsi5_test_" + hashlib.sha256(str(BASE).encode()).hexdigest()[:12] + "_"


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
    needs = {args.gpu: 10240 if args.gpu in gpus else 6144}
    needs[args.sam_gpu] = max(needs.get(args.sam_gpu, 0),
                              10240 if args.sam_gpu in gpus else 8192)
    if args.gpu == args.sam_gpu:
        needs[args.gpu] = max(needs[args.gpu], 14336)
    for gpu in gpus:
        needs[gpu] = max(needs.get(gpu, 0), 6144)
    return needs


PHASES = {
    "initial_clearance": "初始抬升", "orientation_at_clearance": "高位调整朝向",
    "source_lateral_clearance": "侧向过渡", "grasp_generation": "生成抓取姿态",
    "pregrasp_transit": "移到预抓取上方", "pregrasp": "接近书本",
    "contact": "到达抓取点", "closing": "夹爪合拢", "probe_lift": "试提与持物确认",
    "carry_lift": "持物抬升", "carry_to_reachable_clearance": "持物移到高位",
    "book_alignment": "调整书本朝向", "transport": "搬运到收纳架",
    "insertion": "插入后侧隔间", "release": "松爪", "retreat": "撤离",
}
REASONS = {
    "scene_identity_unresolved": "未能确认目标物体或保护物",
    "back_compartment_unresolved": "未能定位收纳架后侧隔间",
    "whole_task_reachable_grasp_unavailable": "没有覆盖抓取与放置的可达姿态",
    "pickup_unverified": "未确认书本被夹起", "pickup_visibility_unresolved": "多视角仍未确认持物", "pickup_not_held": "原位置仍有书本表面支持",
    "control_budget_exhausted": "耗尽2000控制步",
    "sequence_completed_native_goal_unconfirmed": "动作序列完成但官方目标未满足",
    "native_terminated": "环境终止", "ik_failed": "逆运动学求解失败",
    "incremental_ik_failed": "运动途中逆运动学求解失败",
}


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
        "failure_location": None, "policy_sha256": PINNED_RUNTIME["RSI5.py"],
        "runtime_fingerprint": FINGERPRINT, "evaluation_protocol": PROTOCOL, "scope": "feedback-informed retest of prior heldout layouts",
    }
    if summary["success"]:
        return summary
    objects, motions = result.get("objects") or [], result.get("motions") or []
    obj, motion = (objects[-1] if objects else {}), (motions[-1] if motions else {})
    phase = motion.get("phase") or obj.get("status") or "perception_or_planning"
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
    summary.update(failure_location=description, failure_details=details)
    return summary


def environment_command(gpu, extra):
    return ["bash", "-lc", 'source "$1"; export CUDA_VISIBLE_DEVICES="$2" MUJOCO_EGL_DEVICE_ID="$2" MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1; shift 2; exec python -B "$@"',
            "book-heldout", str(shared.ENV), str(gpu), str(Path(__file__).resolve()), *extra]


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
    assert shared.sha(work / "program.py") == PINNED_RUNTIME["RSI5.py"]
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
    from instance_tracker import install_tracking
    install_tracking(runner, ProgressAdapter)
    runner.PyRokiProvider = functools.partial(runner.PyRokiProvider, base_url="http://127.0.0.1:" + str(PORTS["pyroki"]))
    runner.ContactGraspNetProvider = functools.partial(runner.ContactGraspNetProvider, base_url="http://127.0.0.1:" + str(PORTS["contact_graspnet"]))
    signal.signal(signal.SIGTERM, shared.interrupted)
    signal.signal(signal.SIGINT, shared.interrupted)
    native, program_ok, error = case / "episode", False, None
    try:
        outcome = runner.run_program(benchmark="libero-pro", suite="obstacle_avoidance_L0", task_id=1,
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
    for i in STATES:
        old = read(OUTPUT / ("state_" + str(i)) / "evaluation.json")
        if old and (old.get("policy_sha256") != PINNED_RUNTIME["RSI5.py"] or
                    old.get("runtime_fingerprint") != FINGERPRINT or old.get("evaluation_protocol") != PROTOCOL):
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
    with (BASE / ".rsi5.lock").open("a") as lock:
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
            shutil.copyfile(BASE / "RSI5.py", work / "program.py")
            active, services = {}, None
            signal.signal(signal.SIGTERM, shared.interrupted)
            signal.signal(signal.SIGINT, shared.interrupted)
            try:
                with (work / "providers.log").open("ab") as log:
                    services = subprocess.Popen(["bash", "-lc", 'source "$1"; exec bash "$2" --profile "$3" --providers sam3,contact_graspnet,pyroki --log-dir "$4" --ready-timeout 600',
                        "book-test-providers", str(shared.ROOT / "env.sh"), str(work / "services.sh"), str(args.gpu), str(work / "providers")],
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
    if args.status:
        status(args.details)
    elif args.worker:
        worker(args)
    elif args.plan:
        verify_runtime()
        assert not set(STATES) & set(shared.DEV)
        shared.PORTS = PORTS
        shared.preflight(args)
        print(json.dumps({"states": STATES, "development_overlap": [], "action_budget": 2000,
                          "output": str(OUTPUT), "retained_files": "state_x/evaluation.json only",
                          "policy_sha256": PINNED_RUNTIME["RSI5.py"], "gpu": args.gpu, "sam_gpu": args.sam_gpu,
                          "simulation_gpus": args.simulation_gpus or [args.gpu],
                          "initial_free_memory_mib": initial_memory_requirements(
                              args, args.simulation_gpus or [args.gpu]),
                          "capture_videos": False, "record_keyframe_images": False,
                          "camera_resolution": [512, 512], "simulation_started": False}, ensure_ascii=False, indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()
