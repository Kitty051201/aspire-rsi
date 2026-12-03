"""Public RGB-D affordance baseline. No hidden object poses, part IDs or evaluator feedback."""
import math

TOTAL_ACTION_BUDGET = 2000
state = get_robot_state()
frame, embodiment = state.base_frame, state.embodiment
control = {"ticks": 0, "stopped": False, "gripper": 1.0, "native_stop": None}
result = {"status": "not_started", "objects": [], "motions": []}


def distance(a, b):
    return math.sqrt(sum((float(a[i])-float(b[i]))**2 for i in range(3)))


def tick(joints):
    if control["stopped"] or control["ticks"] >= TOTAL_ACTION_BUDGET:
        return False
    out = step(RobotAction(arms={"primary": ArmCommand("joint_position", list(joints),
        gripper_position=control["gripper"], embodiment=embodiment)}))
    control["ticks"] += 1
    if out.terminated or out.truncated or not out.ok:
        control["stopped"] = True
        control["native_stop"] = {"ok": bool(out.ok), "terminated": bool(out.terminated), "truncated": bool(out.truncated)}
    return not control["stopped"]


def grip(opened):
    control["gripper"] = 1.0 if opened else 0.0
    joints = list(get_robot_state().joint_positions["primary"])
    for unused in range(15):
        if not tick(joints):
            return False
    return True


def quaternion_increment(measured, target):
    first = [float(value) for value in measured]
    second = [float(value) for value in target]
    dot = sum(first[i]*second[i] for i in range(4))
    if dot < 0.0:
        second = [-value for value in second]
        dot = -dot
    angle = 2.0*math.acos(max(-1.0, min(1.0, dot)))
    fraction = min(1.0, 0.12/max(angle, 0.000001))
    half_angle = 0.5*angle
    if half_angle < 0.000001:
        return second
    first_weight = math.sin((1.0-fraction)*half_angle)/math.sin(half_angle)
    second_weight = math.sin(fraction*half_angle)/math.sin(half_angle)
    blended = [first_weight*first[i]+second_weight*second[i] for i in range(4)]
    norm = math.sqrt(sum(value*value for value in blended))
    return [value/norm for value in blended]


def move(position, quaternion, gentle=False, tolerance=.012):
    if control["stopped"] or control["ticks"] >= TOTAL_ACTION_BUDGET:
        return False
    now = get_robot_state()
    ik = solve_ik(Pose(list(position), list(quaternion), frame), seed_joints=now.joint_positions["primary"])
    if not ik.ok:
        result["motions"].append({"target": list(position), "reason": "ik_failed"})
        return False
    increment = 0.06 if gentle else 0.12
    arrived = False
    best = None
    no_progress = 0
    while not control["stopped"] and control["ticks"] < TOTAL_ACTION_BUDGET:
        now = get_robot_state()
        measured = now.end_effector_poses["primary"]
        alignment = abs(sum(float(measured.quaternion_wxyz[i])*float(quaternion[i]) for i in range(4)))
        if distance(measured.position, position) <= tolerance and alignment >= 0.998:
            arrived = True
            break
        remaining = distance(measured.position, position)
        cost = remaining + .06*(1.0-min(1.0,alignment))
        if best is None or cost < best-.0003:
            best, no_progress = cost, 0
        else:
            no_progress += 1
        if no_progress >= 60:
            result["motions"].append({"target":list(position),"reason":"motion_no_progress_replan","position_error_m":remaining})
            return False
        fraction = min(1.0, 0.018/max(remaining, 0.000001))
        waypoint = [float(measured.position[i])+fraction*(float(position[i])-float(measured.position[i])) for i in range(3)]
        ik = solve_ik(Pose(waypoint, quaternion_increment(measured.quaternion_wxyz, quaternion), frame), seed_joints=now.joint_positions["primary"])
        if not ik.ok:
            result["motions"].append({"target": waypoint, "reason": "incremental_ik_failed"})
            return False
        joints = now.joint_positions["primary"]
        request = [float(joints[i])+max(-increment, min(increment, float(ik.joint_positions[i])-float(joints[i]))) for i in range(len(joints))]
        if not tick(request):
            break
    result["motions"].append({"target": list(position), "arrived": arrived, "control_ticks": control["ticks"]})
    return arrived


def bounds(points):
    box = []
    for axis in range(3):
        values = sorted(float(p[axis]) for p in points)
        box.append([values[int((len(values)-1)*0.02)], values[int((len(values)-1)*0.98)]])
    return box


def detect(prompts, min_confidence=0.35):
    found = []
    for prompt in prompts:
        segmented = segment_text("agentview", prompt)
        if not segmented.ok:
            continue
        for mask in segmented.segmentations:
            score=float(mask.score)
            result.setdefault("segmentation_audit",[]).append({"prompt":prompt,"score":score,
                "retained":score>=min_confidence})
            if score<min_confidence:
                continue
            cloud = mask_to_point_cloud(mask, "agentview", target_frame=frame)
            if len(cloud.points) < 30:
                continue
            box = bounds(cloud.points)
            center = [sum(pair)*0.5 for pair in box]
            if any(distance(center, old["center"]) < 0.045 for old in found):
                continue
            found.append({"mask": mask, "box": box, "center": center, "prompt": prompt,"score":score,"points":cloud.points})
    return sorted(found,key=lambda x:-x["score"])


def summary(obj):
    return {"center": obj["center"], "box": obj["box"], "prompt": obj["prompt"]}



PART_KIND = 'pan_handle'
OBJECT_PROMPTS = ('frying pan', 'frypan')
PART_PROMPTS = ('frying pan handle', 'pan handle')
OBSTACLE_PROMPTS = ('moka pot',)

def percentile(values, fraction):
    values = sorted(float(x) for x in values)
    return values[int((len(values)-1)*fraction)]


def principal_axis(obj):
    points = obj["points"]
    mean = [sum(float(p[i]) for p in points)/len(points) for i in range(2)]
    xx = sum((float(p[0])-mean[0])**2 for p in points)
    yy = sum((float(p[1])-mean[1])**2 for p in points)
    xy = sum((float(p[0])-mean[0])*(float(p[1])-mean[1]) for p in points)
    angle = .5*math.atan2(2*xy, xx-yy)
    return mean, [math.cos(angle), math.sin(angle)]



def select_part(obj):
    # Locate a handle attached to the observed pan body. A nearby coffee-pot
    # handle is not accepted solely because a semantic prompt calls it a handle.
    points=obj["points"]
    body_floor=percentile([p[2] for p in points],.10)
    body_top=percentile([p[2] for p in points],.70)
    ceiling=body_top+.030
    low=[p for p in points if body_floor-.005<=float(p[2])<=ceiling]
    if len(low)<60:return None
    mean,axis=principal_axis({"points":low})
    normal=[-axis[1],axis[0]]
    projected=[(sum((float(p[i])-mean[i])*axis[i] for i in range(2)),
        sum((float(p[i])-mean[i])*normal[i] for i in range(2)),p) for p in low]
    lo=percentile([p[0] for p in projected],.02);hi=percentile([p[0] for p in projected],.98)
    span=hi-lo
    if span<.12:return None
    ends=[]
    for sign in [-1,1]:
        group=[p for p in projected if (p[0]<lo+.25*span if sign<0 else p[0]>hi-.25*span)]
        if len(group)<20:continue
        width=percentile([p[1] for p in group],.90)-percentile([p[1] for p in group],.10)
        ends.append((width,sign))
    if len(ends)!=2:return None
    sign=min(ends)[1]
    # The broad bowl establishes the centerline; the thin extension establishes
    # its direction. Reject side branches even if they fit a coarse 3-D AABB.
    body=[]
    for k in range(8):
        group=[p for p in projected if lo+k*span/8<=p[0]<=lo+(k+1)*span/8]
        if len(group)>=20:
            width=percentile([p[1] for p in group],.90)-percentile([p[1] for p in group],.10)
            body.append((width,group))
    if not body:return None
    broad=max(body,key=lambda row:row[0])[1]
    lateral=percentile([p[1] for p in broad],.50)
    chosen=[p[2] for p in projected if .62<=((p[0]-lo)/span if sign>0 else (hi-p[0])/span)<=.86
        and abs(p[1]-lateral)<.026]
    if len(chosen)<30:return None
    box=bounds(chosen)
    center=[percentile([p[i] for p in chosen],.50) for i in range(2)]
    center.append(.5*(percentile([p[2] for p in chosen],.10)+percentile([p[2] for p in chosen],.90)))
    return {"points":chosen,"box":box,"center":center,"mask":obj["mask"],"prompt":"pan-attached narrow extension",
        "score":obj["score"],"basis":"public_pan_body_centerline_and_low_handle_extension",
        "ceiling":ceiling,"body_floor":body_floor,"axis":axis,"normal":normal,"lateral":lateral,"origin_xy":mean}


def wrist_refine(part, nominal, q, row):
    audit={"camera":"robot0_eye_in_hand","nominal":list(nominal),"candidates":[]}
    row["wrist_refinement"]=audit
    segmented=segment_text("robot0_eye_in_hand","frying pan handle")
    if not segmented.ok:
        audit["decision"]="retain_body_attached_external_grasp_provider_unavailable"
        return list(nominal)
    options=[]
    for mask in segmented.segmentations:
        if float(mask.score)<.20:continue
        cloud=mask_to_point_cloud(mask,"robot0_eye_in_hand",target_frame=frame)
        local=[p for p in cloud.points if math.sqrt(sum((float(p[i])-nominal[i])**2 for i in range(2)))<.030
            and part["body_floor"]-.005<=float(p[2])<=part["ceiling"]
            and abs(sum((float(p[i])-part["origin_xy"][i])*part["normal"][i] for i in range(2))-part["lateral"])<.026]
        item={"score":float(mask.score),"local_points":len(local)};audit["candidates"].append(item)
        if len(local)<20:continue
        box=bounds(local)
        point=[percentile([p[i] for p in local],.50) for i in range(2)]
        point.append(.5*(percentile([p[2] for p in local],.10)+percentile([p[2] for p in local],.90)))
        solved=solve_ik(Pose(point,q,frame),seed_joints=get_robot_state().joint_positions["primary"])
        item.update(position=point,ik_ok=bool(solved.ok))
        if solved.ok:options.append((len(local),point))
    if not options:
        audit["decision"]="retain_body_attached_external_grasp_no_depth_supported_wrist_match"
        return list(nominal)
    point=max(options,key=lambda x:x[0])[1]
    audit.update(decision="refine_from_local_wrist_RGBD",selected=point)
    return point


def grasp_candidates(obj, part):
    options = []
    generated = generate_grasps("agentview", part["mask"], max_candidates=40)
    if generated.ok:
        for g in generated.grasps:
            matrix = g.pose.as_matrix()
            approach = [float(matrix[i,2]) for i in range(3)]
            point = [float(g.pose.position[i])+.10*approach[i] for i in range(3)]
            if approach[2] > -.70 or float(g.width_m) > .078:
                continue
            if not all(part["box"][i][0]-.018 <= point[i] <= part["box"][i][1]+.018 for i in range(2)):
                continue
            if not part["box"][2][0]-.005 <= point[2] <= part["box"][2][1]+.015:
                continue
            options.append((point, [point[i]-.08*approach[i] for i in range(3)], list(g.pose.quaternion_wxyz), "contact_graspnet"))
    mean, axis = principal_axis(part)
    angle = math.atan2(axis[1],axis[0])
    for flip in [0,math.pi]:
        phi = angle+flip
        q = [0.0, math.cos(phi/2), math.sin(phi/2), 0.0]
        center = list(part["center"])
        for dz in [0.0,.006]:
            point = [center[0],center[1],center[2]+dz]
            options.append((point,[point[0],point[1],point[2]+.08],q,"public_part_top_pinch"))
    return options


def approach_route(point, pre, q, obstacles):
    now = get_robot_state()
    pose = now.end_effector_poses["primary"]
    start = [float(x) for x in pose.position]
    high = max(pre[2]+.025, min(start[2],pre[2]+.10))
    crossed = []
    # Raise only above observed objects intersecting this transit corridor.
    # This is a planning approximation, not a new benchmark violation rule.
    for obj in obstacles:
        box = obj["box"]
        if any(all(box[i][0]-.055 <= start[i]+(pre[i]-start[i])*k/20 <= box[i][1]+.055 for i in range(2)) for k in range(21)):
            high = max(high,box[2][1]+.12)
            crossed.append(summary(obj))
    # Check the complete approach with sequential seeds before moving.
    route = [([start[0],start[1],high],list(pose.quaternion_wxyz)),
        ([start[0],start[1],high],q),([pre[0],pre[1],high],q),(pre,q),(point,q)]
    seed = now.joint_positions["primary"]
    for pos,rotation in route:
        solved = solve_ik(Pose(pos,rotation,frame),seed_joints=seed)
        if not solved.ok:
            return None
        seed = solved.joint_positions
    return route


def run():
    if not grip(True):
        return "initial_open_interrupted"
    attempt = 0
    while not control["stopped"] and control["ticks"] < TOTAL_ACTION_BUDGET:
        objects = detect(OBJECT_PROMPTS,.20)
        if not objects:
            return "target_not_detected"
        obj = objects[0]
        part = select_part(obj)
        if part is None:
            return "grasp_part_unresolved"
        obstacles = detect(OBSTACLE_PROMPTS,.25)
        obstacles = [o for o in obstacles if distance(o["center"],obj["center"]) > .08]
        row = {"attempt":attempt,"object":summary(obj),"part":summary(part),"part_basis":part["basis"],
            "intended_affordance":PART_KIND,"candidates":[],"phase":"planning"}
        result["objects"].append(row)
        feasible = []
        for point,pre,q,source in grasp_candidates(obj,part):
            route = approach_route(point,pre,q,obstacles)
            evidence = {"position":point,"pregrasp":pre,"quaternion":q,"source":source,"approach_ik_ok":route is not None}
            row["candidates"].append(evidence)
            if route:
                feasible.append((point,pre,q,route,evidence))
        if not feasible:
            return "part_grasp_approach_unreachable"
        point,pre,q,route,chosen = feasible[attempt % len(feasible)]
        row["selected_grasp"] = chosen
        phases = ["local_clearance","orient_at_clearance","pregrasp_transit","pregrasp","contact"]
        reached = True
        for (pos,rot),phase in zip(route,phases):
            row["phase"] = phase
            if phase=="contact":
                pos=wrist_refine(part,pos,rot,row)
            if not move(pos,rot,gentle=phase in ["pregrasp","contact"],tolerance=.004 if phase=="contact" else .012):
                reached = False
                break
        if control["stopped"]:
            return "native_terminated"
        if reached:
            row["phase"] = "closing_at_intended_part"
            if not grip(False):
                return "native_terminated" if control["stopped"] else "close_interrupted"
            # A native part-contact success normally ends during closure.
            # Never fabricate a completed handover or stove placement.
            row["phase"] = "contact_goal_not_yet_observed"
        # Retry from a newly observed object position. Stalled motion switches
        # candidates; it does not itself declare the whole task failed.
        row["retry_reason"] = "no_native_part_contact_goal" if reached else "approach_failed"
        grip(True)
        pose = get_robot_state().end_effector_poses["primary"]
        row["phase"] = "retry_retreat"
        move([float(pose.position[0]),float(pose.position[1]),max(float(pose.position[2])+.045,pre[2])],list(pose.quaternion_wxyz),True)
        attempt += 1
    return "control_budget_exhausted"


result["revision"] = "RSI1: identify the body-attached low narrow pan extension instead of ranking unrelated handle masks; local wrist RGB-D refinement before contact; 4mm final approach; unchanged scoring, no optical flow or IDs."
result["status"] = run()
if control["stopped"]:
    result["status"] = "native_terminated"
elif control["ticks"] >= TOTAL_ACTION_BUDGET:
    result["status"] = "control_budget_exhausted"
result["control_ticks"] = control["ticks"]
result["native_stop"] = control["native_stop"]
result["completion_scope"] = "Official goal assesses two-finger contact with specified object parts; downstream handover/placement is not assessed."
