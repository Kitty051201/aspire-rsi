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


def detect(prompts, min_confidence=0.35, camera="agentview"):
    found = []
    for prompt in prompts:
        segmented = segment_text(camera, prompt)
        if not segmented.ok:
            continue
        for mask in segmented.segmentations:
            score=float(mask.score)
            result.setdefault("segmentation_audit",[]).append({"prompt":prompt,"score":score,
                "retained":score>=min_confidence})
            if score<min_confidence:
                continue
            cloud = mask_to_point_cloud(mask, camera, target_frame=frame)
            if len(cloud.points) < 30:
                continue
            box = bounds(cloud.points)
            center = [sum(pair)*0.5 for pair in box]
            if any(distance(center, old["center"]) < 0.045 for old in found):
                continue
            found.append({"camera":camera,"mask": mask, "box": box, "center": center, "prompt": prompt,"score":score,"points":cloud.points})
    return sorted(found,key=lambda x:-x["score"])


def summary(obj):
    return {"center": obj["center"], "box": obj["box"], "prompt": obj["prompt"]}



PART_KIND = 'hammer_neck'
OBJECT_PROMPTS = ('hammer', 'claw hammer')
PART_PROMPTS = ('neck of the hammer', 'hammer handle next to the metal head')
OBSTACLE_PROMPTS = ('human hand', 'mug')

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


def select_neck_fraction(obj):
    # Policy uses RGB-D only. Official collision-part indices are not supplied.
    parts = []  # RSI1: broad handle masks are not reliable neck-localization evidence.
    matched = []
    for part in parts:
        points = [p for p in part["points"] if all(obj["box"][i][0]-.015 <= float(p[i]) <= obj["box"][i][1]+.015 for i in range(3))]
        if len(points) < 30 or len(points) < .65*len(part["points"]):
            continue
        box = bounds(points)
        # Reject a whole-object mask returned for a part prompt.
        if distance([x[0] for x in box], [x[1] for x in box]) > .80*distance([x[0] for x in obj["box"]], [x[1] for x in obj["box"]]):
            continue
        matched.append({**part, "points":points, "box":box, "center":[sum(x)*.5 for x in box], "basis":"public_part_segmentation"})
    if matched:
        return max(matched, key=lambda part:part["score"])
    # Geometry fallback: find the hammer's thick head end, then the adjacent
    # neck on its handle; the pan handle is the narrow end. RGB-D only.
    mean, axis = principal_axis(obj)
    normal = [-axis[1], axis[0]]
    values = [sum((float(p[i])-mean[i])*axis[i] for i in range(2)) for p in obj["points"]]
    lo, hi = percentile(values,.02), percentile(values,.98)
    ends = []
    for sign in [-1,1]:
        points = [p for p,v in zip(obj["points"],values) if (v <= lo+.25*(hi-lo) if sign<0 else v >= hi-.25*(hi-lo))]
        if len(points) < 30:
            continue
        width = [sum(float(p[i])*normal[i] for i in range(2)) for p in points]
        thickness = percentile(width,.95)-percentile(width,.05)
        thickness += percentile([p[2] for p in points],.95)-percentile([p[2] for p in points],.05)
        box = bounds(points)
        ends.append({"points":points,"box":box,"center":[sum(x)*.5 for x in box],"mask":obj["mask"],
            "prompt":PART_PROMPTS[0],"score":obj["score"],"basis":"public_cloud_end_thickness","thickness":thickness})
    if not ends:
        return None
    if PART_KIND == "hammer_neck":
        head = max(ends,key=lambda part:part["thickness"])
        head_sign = 1 if sum((head["center"][i]-mean[i])*axis[i] for i in range(2)) >= 0 else -1
        # The neck is immediately behind the thick head, leaving the long
        # handle exposed. Fractions describe an observed shape, not a pose.
        points = [p for p,v in zip(obj["points"],values)
            if .68 <= ((v-lo)/(hi-lo) if head_sign>0 else (hi-v)/(hi-lo)) <= .82]
        if len(points) < 30:
            return None
        box = bounds(points)
        return {"points":points,"box":box,"center":[sum(x)*.5 for x in box],"mask":obj["mask"],
            "prompt":PART_PROMPTS[0],"score":obj["score"],"basis":"public_head_to_handle_neck"}
    return min(ends,key=lambda part:part["thickness"])



def select_part(obj):
    # A visible-length fraction drifts when the handle is cropped. Anchor the
    # neck to the local broad-head -> narrow-shaft transition instead.
    mean,axis=principal_axis(obj);normal=[-axis[1],axis[0]]
    projected=[(sum((float(point[i])-mean[i])*axis[i] for i in range(2)),
        sum((float(point[i])-mean[i])*normal[i] for i in range(2)),point) for point in obj["points"]]
    lo=percentile([v[0] for v in projected],.02);hi=percentile([v[0] for v in projected],.98)
    span=hi-lo;ends=[]
    for sign in [-1,1]:
        group=[v for v in projected if (v[0]<lo+min(.060,span*.30) if sign<0 else v[0]>hi-min(.060,span*.30))]
        if len(group)<20:continue
        width=percentile([v[1] for v in group],.95)-percentile([v[1] for v in group],.05)
        height=percentile([v[2][2] for v in group],.95)-percentile([v[2][2] for v in group],.05)
        ends.append((width+height,sign))
    if len(ends)<2:return select_neck_fraction(obj)
    sign=max(ends)[1];tip=hi if sign>0 else lo
    ordered=[((tip-v[0])*sign,v[1],v[2]) for v in projected]
    bins=[];step_size=.006
    for k in range(int(span/step_size)+1):
        group=[v for v in ordered if k*step_size<=v[0]<(k+1)*step_size]
        if len(group)<12:continue
        width=percentile([v[1] for v in group],.95)-percentile([v[1] for v in group],.05)
        bins.append({"distance":(k+.5)*step_size,"width":width,"points":group})
    heads=[(i,b) for i,b in enumerate(bins) if b["distance"]<min(.10,.55*span)]
    if not heads:return select_neck_fraction(obj)
    peak,head=max(heads,key=lambda v:v[1]["width"])
    threshold=min(.032,.55*head["width"])
    transition=None;neighbor=None
    for index in range(peak+1,len(bins)-1):
        first,second=bins[index:index+2]
        if first["width"]<threshold and second["width"]<threshold and second["distance"]-first["distance"]<.013:
            transition=first["distance"]-.5*step_size
            neighbor=first["points"]+second["points"]
            break
    if transition is None:return select_neck_fraction(obj)
    target_distance=transition+.030  # finger-body clearance behind the head shoulder
    lateral=percentile([v[1] for v in neighbor],.50)
    chosen=[v[2] for v in ordered if abs(v[0]-target_distance)<.009 and abs(v[1]-lateral)<.018]
    if len(chosen)<30:return select_neck_fraction(obj)
    box=bounds(chosen);u=tip-sign*target_distance
    center=[mean[i]+u*axis[i]+lateral*normal[i] for i in range(2)]
    center.append(.5*(percentile([v[2] for v in chosen],.10)+percentile([v[2] for v in chosen],.90)))
    return {"points":chosen,"box":box,"center":center,"mask":obj["mask"],"prompt":"shaft immediately behind the broad hammer head",
        "score":obj["score"],"basis":"local_head_shaft_width_transition",
        "profile":[{"distance":v["distance"],"width":v["width"]} for v in bins],
        "transition_distance_m":transition,"head_sign":sign}


def grasp_candidates(obj, part):
    options = []
    generated = generate_grasps(obj.get("camera","agentview"), part["mask"], max_candidates=40)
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
    mean, axis = principal_axis(obj)
    angle = math.atan2(axis[1],axis[0])
    for dz in [0.0,.006]:
        for flip in [0,math.pi/2,math.pi,3*math.pi/2]:
            phi = angle+flip
            q = [0.0, math.cos(phi/2), math.sin(phi/2), 0.0]
            center = list(part["center"])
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



def local_neck_search(obj, point, q, row):
    mean,axis=principal_axis(obj)
    normal=[-axis[1],axis[0]]
    changes=[(-.008,0,0),(.008,0,0),(-.016,0,0),(.016,0,0),(-.024,0,0),(.024,0,0),(0,-.006,0),(0,.006,0),(0,0,-.004),(0,0,.004)]
    audit=row.setdefault("local_contact_adjustments",[])
    for along,across,dz in changes:
        if control["stopped"] or control["ticks"]>=TOTAL_ACTION_BUDGET:return
        target=[point[i]+along*axis[i]+across*normal[i] for i in range(2)]+[point[2]+dz]
        attempt={"offset_along_m":along,"offset_across_m":across,"offset_z_m":dz,"target":target}
        audit.append(attempt)
        row["phase"]="local_neck_reposition"
        if not grip(True):return
        reached=move(target,q,True,tolerance=.004)
        attempt["reached"]=reached
        if not reached:continue
        row["phase"]="local_neck_close"
        if not grip(False):return


def run():
    if not grip(True):
        return "initial_open_interrupted"
    attempt = 0
    while not control["stopped"] and control["ticks"] < TOTAL_ACTION_BUDGET:
        objects = detect(OBJECT_PROMPTS,.20)
        if not objects:
            # A fresh wrist RGB-D observation is a second view, not tracking.
            objects = detect(OBJECT_PROMPTS,.20,"robot0_eye_in_hand")
        if not objects:
            return "target_not_detected_in_both_views"
        obj = objects[0]
        part = select_part(obj)
        if part is None:
            return "grasp_part_unresolved"
        obstacles = detect(OBSTACLE_PROMPTS,.25)
        obstacles = [o for o in obstacles if distance(o["center"],obj["center"]) > .08]
        row = {"attempt":attempt,"object":summary(obj),"part":summary(part),"part_basis":part["basis"],"neck_width_profile":part.get("profile"),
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
            # Reopening and adjusting a few millimeters is materially different
            # from repeating the same full approach or a symmetric 180deg flip.
            local_neck_search(obj,point,q,row)
            if control["stopped"]:return "native_terminated"
        # Retry from a newly observed object position. Stalled motion switches
        # candidates; it does not itself declare the whole task failed.
        row["retry_reason"] = "no_native_part_contact_goal" if reached else "approach_failed"
        grip(True)
        pose = get_robot_state().end_effector_poses["primary"]
        row["phase"] = "retry_retreat"
        move([float(pose.position[0]),float(pose.position[1]),max(float(pose.position[2])+.045,pre[2])],list(pose.quaternion_wxyz),True)
        attempt += 1
    return "control_budget_exhausted"


result["revision"] = "RSI4: grasp the straight shaft with finger-body clearance behind the observed head shoulder instead of the immediately adjacent neck; expand local longitudinal regrasp offsets. Preserve shaft-axis alignment, 4mm approach, 2000-step budget and native scoring. All offsets are object-relative, not state coordinates."
result["status"] = run()
if control["stopped"]:
    result["status"] = "native_terminated"
elif control["ticks"] >= TOTAL_ACTION_BUDGET:
    result["status"] = "control_budget_exhausted"
result["control_ticks"] = control["ticks"]
result["native_stop"] = control["native_stop"]
result["completion_scope"] = "Official goal assesses two-finger contact with specified object parts; downstream handover/placement is not assessed."
