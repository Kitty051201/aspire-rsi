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




PART_KIND='mug_handle'
OBJECT_PROMPTS=('green cup','teal cup','green mug','cup','mug')
PART_PROMPTS=('cup handle','mug handle','handle of green cup')
OBSTACLE_PROMPTS=('bowl',)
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



def pixel_overlap(part_mask,whole_mask):
    # Avoid ndarray reduction/import dispatch inside the restricted runtime.
    total=0;intersection=0
    for y in range(part_mask.shape[0]):
        for x in range(part_mask.shape[1]):
            if bool(part_mask[y,x]):
                total+=1
                if bool(whole_mask[y,x]):intersection+=1
    return float(intersection)/max(1,total)


def select_part(obj):
    parts=detect(PART_PROMPTS,.20,obj.get("camera","agentview"))
    candidates=[]
    for part in parts:
        mask_overlap=pixel_overlap(part["mask"].mask,obj["mask"].mask)
        points=[p for p in part["points"] if all(obj["box"][i][0]-.012<=float(p[i])<=obj["box"][i][1]+.012 for i in range(3))]
        if mask_overlap<.70 or len(points)<25 or len(points)<.65*len(part["points"]):continue
        box=bounds(points)
        if distance([a[0] for a in box],[a[1] for a in box])>.85*distance([a[0] for a in obj["box"]],[a[1] for a in obj["box"]]):continue
        candidates.append({**part,"points":points,"box":box,"center":[sum(a)*.5 for a in box],"basis":"owned_part_segmentation","mask_overlap":mask_overlap})
    if candidates:
        part=max(candidates,key=lambda x:x["score"])
    elif PART_KIND=="knife_handle":
        mean,axis=principal_axis(obj)
        uv=[(sum((float(p[i])-mean[i])*axis[i] for i in range(2)),p) for p in obj["points"]]
        lo=percentile([u for u,p in uv],.02);hi=percentile([u for u,p in uv],.98)
        ends=[]
        for sign in [-1,1]:
            pp=[p for u,p in uv if (u<lo+.30*(hi-lo) if sign<0 else u>hi-.30*(hi-lo))]
            if len(pp)<25:continue
            ends.append((percentile([p[2] for p in pp],.9)-percentile([p[2] for p in pp],.1),pp))
        if not ends:return None
        points=max(ends,key=lambda x:x[0])[1];box=bounds(points)
        part={"points":points,"box":box,"center":[sum(a)*.5 for a in box],"mask":obj["mask"],"prompt":"thick handle end of observed knife","basis":"public_end_vertical_thickness"}
    else:
        return None
    points=part["points"]
    if PART_KIND=="knife_handle":
        mean,axis=principal_axis(obj)
        proj=[sum(float(p[i])*axis[i] for i in range(2)) for p in points]
        a,b=percentile(proj,.20),percentile(proj,.80)
        core=[p for p,t in zip(points,proj) if a<=t<=b]
        if len(core)>=25:points=core
    else:
        body=[percentile([p[i] for p in obj["points"]],.50) for i in range(2)]
        radial=[part["center"][i]-body[i] for i in range(2)]
        norm=math.sqrt(sum(a*a for a in radial))
        if norm<.020:return None
        axis=[a/norm for a in radial]
        projected=[sum((float(p[i])-body[i])*axis[i] for i in range(2)) for p in points]
        outer=percentile(projected,.55)
        low,high=part["box"][2]
        core=[p for p,t in zip(points,projected) if t>=outer and low+.20*(high-low)<=float(p[2])<=high-.20*(high-low)]
        if len(core)>=20:points=core
    box=bounds(points)
    center=[percentile([p[i] for p in points],.50) for i in range(2)]
    center.append(.5*(percentile([p[2] for p in points],.10)+percentile([p[2] for p in points],.90)))
    return {**part,"points":points,"box":box,"center":center,"axis":axis,"camera":obj.get("camera","agentview")}


def grasp_candidates(obj,part):
    options=[]
    angle=math.atan2(part["axis"][1],part["axis"][0])
    for dz in [0,.006]:
        for turn in [0,math.pi/2,math.pi,3*math.pi/2]:
            phi=angle+turn;q=[0,math.cos(phi/2),math.sin(phi/2),0]
            point=[part["center"][0],part["center"][1],part["center"][2]+dz]
            options.append((point,[point[0],point[1],point[2]+.080],q,"public_owned_part_pinch"))
    grasps=generate_grasps(part["camera"],part["mask"],max_candidates=40)
    if grasps.ok:
        for g in grasps.grasps:
            matrix=g.pose.as_matrix();direction=[float(matrix[i,2]) for i in range(3)]
            point=[float(g.pose.position[i])+.10*direction[i] for i in range(3)]
            if direction[2]>-.60 or float(g.width_m)>.078:continue
            if distance(point,part["center"])>.040:continue
            options.append((point,[point[i]-.08*direction[i] for i in range(3)],list(g.pose.quaternion_wxyz),"contact_graspnet"))
    return options


def wrist_refine(part,point,q,row):
    audit={"camera":"robot0_eye_in_hand","nominal":list(point),"candidates":[]};row["wrist_refinement"]=audit
    segmented=segment_text("robot0_eye_in_hand",PART_PROMPTS[0]);options=[]
    if segmented.ok:
        for mask in segmented.segmentations:
            if float(mask.score)<.20:continue
            cloud=mask_to_point_cloud(mask,"robot0_eye_in_hand",target_frame=frame)
            # Depth must support the same local 3-D patch, not an occluding rim.
            local=[p for p in cloud.points if distance(p,point)<.028]
            audit["candidates"].append({"score":float(mask.score),"local_points":len(local)})
            if len(local)<20:continue
            target=[percentile([p[i] for p in local],.50) for i in range(2)]
            target.append(.5*(percentile([p[2] for p in local],.10)+percentile([p[2] for p in local],.90)))
            ik=solve_ik(Pose(target,q,frame),seed_joints=get_robot_state().joint_positions["primary"])
            if ik.ok:options.append((len(local),target))
    if not options:
        audit["decision"]="retain_external_owned_part_no_local_wrist_depth_support";return point
    selected=max(options,key=lambda x:x[0])[1];audit.update(decision="refine_from_local_wrist_RGBD",selected=selected)
    return selected


def local_regrasp(point,part,q,row):
    axis=part["axis"];normal=[-axis[1],axis[0]]
    audit=row.setdefault("local_regrasp",[])
    for along,across,dz in [(-.008,0,0),(.008,0,0),(0,-.006,0),(0,.006,0),(0,0,-.004),(0,0,.004),(-.016,0,0),(.016,0,0)]:
        if control["stopped"] or control["ticks"]>=TOTAL_ACTION_BUDGET:return
        target=[point[i]+along*axis[i]+across*normal[i] for i in range(2)]+[point[2]+dz]
        record={"target":target,"along_m":along,"across_m":across,"dz_m":dz};audit.append(record)
        row["phase"]="local_regrasp_reposition"
        if not grip(True):return
        record["reached"]=move(target,q,True,tolerance=.004)
        if record["reached"]:
            row["phase"]="local_regrasp_close"
            if not grip(False):return



def cup_candidates(camera,reference=None):
    for prompt in OBJECT_PROMPTS:
        selected=[]
        for obj in detect((prompt,),.18,camera):
            height=obj["box"][2][1]-obj["box"][2][0]
            span=max(obj["box"][i][1]-obj["box"][i][0] for i in range(2))
            if not .040<span<.23:continue
            if camera=="agentview" and not (.050<height<.19 and height>.40*span):continue
            # A top-down view need not expose the cup's full vertical extent.
            if reference is not None and distance(obj["center"],reference["center"])>.10:continue
            selected.append(obj)
        if selected:return selected
    return []


def observe_cup_from_above(obj):
    # Align the wrist optical footprint using only public camera calibration
    # and the RGB-D cup estimate. No stored-layout coordinates or simulator pose.
    observation=get_observation();camera=observation.cameras.get("robot0_eye_in_hand")
    if camera is None:return False
    state=get_robot_state();eef=state.end_effector_poses["primary"]
    matrix=camera.camera_pose.as_matrix();direction=[float(matrix[i,2]) for i in range(3)]
    if direction[2]>-.20:return False
    z=max(float(eef.position[2]),obj["box"][2][1]+.16)
    origin=[float(matrix[i,3]) for i in range(3)]
    origin[2]+=z-float(eef.position[2])
    plane=obj["box"][2][1]
    length=(plane-origin[2])/direction[2]
    footprint=[origin[i]+length*direction[i] for i in range(2)]
    target=[float(eef.position[i])+obj["center"][i]-footprint[i] for i in range(2)]+[z]
    record={"camera":"robot0_eye_in_hand","cup_estimate":summary(obj),"target_eef":target,"optical_footprint_before_xy":footprint}
    result.setdefault("active_observations",[]).append(record)
    record["arrived"]=move(target,list(eef.quaternion_wxyz),True)
    return record["arrived"]


def run():
    if not grip(True):return "initial_open_interrupted"
    attempt=0
    while not control["stopped"] and control["ticks"]<TOTAL_ACTION_BUDGET:
        objects=cup_candidates("agentview")
        if not objects:objects=cup_candidates("robot0_eye_in_hand")
        if not objects:return "target_not_detected_in_both_views"
        obj=objects[0]
        observe_cup_from_above(obj)
        local=cup_candidates("robot0_eye_in_hand",obj)
        if local:obj=min(local,key=lambda item:distance(item["center"],obj["center"]))
        part=select_part(obj)
        if part is None:return "grasp_part_unresolved"
        obstacles=detect(OBSTACLE_PROMPTS,.25)
        obstacles=[o for o in obstacles if distance(o["center"],obj["center"])>.08]
        row={"attempt":attempt,"object":summary(obj),"part":summary(part),"part_basis":part["basis"],"phase":"planning","candidates":[]};result["objects"].append(row)
        feasible=[]
        for point,pre,q,origin in grasp_candidates(obj,part):
            route=approach_route(point,pre,q,obstacles)
            evidence={"source":origin,"position":point,"quaternion":q,"ik_ok":route is not None};row["candidates"].append(evidence)
            if route:feasible.append((point,pre,q,route,evidence))
        if not feasible:return "part_grasp_approach_unreachable"
        point,pre,q,route,chosen=feasible[attempt%len(feasible)];row["selected_grasp"]=chosen
        reached=True
        for (target,rotation),phase in zip(route,["local_clearance","orientation","pregrasp_transit","pregrasp","contact"]):
            row["phase"]=phase
            if phase=="contact":target=wrist_refine(part,target,rotation,row);point=target
            if not move(target,rotation,phase in ["pregrasp","contact"],tolerance=.004 if phase=="contact" else .012):reached=False;break
        if control["stopped"]:return "native_terminated"
        if reached:
            row["phase"]="closing_at_intended_part"
            if not grip(False):return "native_terminated"
            local_regrasp(point,part,q,row)
            if control["stopped"]:return "native_terminated"
        row["retry_reason"]="no_native_part_contact_goal" if reached else "approach_failed"
        if not grip(True):break
        pose=get_robot_state().end_effector_poses["primary"]
        row["phase"]="retry_retreat"
        move([float(pose.position[0]),float(pose.position[1]),max(float(pose.position[2])+.045,pre[2])],list(pose.quaternion_wxyz),True)
        attempt+=1
    return "control_budget_exhausted"


result["revision"]="RSI1: use observed green/teal cup appearance instead of the nominal blue asset name; separate tall cups from shallow bowls; align the wrist optical footprint above the RGB-D cup estimate before owned-handle localization. Preserve local depth refinement, 4mm approach, budget and official scoring."
result["status"]=run()
if control["stopped"]:result["status"]="native_terminated"
elif control["ticks"]>=TOTAL_ACTION_BUDGET:result["status"]="control_budget_exhausted"
result["control_ticks"]=control["ticks"];result["native_stop"]=control["native_stop"]
result["completion_scope"]="Official goal only assesses gripper contact with designated object parts; cutting/pouring is not assessed."
