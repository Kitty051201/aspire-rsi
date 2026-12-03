"""Public RGB-D, SAM3/GraspNet, measured incremental PyRoki baseline."""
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


def move(position, quaternion, gentle=False):
    if control["stopped"] or control["ticks"] >= TOTAL_ACTION_BUDGET:
        return False
    now = get_robot_state()
    ik = solve_ik(Pose(list(position), list(quaternion), frame), seed_joints=now.joint_positions["primary"])
    if not ik.ok:
        result["motions"].append({"target": list(position), "reason": "ik_failed"})
        return False
    increment = 0.06 if gentle else 0.12
    arrived = False
    while not control["stopped"] and control["ticks"] < TOTAL_ACTION_BUDGET:
        now = get_robot_state()
        measured = now.end_effector_poses["primary"]
        alignment = abs(sum(float(measured.quaternion_wxyz[i])*float(quaternion[i]) for i in range(4)))
        if distance(measured.position, position) <= 0.012 and alignment >= 0.998:
            arrived = True
            break
        remaining = distance(measured.position, position)
        fraction = min(1.0, 0.018/max(remaining, 0.000001))
        waypoint = [float(measured.position[i])+fraction*(float(position[i])-float(measured.position[i])) for i in range(3)]
        ik = solve_ik(Pose(waypoint, list(quaternion), frame), seed_joints=now.joint_positions["primary"])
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


def run():
    # All geometry below comes from public RGB-D, never simulator object poses.
    stoves = detect(("flat stove", "black stove cooktop"))
    bowls = detect(("black bowl", "akita black bowl"), min_confidence=.20)
    plates = detect(("plate", "porcelain plate"))
    bottles = detect(("bottle", "glass bottle", "perfume bottle"),min_confidence=.002)
    boxes = detect(("white box",),min_confidence=.30)
    relations=[]
    for box in boxes:
        for bottle in bottles:
            if (all(box["box"][i][0]-.015<=bottle["center"][i]<=box["box"][i][1]+.015 for i in range(2))
                and abs(box["box"][2][1]-bottle["box"][2][0])<.04
                and .06<bottle["box"][2][1]-bottle["box"][2][0]<.30
                and all(bottle["box"][i][1]-bottle["box"][i][0]<.13 for i in range(2))):
                relations.append((box["score"]*bottle["score"],box,bottle))
    if relations:
        relation=max(relations,key=lambda x:x[0]);boxes=[relation[1]];bottles=[relation[2]]
    else:boxes=[];bottles=[]
    stoves=stoves[:1]
    plates=plates[:1]
    result["perception"] = {"stoves":[summary(x) for x in stoves],
        "bowls":[summary(x) for x in bowls],"plates":[summary(x) for x in plates],
        "protected":[summary(x) for x in bottles+boxes]}
    if len(stoves)!=1 or len(plates)!=1 or len(bottles)!=1 or len(boxes)!=1:
        return "scene_identity_unresolved"
    stove,plate = stoves[0],plates[0]
    candidates = [obj for obj in bowls if all(stove["box"][i][0]-.025 <= obj["center"][i]
        <= stove["box"][i][1]+.025 for i in range(2)) and
        abs(obj["box"][2][0]-stove["box"][2][1])<.07]
    if len(candidates)!=1:
        return "bowl_on_stove_identity_unresolved"
    bowl=candidates[0]; protected=bottles+boxes
    item={"object":"bowl_on_stove","selection":summary(bowl),"status":"grasp_generation"}
    result["objects"].append(item)
    generated=generate_grasps("agentview",bowl["mask"],max_candidates=40)
    if not generated.ok:
        return "grasp_generation_failed"
    feasible=[]
    audit=item.setdefault("grasp_candidates",[])
    for grasp in generated.grasps:
        matrix=grasp.pose.as_matrix()
        approach=[float(matrix[i,2]) for i in range(3)]
        # Shared public CGN hand-base -> PyRoki EEF calibration, retained from RSI22.
        position=[float(grasp.pose.position[i])+.10*approach[i] for i in range(3)]
        q=list(grasp.pose.quaternion_wxyz)
        pre=[position[i]-.08*approach[i] for i in range(3)]
        row={"score":float(grasp.score),"width_m":float(grasp.width_m),"approach":approach}
        audit.append(row)
        if approach[2]>-.5 or not .005<float(grasp.width_m)<=.08:
            row["rejected"]="non_downward_or_width_unavailable";continue
        if any(abs(position[i]-bowl["center"][i])>.12 for i in range(2)):
            row["rejected"]="outside_target_neighborhood";continue
        seed=get_robot_state().joint_positions["primary"]
        pre_ik=solve_ik(Pose(pre,q,frame),seed_joints=seed)
        contact_ik=solve_ik(Pose(position,q,frame),seed_joints=pre_ik.joint_positions if pre_ik.ok else seed)
        if not pre_ik.ok or not contact_ik.ok:
            row["rejected"]="pregrasp_or_contact_ik_failed";continue
        row["accepted"]=True
        feasible.append((grasp,position,pre,q))
    if not feasible or max(bowl["box"][i][1]-bowl["box"][i][0] for i in range(2)) > .08:
        feasible=[]
        # A bowl exceeds the opening; pinch one visible rim instead of spanning its body.
        radii=[.5*(bowl["box"][i][1]-bowl["box"][i][0]) for i in range(2)]
        for index in range(12):
            theta=2*math.pi*index/12
            phi=theta+math.pi/2
            q=[0.0,math.cos(phi/2),math.sin(phi/2),0.0]
            position=[bowl["center"][0]+.94*radii[0]*math.cos(theta),
                bowl["center"][1]+.94*radii[1]*math.sin(theta),bowl["box"][2][1]-.013]
            pre=[position[0],position[1],position[2]+.08]
            seed=get_robot_state().joint_positions["primary"]
            ready=solve_ik(Pose(pre,q,frame),seed_joints=seed)
            contact=solve_ik(Pose(position,q,frame),seed_joints=ready.joint_positions if ready.ok else seed)
            audit.append({"source":"public_RGBD_rim","angle":theta,"position":position,
                "pre_ik":bool(ready.ok),"contact_ik":bool(contact.ok)})
            if ready.ok and contact.ok:feasible.append((None,position,pre,q))
    if not feasible:
        return "reachable_rim_grasp_unavailable"
    planned_high=max([obj["box"][2][1] for obj in protected]+[bowl["box"][2][1],plate["box"][2][1]])+.12
    end_to_end=[]
    for candidate in feasible:
        cg,cp,cpre,cq=candidate
        landing=[plate["center"][i]+cp[i]-bowl["center"][i] for i in range(2)]
        landing_z=plate["box"][2][1]+cp[2]-bowl["box"][2][0]+.005
        seed=get_robot_state().joint_positions["primary"]
        begin=solve_ik(Pose([cpre[0],cpre[1],planned_high],cq,frame),seed_joints=seed)
        carry=solve_ik(Pose(landing+[planned_high],cq,frame),seed_joints=seed)
        place=solve_ik(Pose(landing+[landing_z],cq,frame),seed_joints=carry.joint_positions if carry.ok else seed)
        audit.append({"source":"whole_task_endpoint_reachability","position":cp,
            "landing_eef":landing+[landing_z],"approach_ok":bool(begin.ok),
            "carry_ok":bool(carry.ok),"place_ok":bool(place.ok)})
        if begin.ok and carry.ok and place.ok:
            end_to_end.append((landing[0]**2+landing[1]**2,candidate))
    if not end_to_end:return "whole_task_reachable_grasp_unavailable"
    grasp,position,pre,q=min(end_to_end,key=lambda row:row[0])[1]
    item["grasp"]={"public_eef_position":position,"quaternion":q,
        "source":"public_RGBD_rim" if grasp is None else "contact_graspnet",
        "raw_handbase_position":None if grasp is None else list(grasp.pose.position),
        "score":None if grasp is None else float(grasp.score)}
    # Baseline: conservative overhead transfer, one grasp attempt, native contact monitor.
    high=planned_high
    current=list(get_robot_state().end_effector_poses["primary"].position)
    item["status"]="approach"
    if not grip(True) or not move([current[0],current[1],high],
        list(get_robot_state().end_effector_poses["primary"].quaternion_wxyz)):
        return "initial_clearance_failed"
    if not move([pre[0],pre[1],high],q) or not move(pre,q,gentle=True) or not move(position,q,gentle=True):
        return "grasp_approach_failed"
    item["status"]="closing"
    if not grip(False):return "gripper_close_interrupted"
    closure=list(get_robot_state().end_effector_poses["primary"].position)
    offset=closure[2]-bowl["box"][2][0]
    item["status"]="lift"
    probe_z=max(closure[2]+.08,bowl["box"][2][1]+.055)
    if not move([closure[0],closure[1],probe_z],q,gentle=True):return "lift_failed"
    visible=detect(("black bowl",),min_confidence=.20)
    item["lift_observations"]=[summary(obj) for obj in visible]
    item["measured_lift_eef"]=list(get_robot_state().end_effector_poses["primary"].position)
    lifted=[obj for obj in visible if distance(obj["center"][:2]+[0.0],bowl["center"][:2]+[0.0])<.09
        and obj["box"][2][0]>bowl["box"][2][0]+.035]
    # Separate a held body from a merged support mask using public motion and RGB-D.
    observed_eef=list(get_robot_state().end_effector_poses["primary"].position)
    delta=[observed_eef[i]-closure[i] for i in range(3)]
    expected=[[bowl["box"][i][0]+delta[i],bowl["box"][i][1]+delta[i]] for i in range(3)]
    components=[];checks=[]
    for obj in visible:
        points=[point for point in obj["points"] if all(expected[i][0]-.02<=float(point[i])<=expected[i][1]+.02 for i in range(3))]
        check={"point_count":len(points),"expected_body_box":expected,"source":"motion_registered_public_RGBD"}
        checks.append(check)
        if len(points)<50:continue
        region=bounds(points);heights=sorted(float(point[2]) for point in points)
        median=heights[len(heights)//2]
        shape=all(region[i][1]-region[i][0]>=.45*(bowl["box"][i][1]-bowl["box"][i][0]) for i in range(2))
        supported=(delta[2]>.04 and shape and region[2][1]-region[2][0]>=.015
            and median>bowl["box"][2][1]+.02 and abs(median-.5*sum(expected[2]))<.025)
        check.update(observed_component_box=region,median_z=median,shape_supported=shape,verified=supported)
        if supported:components.append(check)
    item["held_component_checks"]=checks
    item["lift_verified"]=bool(lifted or components)
    if not item["lift_verified"]:return "lift_unverified"
    if not move([closure[0],closure[1],high],q,gentle=True):return "carry_clearance_failed"
    # Preserve grasp offset; land the bowl center on the visually localized plate.
    target=[plate["center"][i]+closure[i]-bowl["center"][i] for i in range(2)]
    release_z=plate["box"][2][1]+offset+.005
    item["target_eef"]=[target[0],target[1],release_z]
    item["status"]="transport"
    if not move(target+[high],q):return "transport_failed"
    item["status"]="placement"
    if not move(target+[release_z],q,gentle=True) or not grip(True):return "release_failed"
    item["status"]="released"
    if control["stopped"]:return "native_terminated"
    if not move(target+[high],q,gentle=True):return "retreat_failed"
    # Release completed is not success; leave final task/safety judgement to the environment.
    while not control["stopped"] and control["ticks"]<TOTAL_ACTION_BUDGET:
        if not tick(list(get_robot_state().joint_positions["primary"])):break
    return "release_sequence_completed_native_goal_unconfirmed"


result["status"]=run()
if control["stopped"]:result["status"]="native_terminated"
elif control["ticks"]>=TOTAL_ACTION_BUDGET:result["status"]="control_budget_exhausted"
result["control_ticks"]=control["ticks"]
result["native_stop"]=control["native_stop"]


