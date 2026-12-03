"""RSI7: use local clearance and short routes for body side-grasp retries."""
import math

TOTAL_ACTION_BUDGET = 2000
MOTION_PROGRESS_WINDOW = 80
MOTION_PROGRESS_EPSILON_M = 0.001
TARGET_REFRESH_STEPS = 10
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
    for unused in range(35):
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


def move(position, quaternion, gentle=False, phase="motion", tolerance=0.012, alignment_threshold=0.998, tracking=None):
    if control["stopped"] or control["ticks"] >= TOTAL_ACTION_BUDGET:
        return False
    initial_target = list(position)
    refreshed_at = None
    if tracking is not None:
        update = refresh_grasp_target(tracking)
        if not update["ok"]:
            result["motions"].append({"phase":phase,"target":list(position),"reason":update["reason"],"arrived":False,"control_ticks":control["ticks"]})
            return False
        position = list(update["position"])
        refreshed_at = control["ticks"]
    now = get_robot_state()
    ik = solve_ik(Pose(list(position), list(quaternion), frame), seed_joints=now.joint_positions["primary"])
    if not ik.ok:
        result["motions"].append({"target": list(position), "reason": "ik_failed"})
        return False
    increment = 0.06 if gentle else 0.12
    started_at = control["ticks"]
    arrived = False
    reason = "environment_or_budget_stopped"
    progress_at = started_at
    progress_score = None
    while not control["stopped"] and control["ticks"] < TOTAL_ACTION_BUDGET:
        now = get_robot_state()
        measured = now.end_effector_poses["primary"]
        alignment = abs(sum(float(measured.quaternion_wxyz[i])*float(quaternion[i]) for i in range(4)))
        near = distance(measured.position,position) <= tolerance and alignment >= alignment_threshold
        stalled = control["ticks"]-progress_at >= MOTION_PROGRESS_WINDOW
        if tracking is not None and refreshed_at != control["ticks"] and (
            control["ticks"]-refreshed_at >= TARGET_REFRESH_STEPS or near or stalled):
            update = refresh_grasp_target(tracking)
            if not update["ok"]:
                reason = update["reason"]
                break
            shift = distance(position,update["position"])
            position = list(update["position"])
            refreshed_at = control["ticks"]
            if shift >= 0.002:
                progress_score = None
                progress_at = control["ticks"]
            now = get_robot_state()
            measured = now.end_effector_poses["primary"]
            alignment = abs(sum(float(measured.quaternion_wxyz[i])*float(quaternion[i]) for i in range(4)))
        if distance(measured.position, position) <= tolerance and alignment >= alignment_threshold:
            arrived = True
            reason = "arrived"
            break
        remaining = distance(measured.position, position)
        angle = 2.0*math.acos(max(-1.0,min(1.0,alignment)))
        # A lack of progress abandons this motion, not the episode. Rotation
        # counts as progress too; every physical recovery step uses the same
        # global budget. This is not a local attempt deadline.
        score = remaining+0.06*angle
        if progress_score is None or score <= progress_score-MOTION_PROGRESS_EPSILON_M:
            progress_score = score
            progress_at = control["ticks"]
        if control["ticks"]-progress_at >= MOTION_PROGRESS_WINDOW:
            reason = "motion_stagnated_retry_required"
            break
        fraction = min(1.0, 0.018/max(remaining, 0.000001))
        waypoint = [float(measured.position[i])+fraction*(float(position[i])-float(measured.position[i])) for i in range(3)]
        next_quaternion = quaternion_increment(measured.quaternion_wxyz, quaternion)
        ik = solve_ik(Pose(waypoint, next_quaternion, frame), seed_joints=now.joint_positions["primary"])
        if not ik.ok:
            reason = "incremental_ik_failed"
            break
        joints = now.joint_positions["primary"]
        delta = [float(ik.joint_positions[i])-float(joints[i]) for i in range(len(joints))]
        largest = max(abs(value) for value in delta)
        scale = min(1.0, increment/max(largest, 0.000001))
        request = [float(joints[i])+scale*delta[i] for i in range(len(joints))]
        if not tick(request):
            break
    final_pose = get_robot_state().end_effector_poses["primary"]
    result["motions"].append({"phase":phase,"target":list(position),"quaternion":list(quaternion),
        "initial_target":initial_target,"visual_target_tracking":tracking is not None,
        "measured":list(final_pose.position),"position_error_m":distance(final_pose.position,position),
        "arrived":arrived,"reason":reason,"start_tick":started_at,"control_ticks":control["ticks"],
        "no_progress_ticks":control["ticks"]-progress_at})
    return arrived


def bounds(points):
    box = []
    for axis in range(3):
        values = sorted(float(p[axis]) for p in points)
        box.append([values[int((len(values)-1)*0.02)], values[int((len(values)-1)*0.98)]])
    return box


def image_box_iou(a, b):
    intersection = max(0.0, min(a[2], b[2])-max(a[0], b[0]))*max(0.0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union > 0.0 else 0.0


def mask_iou(a, b):
    # Plain Python avoids NumPy reduction lazy imports in the public executor.
    intersection, union = 0, 0
    for first_row, second_row in zip(a.tolist(), b.tolist()):
        for first, second in zip(first_row, second_row):
            if first or second:
                union += 1
                if first and second:
                    intersection += 1
    return float(intersection)/union if union else 0.0


def detect(prompts, role="moka_pots"):
    # Alias scores are evidence, not an instruction to union every proposed mask.
    found, audit = [], []
    for prompt in prompts:
        segmented = segment_text("agentview", prompt)
        if not segmented.ok:
            audit.append({"prompt": prompt, "accepted": False, "reason": "segmentation_failed"})
            continue
        for mask in segmented.segmentations:
            score = float(mask.score)
            row = {"prompt": prompt, "score": score, "accepted": False}
            audit.append(row)
            if score < 0.50:
                row["reason"] = "low_semantic_confidence"
                continue
            image_box = mask.box_xyxy
            if image_box is None:
                row["reason"] = "missing_image_extent"
                continue
            image_box = [float(value) for value in image_box]
            row["image_box"] = image_box
            height, width = mask.mask.shape
            if image_box[0] <= 0.0 or image_box[1] <= 0.0 or image_box[2] >= width-1 or image_box[3] >= height-1:
                row["reason"] = "image_boundary_clipped_identity_uncertain"
                continue
            cloud = mask_to_point_cloud(mask, "agentview", target_frame=frame)
            if len(cloud.points) < 30:
                row["reason"] = "insufficient_public_depth"
                continue
            box = bounds(cloud.points)
            center = [sum(pair)*0.5 for pair in box]
            if not all(math.isfinite(value) for pair in box for value in pair) or any(pair[1] <= pair[0] for pair in box):
                row["reason"] = "invalid_public_geometry"
                continue
            candidate = {"mask": mask, "box": box, "center": center, "prompt": prompt, "score": score, "image_box": image_box, "role": role,"points":cloud.points}
            duplicate = None
            for old_index, old in enumerate(found):
                if image_box_iou(image_box, old["image_box"]) >= 0.65 or mask_iou(mask.mask, old["mask"].mask) >= 0.50:
                    duplicate = old_index
                    break
            if duplicate is not None:
                if score > found[duplicate]["score"]:
                    found[duplicate] = candidate
                    row.update(accepted=True, reason="stronger_alias_replaced_same_identity")
                else:
                    row["reason"] = "duplicate_identity_weaker_alias"
                continue
            row.update(accepted=True, reason="confident_complete_depth_supported_identity")
            found.append(candidate)
    found.sort(key=lambda obj: -obj["score"])
    result.setdefault("perception_audit", []).append({"role":role,"candidates":audit,"retained":[summary(obj) for obj in found]})
    return found


def summary(obj):
    return {"center": obj["center"], "box": obj["box"], "prompt": obj["prompt"], "confidence":obj["score"], "image_box":obj["image_box"], "role":obj["role"]}


def distinct_pots(pots):
    return len(pots) == 2 and mask_iou(pots[0]["mask"].mask, pots[1]["mask"].mask) < 0.10 and image_box_iou(pots[0]["image_box"], pots[1]["image_box"]) < 0.15


def strict_envelope(observed_box, xy_offset, bottom_offset):
    return {"xy_margins":[max(0.045,0.5*float(observed_box[axis][1]-observed_box[axis][0])+abs(float(xy_offset[axis])))+0.025 for axis in range(2)],
        "downward_allowance":max(float(bottom_offset),0.10),"vertical_extra":0.045}


def strict_columns(protected, envelope):
    return [{"xy":[[float(obj["box"][axis][0])-envelope["xy_margins"][axis],float(obj["box"][axis][1])+envelope["xy_margins"][axis]] for axis in range(2)],
        "ceiling":float(obj["box"][2][1])+envelope["downward_allowance"]+0.045,"role":obj["role"]} for obj in protected]


def segment_hits_column(start, finish, column):
    # Public TCP/object proxy only. Closed XY boundary is conservative; RSI20
    # equality at obstacle_top+down+.045 counts as sufficient overflight.
    if min(float(start[2]),float(finish[2])) >= column["ceiling"]:
        return False
    lo, hi = 0.0, 1.0
    for axis in range(3):
        first, delta = float(start[axis]),float(finish[axis])-float(start[axis])
        lower, upper = (column["xy"][axis] if axis < 2 else (-math.inf,column["ceiling"]))
        if abs(delta) < 0.000000001:
            if first < lower or first > upper:
                return False
            continue
        near, far = (lower-first)/delta,(upper-first)/delta
        if near > far:
            near, far = far, near
        lo, hi = max(lo,near),min(hi,far)
        if lo > hi:
            return False
    return True


def strict_routes(start, finish, protected, envelope):
    columns = strict_columns(protected,envelope)
    heights = [max(float(start[2]),float(finish[2])),min(float(start[2]),float(finish[2])),max([float(start[2]),float(finish[2])]+[obj["ceiling"] for obj in columns])]
    routes = []
    # Try the actual straight segment before lift-traverse-lower constructions.
    if not any(segment_hits_column(start,finish,obj) for obj in columns):
        routes.append((distance(start,finish),[list(finish)]))
    for height in heights:
        rectangles = [obj["xy"] for obj in columns if obj["ceiling"] > height]
        start_xy, finish_xy = list(start[:2]),list(finish[:2])
        nodes = [start_xy,finish_xy]
        for rectangle in rectangles:
            for x in (rectangle[0][0]-0.005,rectangle[0][1]+0.005):
                for y in (rectangle[1][0]-0.005,rectangle[1][1]+0.005):
                    nodes.append([x,y])
        distances, previous, visited = [1000000.0]*len(nodes),[None]*len(nodes),[]
        distances[0] = 0.0
        for unused in range(len(nodes)):
            available = [i for i in range(len(nodes)) if i not in visited]
            if not available:
                break
            current = min(available,key=lambda i:distances[i])
            if distances[current] >= 1000000.0:
                break
            visited.append(current)
            if current == 1:
                break
            for neighbor in available:
                a,b = nodes[current]+[height],nodes[neighbor]+[height]
                if any(segment_hits_column(a,b,obj) for obj in columns):
                    continue
                candidate = distances[current]+distance(a,b)
                if candidate < distances[neighbor]:
                    distances[neighbor],previous[neighbor] = candidate,current
        if distances[1] >= 1000000.0:
            continue
        indices, current = [],1
        while current is not None:
            indices.append(current)
            current = previous[current]
        indices.reverse()
        xy_routes = [[nodes[i] for i in indices[1:]]]
        detour_rectangles = list(rectangles)
        if rectangles:
            detour_rectangles.append([[min(rect[axis][0] for rect in rectangles),max(rect[axis][1] for rect in rectangles)] for axis in range(2)])
        for rectangle in detour_rectangles:
            for lateral_x in (rectangle[0][0]-0.005,rectangle[0][1]+0.005):
                xy_routes.append([[lateral_x,start_xy[1]],[lateral_x,finish_xy[1]],finish_xy])
            for lateral_y in (rectangle[1][0]-0.005,rectangle[1][1]+0.005):
                xy_routes.append([[start_xy[0],lateral_y],[finish_xy[0],lateral_y],finish_xy])
        for xy_route in xy_routes:
            route = [list(start[:2])+[height]]+[point+[height] for point in xy_route]+[list(finish)]
            points = [list(start)]+route
            if any(segment_hits_column(points[i],points[i+1],obj) for i in range(len(points)-1) for obj in columns):
                continue
            length = sum(distance(points[i],points[i+1]) for i in range(len(points)-1))
            if not any(route == item[1] for item in routes):
                routes.append((length,route))
    routes.sort(key=lambda item:item[0])
    return [item[1] for item in routes]


def strict_ik_route(start, finish, quaternion, protected, envelope, seed):
    reports = []
    routes = strict_routes(start,finish,protected,envelope)
    for route in routes:
        current_seed, feasible = seed,True
        for waypoint in route:
            solved = solve_ik(Pose(waypoint,quaternion,frame),seed_joints=current_seed)
            if not solved.ok:
                feasible = False
                break
            current_seed = solved.joint_positions
        reports.append({"route":route,"ik_ok":feasible})
        if feasible:
            return {"ok":True,"route":route,"checks":reports,"envelope":envelope,"final_joints":list(current_seed)}
    return {"ok":False,"reason":"strict_geometry_unresolved" if not routes else "strict_route_ik_unavailable","checks":reports,"envelope":envelope}


def provider_grasp_record(grasp):
    return {"pose":grasp.pose,"width_m":float(grasp.width_m),"contact_point":list(grasp.metadata["contact_point"]),
        "source":"contact_graspnet","pose_origin":"CGN_HAND_BASE","provider_score":float(grasp.score)}


def grasp_handbase_pose(grasp):
    if grasp["pose_origin"] == "PUBLIC_EEF":
        pose = grasp["pose"]
        matrix = pose.as_matrix()
        return Pose([float(pose.position[i])-0.10*float(matrix[i,2]) for i in range(3)],list(pose.quaternion_wxyz),frame)
    return grasp["pose"]


def grasp_width(grasp):
    return float(grasp["width_m"])


def grasp_contact(grasp):
    return grasp["contact_point"]


def grasp_public_eef_pose(grasp):
    # CGN translation is hand-base. Invert the existing public PyRoki
    # EEF-to-panda_hand calibration; retain its .10, not a tuned .097.
    if grasp["pose_origin"] == "PUBLIC_EEF":
        return grasp["pose"]
    raw_pose = grasp["pose"]
    matrix = raw_pose.as_matrix()
    position = [float(raw_pose.position[i])+0.10*float(matrix[i,2]) for i in range(3)]
    return Pose(position,list(raw_pose.quaternion_wxyz),frame)


def empty_gripper_envelope(grasp, quaternion):
    raw_pose = grasp_handbase_pose(grasp)
    raw_matrix = raw_pose.as_matrix()
    contact = grasp_contact(grasp)
    contact_local = [sum(float(raw_matrix[j,i])*(float(contact[j])-float(raw_pose.position[j])) for j in range(3)) for i in range(3)]
    # The client's local-Z90 correction puts the raw CGN baseline on local Y.
    # Public reach/width proxy from hand-base to contact, relative to EEF.
    local_points = [[0.0,0.0,0.0]]
    for center in ([0.0,0.0,-0.10],[contact_local[0],contact_local[1],contact_local[2]-0.10]):
        for sign in (-1.0,1.0):
            local_points.append([center[0],center[1]+sign*0.5*grasp_width(grasp),center[2]])
    rotation = Pose([0.0,0.0,0.0],list(quaternion),frame).as_matrix()
    points = [[sum(float(rotation[axis,j])*point[j] for j in range(3)) for axis in range(3)] for point in local_points]
    proxy_box = [[min(point[i] for point in points),max(point[i] for point in points)] for i in range(3)]
    center = [0.5*sum(pair) for pair in proxy_box]
    envelope = strict_envelope(proxy_box,[-center[0],-center[1]],-proxy_box[2][0])
    envelope.update(modeled_body="empty_gripper_public_reach_width_proxy",proxy_box_relative_eef=proxy_box,
        rotation_downward_allowance=max(0.10,max(math.sqrt(sum(value*value for value in point)) for point in local_points)))
    return envelope


def side_entry_plan(grasp, pot, protected, current_state):
    eef_pose = grasp_public_eef_pose(grasp)
    position = [float(value) for value in eef_pose.position]
    quaternion = [float(value) for value in eef_pose.quaternion_wxyz]
    matrix = eef_pose.as_matrix()
    approach = [float(matrix[i,2]) for i in range(3)]
    reach = distance(grasp_contact(grasp),grasp_handbase_pose(grasp).position)
    now = current_state.end_effector_poses["primary"]
    transit_envelope = empty_gripper_envelope(grasp,now.quaternion_wxyz)
    envelope = empty_gripper_envelope(grasp,quaternion)
    failures,plans = [],[]
    for stand_off in (0.08,0.5*reach,reach):
        pre = [position[i]-stand_off*approach[i] for i in range(3)]
        columns = strict_columns(protected,envelope)
        if any(segment_hits_column(pre,position,obj) for obj in columns):
            failures.append({"stand_off":stand_off,"reason":"strict_final_side_approach_blocked","envelope":envelope})
            continue
        rotation_down = max(envelope["rotation_downward_allowance"],transit_envelope["rotation_downward_allowance"])
        # Rotate near the approach, farther back, or near the measured hand XY.
        # A distant bottle no longer dictates any of these rotation heights.
        clearance = rotation_down+0.025
        anchors = [list(pre),[pre[i]-clearance*approach[i] for i in range(3)],list(now.position)]
        for anchor in anchors:
            orientation_point,clearance_report = local_rotation_point(anchor,pot,protected,rotation_down,pre[2])
            transit = strict_ik_route(list(now.position),orientation_point,list(now.quaternion_wxyz),protected,transit_envelope,current_state.joint_positions["primary"])
            if not transit["ok"]:
                failures.append({"stand_off":stand_off,"reason":"strict_entry_transit_unresolved","transit":transit})
                continue
            rotation = solve_ik(Pose(orientation_point,quaternion,frame),seed_joints=transit["final_joints"])
            if not rotation.ok:
                failures.append({"stand_off":stand_off,"reason":"side_orientation_ik_unavailable"})
                continue
            descent = strict_ik_route(orientation_point,pre,quaternion,protected,envelope,rotation.joint_positions)
            grasp_ik = solve_ik(Pose(position,quaternion,frame),seed_joints=descent.get("final_joints",rotation.joint_positions))
            if not descent["ok"] or not grasp_ik.ok:
                failures.append({"stand_off":stand_off,"reason":"strict_side_entry_ik_unavailable","descent":descent})
                continue
            path = [list(now.position)]+transit["route"]+descent["route"]+[position]
            length = sum(distance(path[i],path[i+1]) for i in range(len(path)-1))
            plans.append({"ok":True,"stand_off":stand_off,"pregrasp":pre,"orientation_point":orientation_point,
                "transit":transit,"approach_route":descent["route"]+[position],"envelope":envelope,
                "handbase_position":list(grasp_handbase_pose(grasp).position),"public_eef_position":position,"public_tool_offset_local_z":0.10,
                "source":grasp["source"],"path_length_m":length,"rotation_clearance":clearance_report})
    if plans:
        plans.sort(key=lambda plan:plan["path_length_m"])
        plans[0]["rejected_alternatives"] = failures
        return plans[0]
    return {"ok":False,"reason":"no_strict_feasible_side_entry","alternatives":failures}


def local_rotation_point(anchor,pot,protected,radius,approach_z):
    # All-angle empty-hand proxy; preserve the strict padding for protected
    # objects. Also leave room above the observed tabletop and target pot.
    height = max(float(approach_z),float(pot["box"][2][0])+radius+0.025)
    relevant = []
    for obj in [pot]+protected:
        padding = radius+0.025
        if all(obj["box"][i][0]-padding <= float(anchor[i]) <= obj["box"][i][1]+padding for i in range(2)):
            extra = 0.025 if obj is pot else 0.045
            required = float(obj["box"][2][1])+radius+extra
            height = max(height,required)
            relevant.append({"role":obj.get("role","target_pot"),"required_height":required})
    return [float(anchor[0]),float(anchor[1]),height],{"height":height,"rotation_radius_m":radius,"nearby_objects":relevant}


def quantile(values,fraction):
    ordered = sorted(float(value) for value in values)
    return ordered[int((len(ordered)-1)*fraction)]


def body_geometry(pot):
    bottom,top = pot["box"][2]
    low,high = bottom+0.20*(top-bottom),bottom+0.70*(top-bottom)
    band = [point for point in pot["points"] if low <= float(point[2]) <= high]
    if len(band) < 20:
        return {"ok":False,"reason":"body_depth_support_insufficient"}
    center = [quantile([p[i] for p in band],0.50) for i in range(2)]
    radii = [max(0.001,0.5*(quantile([p[i] for p in band],0.90)-quantile([p[i] for p in band],0.10))) for i in range(2)]
    core = [p for p in band if sum(((float(p[i])-center[i])/radii[i])**2 for i in range(2)) <= 1.6]
    if len(core) < 20:
        return {"ok":False,"reason":"body_core_support_insufficient"}
    center = [0.5*(quantile([p[i] for p in core],0.10)+quantile([p[i] for p in core],0.90)) for i in range(2)]
    return {"ok":True,"points":core,"center":center,"radii":radii,"low":low,"high":high,
        "height_levels":[quantile([p[2] for p in core],f) for f in (0.35,0.50,0.65)]}


def body_grasp_evidence(grasp,pot,body):
    pose = grasp_public_eef_pose(grasp)
    matrix = pose.as_matrix()
    closing = [float(matrix[i,1]) for i in range(3)]
    contact = grasp_contact(grasp)
    evidence = {"ok":False,"closing_axis":closing,"contact_height_fraction":(float(contact[2])-pot["box"][2][0])/max(0.001,pot["box"][2][1]-pot["box"][2][0])}
    if abs(closing[2]) > 0.50:
        evidence["reason"] = "closing_axis_not_horizontal_across_body"
        return evidence
    if not body["low"] <= float(contact[2]) <= body["high"] or not body["low"] <= float(pose.position[2]) <= body["high"]:
        evidence["reason"] = "contact_or_jaw_center_outside_body_height_band"
        return evidence
    radial = sum(((float(contact[i])-body["center"][i])/body["radii"][i])**2 for i in range(2))
    if radial > 1.6:
        evidence["reason"] = "contact_outside_trimmed_body_cross_section"
        return evidence
    projections = [sum(float(p[i])*closing[i] for i in range(3)) for p in body["points"]]
    width = quantile(projections,0.90)-quantile(projections,0.10)
    evidence["body_closing_width_m"] = width
    if width > grasp_width(grasp):
        evidence["reason"] = "body_projection_wider_than_gripper_opening"
        return evidence
    evidence.update(ok=True,reason="horizontal_body_closure_supported")
    return evidence


def failure_distance(grasp,pot,record):
    pose = grasp_public_eef_pose(grasp)
    relative = [float(pose.position[i])-pot["center"][i] for i in range(3)]
    dot = abs(sum(float(pose.quaternion_wxyz[i])*record["quaternion"][i] for i in range(4)))
    return distance(relative,record["relative_eef"]) <= 0.015 and dot >= 0.99


def previously_failed(grasp,pot,failed):
    if not failed:
        return False
    matrix = grasp_public_eef_pose(grasp).as_matrix()
    previous = Pose([0.0,0.0,0.0],failed[-1]["quaternion"],frame).as_matrix()
    # Change the approach direction, not merely the height of the same grasp.
    return sum(float(matrix[i,2])*float(previous[i,2]) for i in range(3)) >= 0.8660254037844386


def failure_penalty(grasp,pot,failed):
    return 0.25*sum(1 for record in failed if failure_distance(grasp,pot,record))


def remember_failure(grasp,pot,failed,reason):
    pose = grasp_public_eef_pose(grasp)
    failed.append({"relative_eef":[float(pose.position[i])-pot["center"][i] for i in range(3)],
        "quaternion":list(pose.quaternion_wxyz),"reason":reason})


def geometric_body_candidates(pot,protected,body,failed,attempt):
    candidates = []
    audit = []
    attempt["geometric_body_candidates"] = audit
    # Horizontal hand Z approaches the body; horizontal hand Y closes across it.
    for yaw_index in range(8):
        yaw = yaw_index*math.pi/4.0
        approach = [math.cos(yaw),math.sin(yaw),0.0]
        closing = [-math.sin(yaw),math.cos(yaw),0.0]
        # Rotation columns: X=Y cross Z, Y=closing, Z=approach.
        matrix = [[0.0,closing[0],approach[0]],[0.0,closing[1],approach[1]],[-1.0,0.0,0.0]]
        quaternion = quaternion_from_matrix(matrix)
        height = body["height_levels"][len(failed)%len(body["height_levels"])]
        position = body["center"]+[height]
        contact = min(body["points"],key=lambda p:distance(p,position))
        grasp = {"pose":Pose(position,quaternion,frame),"width_m":0.08,"contact_point":list(contact),"source":"geometric_body_skill","pose_origin":"PUBLIC_EEF","provider_score":None}
        evidence = body_grasp_evidence(grasp,pot,body)
        row = {"source":"geometric_body_skill","pose_origin":"PUBLIC_EEF","direction_index":yaw_index,"public_eef_position":position,"quaternion":quaternion,"body_evidence":evidence}
        audit.append(row)
        if not evidence["ok"] or previously_failed(grasp,pot,failed):
            row["reason"] = evidence["reason"] if not evidence["ok"] else "immediate_failed_pose_avoided"
            continue
        plan = side_entry_plan(grasp,pot,protected,get_robot_state())
        if not plan["ok"]:
            row.update(reason="strict_geometric_entry_unresolved",entry_plan=plan)
            continue
        length = sum(distance(plan["transit"]["route"][i],plan["transit"]["route"][i+1]) for i in range(len(plan["transit"]["route"])-1))
        rank = -length-failure_penalty(grasp,pot,failed)
        row.update(reason="strict_body_skill_candidate",rank=rank)
        candidates.append((rank,grasp,plan))
    candidates.sort(key=lambda value:-value[0])
    return (candidates[0][1],candidates[0][2]) if candidates else None


def quaternion_from_matrix(matrix):
    # Stable matrix-to-quaternion conversion using the dominant diagonal branch.
    trace = matrix[0][0]+matrix[1][1]+matrix[2][2]
    if trace > 0.0:
        scale = 2.0*math.sqrt(trace+1.0)
        values = [0.25*scale,(matrix[2][1]-matrix[1][2])/scale,(matrix[0][2]-matrix[2][0])/scale,(matrix[1][0]-matrix[0][1])/scale]
    else:
        axis = max(range(3),key=lambda i:matrix[i][i])
        j,k = (axis+1)%3,(axis+2)%3
        scale = 2.0*math.sqrt(max(0.0,1.0+matrix[axis][axis]-matrix[j][j]-matrix[k][k]))
        vector = [0.0,0.0,0.0]
        vector[axis] = 0.25*scale
        vector[j] = (matrix[j][axis]+matrix[axis][j])/scale
        vector[k] = (matrix[k][axis]+matrix[axis][k])/scale
        values = [(matrix[k][j]-matrix[j][k])/scale]+vector
    norm = math.sqrt(sum(value*value for value in values))
    return [value/norm for value in values]


def observation_reposition(pot,protected,view_index,report):
    current = get_robot_state()
    pose = current.end_effector_poses["primary"]
    # Known public hand-base/EEF calibration and maximum Panda opening.
    proxy = {"pose":Pose(list(pose.position),list(pose.quaternion_wxyz),frame),"width_m":0.08,
        "contact_point":list(pose.position),"source":"observation_proxy","pose_origin":"PUBLIC_EEF"}
    envelope = empty_gripper_envelope(proxy,pose.quaternion_wxyz)
    height = pot["box"][2][1]+0.10
    spacing = [0.5*(pot["box"][i][1]-pot["box"][i][0])+0.10 for i in range(2)]
    checks = []
    report["observation_reposition"] = checks
    for offset in range(4):
        direction = (view_index+offset)%4
        displacement = ([spacing[0],0.0],[0.0,spacing[1]],[-spacing[0],0.0],[0.0,-spacing[1]])[direction]
        target = [pot["center"][i]+displacement[i] for i in range(2)]+[height]
        if distance(target,pose.position) <= 0.02:
            checks.append({"direction":direction,"reason":"already_at_view"})
            continue
        route = strict_ik_route(list(pose.position),target,list(pose.quaternion_wxyz),protected,envelope,current.joint_positions["primary"])
        checks.append({"direction":direction,"plan":route})
        if not route["ok"]:
            continue
        before = control["ticks"]
        for point in route["route"]:
            if not move(point,list(pose.quaternion_wxyz),phase="active_reobservation"):
                return False
        return control["ticks"] > before
    report["blocked_reason"] = "no_strict_ik_feasible_observation_reposition"
    return False


def execute_grasp_attempt(grasp,entry,pot,protected,attempt):
    pose = grasp_public_eef_pose(grasp)
    q,p = list(pose.quaternion_wxyz),list(pose.position)
    attempt["grasp"] = {"source":grasp["source"],
        "pose_origin":grasp["pose_origin"],
        "public_eef_position":p,"quaternion":q,"provider_score":grasp.get("provider_score")}
    attempt["entry"] = entry
    attempt["closed"] = False
    if not grip(True):
        return "opening_interrupted"
    current_q = list(get_robot_state().end_effector_poses["primary"].quaternion_wxyz)
    for point in entry["transit"]["route"]:
        if not move(point,current_q,phase="strict_body_entry_transit"):
            return "entry_transit_failed"
    if not move(entry["orientation_point"],q,phase="body_grasp_orientation"):
        return "entry_orientation_failed"
    for point_index,point in enumerate(entry["approach_route"]):
        final = point_index == len(entry["approach_route"])-1
        tracking = grasp_tracking_context(grasp,pot,protected,attempt) if final else None
        if not move(point,q,gentle=True,phase="body_contact" if final else "body_approach",
            tolerance=0.004 if final else 0.012,alignment_threshold=0.9998 if final else 0.998,tracking=tracking):
            return "body_approach_failed"
    attempt["measured_grasp_eef"] = list(get_robot_state().end_effector_poses["primary"].position)
    attempt["closed"] = True
    if not grip(False):
        return "closing_interrupted"
    attempt["closure_aperture"] = float(get_robot_state().gripper_positions["primary"])
    measured = get_robot_state().end_effector_poses["primary"].position
    expected_xy = [float(measured[i])-pot["center"][i] for i in range(2)]
    expected_down = float(measured[2])-pot["box"][2][0]
    envelope = strict_envelope(pot["box"],expected_xy,expected_down)
    lift = [float(measured[0]),float(measured[1]),float(measured[2])+max(0.04,0.35*(pot["box"][2][1]-pot["box"][2][0]))]
    if any(segment_hits_column(measured,lift,obj) for obj in strict_columns(protected,envelope)):
        return "strict_short_lift_unresolved"
    if not move(lift,q,gentle=True,phase="short_capture_lift"):
        return "short_lift_motion_failed"
    seen = detect(("moka pot","espresso coffee maker"),"short_lift_evidence")
    matching = [obj for obj in seen if distance(obj["center"][:2]+[0.0],pot["center"][:2]+[0.0]) < 0.09]
    after = min(matching,key=lambda obj:distance(obj["center"],pot["center"])) if matching else None
    aperture = float(get_robot_state().gripper_positions["primary"])
    evidence = {"visible":after is not None,"gripper_position":aperture,"verified":False,"hold_state":"unknown"}
    attempt["lift_evidence"] = evidence
    if after is None:
        return "lift_visibility_unknown"
    median_rise = quantile([p[2] for p in after["points"]],0.5)-quantile([p[2] for p in pot["points"]],0.5)
    bottom_rise = after["box"][2][0]-pot["box"][2][0]
    evidence.update(observed_rise_m=median_rise,observed_bottom_rise_m=bottom_rise,
        verified=median_rise > 0.020 and bottom_rise > 0.015)
    attempt["observed_after_lift"] = summary(after)
    current = list(get_robot_state().end_effector_poses["primary"].position)
    xy = [current[i]-after["center"][i] for i in range(2)]
    down = current[2]-after["box"][2][0]
    carry_box = [[0.0,max(pot["box"][i][1]-pot["box"][i][0],after["box"][i][1]-after["box"][i][0])] for i in range(3)]
    attempt["held_envelope"] = strict_envelope(carry_box,xy,down)
    attempt["held_xy_offset"],attempt["held_down_offset"] = xy,down
    attempt["putback_eef"] = [pot["center"][i]+xy[i] for i in range(2)]+[pot["box"][2][0]+down]
    if evidence["verified"]:
        evidence["hold_state"] = "visually_verified"
        return "held_verified"
    evidence["hold_state"] = "stationary_near_closed_fingers" if abs(median_rise) < 0.005 and abs(bottom_rise) < 0.005 and aperture < 0.10 else "partial_or_uncertain"
    return "lift_unverified"


def grasp_tracking_context(grasp,pot,protected,attempt):
    pose = grasp_public_eef_pose(grasp)
    body = body_geometry(pot)
    if body["ok"]:
        index = min(range(len(body["height_levels"])),key=lambda i:abs(body["height_levels"][i]-float(pose.position[2])))
        offset = [float(pose.position[i])-body["center"][i] for i in range(2)]
        height_offset = float(pose.position[2])-body["height_levels"][index]
    else:
        index,offset,height_offset = 1,[0.0,0.0],0.0
    return {"grasp":grasp,"pot":pot,"protected":protected,"attempt":attempt,
        "height_index":index,"body_xy_offset":offset,"height_offset":height_offset,
        "quaternion":list(pose.quaternion_wxyz)}


def refresh_grasp_target(tracking):
    pot,attempt = tracking["pot"],tracking["attempt"]
    seen = detect(("moka pot","espresso coffee maker"),"live_grasp_target")
    matching = [obj for obj in seen if distance(obj["center"][:2]+[0.0],pot["center"][:2]+[0.0]) < 0.06
        or image_box_iou(obj["image_box"],pot["image_box"]) >= 0.50]
    if not matching:
        return {"ok":False,"reason":"live_target_not_visible_or_identity_unresolved"}
    fresh = dict(min(matching,key=lambda obj:distance(obj["center"],pot["center"])))
    body = body_geometry(fresh)
    if not body["ok"]:
        return {"ok":False,"reason":"live_target_"+body["reason"]}
    position = [body["center"][i]+tracking["body_xy_offset"][i] for i in range(2)]+[
        body["height_levels"][tracking["height_index"]]+tracking["height_offset"]]
    grasp = tracking["grasp"]
    previous = list(grasp_public_eef_pose(grasp).position)
    # Reconstruct in PUBLIC_EEF coordinates; never apply the CGN hand-base
    # translation a second time when updating a model-originated candidate.
    updated = {"pose":Pose(position,tracking["quaternion"],frame),"pose_origin":"PUBLIC_EEF",
        "source":grasp["source"],"width_m":grasp["width_m"],"provider_score":grasp.get("provider_score"),
        "contact_point":list(min(body["points"],key=lambda p:distance(p,position)))}
    evidence = body_grasp_evidence(updated,fresh,body)
    if not evidence["ok"]:
        return {"ok":False,"reason":"live_target_"+evidence["reason"]}
    envelope = empty_gripper_envelope(updated,tracking["quaternion"])
    current = get_robot_state().end_effector_poses["primary"].position
    if any(segment_hits_column(current,position,obj) for obj in strict_columns(tracking["protected"],envelope)):
        return {"ok":False,"reason":"live_target_changed_strict_approach_blocked"}
    change = distance(previous,position)
    updates = attempt.setdefault("target_updates",[])
    updates.append({"tick":control["ticks"],"previous_target":previous,"updated_target":list(position),
        "target_shift_m":change,"observed_pot_center":list(fresh["center"]),
        "measured_eef":list(current),"updated_position_error_m":distance(current,position)})
    grasp.update(updated)
    pot.clear()
    pot.update(fresh)
    attempt["grasp"]["public_eef_position"] = list(position)
    attempt["grasp"]["pose_origin"] = "PUBLIC_EEF"
    return {"ok":True,"position":position,"shift_m":change}


def recover_grasp(grasp,entry,pot,protected,attempt):
    if control["stopped"] or control["ticks"] >= TOTAL_ACTION_BUDGET:
        return False
    pose = grasp_public_eef_pose(grasp)
    state = get_robot_state()
    q = list(pose.quaternion_wxyz) if attempt.get("closed") else list(state.end_effector_poses["primary"].quaternion_wxyz)
    current = list(state.end_effector_poses["primary"].position)
    if attempt.get("closed"):
        hold_state = attempt.get("lift_evidence",{}).get("hold_state","unknown")
        if hold_state == "stationary_near_closed_fingers":
            envelope = empty_gripper_envelope(grasp,q)
            target = attempt.get("measured_grasp_eef",list(pose.position))
        else:
            envelope = attempt.get("held_envelope") or strict_envelope(pot["box"],
                [current[i]-pot["center"][i] for i in range(2)],current[2]-pot["box"][2][0])
            target = attempt.get("putback_eef",attempt.get("measured_grasp_eef",list(pose.position)))
        recovery = strict_ik_route(current,target,q,protected,envelope,state.joint_positions["primary"])
        attempt["closed_return_to_support"] = recovery
        if not recovery["ok"]:
            attempt["blocked_reason"] = "unknown_or_partial_hold_no_strict_support_return"
            return False
        for point in recovery["route"]:
            if not move(point,q,gentle=True,phase="closed_return_to_support",tolerance=0.004):
                return False
        # Reopen only at the support pose, never at an unverified lifted pose.
        if not grip(True):
            return False
        attempt["closed"] = False
    # Back away along the entry direction before raising/reorienting. If that
    # motion itself stalls, replan the overhead retreat from the measured pose
    # instead of ending the episode on the first failed retreat segment.
    attempt["recovery_retreat"] = []
    for target in (entry["pregrasp"],entry["orientation_point"]):
        state = get_robot_state()
        retreat = strict_ik_route(list(state.end_effector_poses["primary"].position),target,q,
            protected,empty_gripper_envelope(grasp,q),state.joint_positions["primary"])
        attempt["recovery_retreat"].append(retreat)
        reached = retreat["ok"]
        if reached:
            for point in retreat["route"]:
                if not move(point,q,gentle=True,phase="retry_backout" if target is entry["pregrasp"] else "retry_retreat"):
                    reached = False
                    break
        if control["stopped"] or control["ticks"] >= TOTAL_ACTION_BUDGET:
            return False
        if reached:
            return True
        if target is entry["orientation_point"]:
            if not reached:
                attempt["blocked_reason"] = "no_strict_recovery_retreat"
            return reached
    return False


def carry_and_release(grasp,pot,stove,target,protected,attempt):
    state = get_robot_state()
    q = list(grasp_public_eef_pose(grasp).quaternion_wxyz)
    release = [target[i]+attempt["held_xy_offset"][i] for i in range(2)]+[stove["box"][2][1]+attempt["held_down_offset"]+0.008]
    carry = strict_ik_route(list(state.end_effector_poses["primary"].position),release,q,protected,attempt["held_envelope"],state.joint_positions["primary"])
    attempt["carry"] = carry
    if not carry["ok"]:
        return "strict_carry_unresolved"
    for point in carry["route"]:
        if not move(point,q,gentle=True,phase="strict_held_body_transport"):
            return "carry_motion_failed"
    if not grip(True):
        return "release_interrupted"
    attempt["closed"] = False
    attempt["released"] = True
    if control["stopped"]:
        return "released"
    height = release[2]+0.06
    if not move([release[0],release[1],height],q,gentle=True,phase="released_object_retreat"):
        return "release_retreat_failed"
    return "released"


def choose_body_grasp(pot,protected,body,failed,attempt):
    candidates, candidate_audit, seen_grasps = [], [], []
    attempt["grasp_candidates"] = candidate_audit
    attempt["grasp_sampling"] = {"max_queries":4,"max_candidates_per_response":20,"query_limit_is_compute_only":True,"queries":[],"accepted_query":None}
    current_state = get_robot_state()
    current_pose = current_state.end_effector_poses["primary"]
    for query_index in range(4):
        generated = generate_grasps("agentview", pot["mask"], max_candidates=20)
        query_report = {"query":query_index+1,"provider_ok":bool(generated.ok),"returned_count":len(generated.grasps),"new_pose_count":0,"feasible_count":0,"control_ticks_before":control["ticks"]}
        attempt["grasp_sampling"]["queries"].append(query_report)
        if not generated.ok:
            if generated.error is not None:
                query_report["provider_error"] = {"code":str(generated.error.code.value),"message":str(generated.error.message),"details":dict(generated.error.details)}
            query_report["reason"] = "provider_failed_requery_without_motion"
            continue
        for grasp in generated.grasps:
            matrix = grasp.pose.as_matrix()
            approach = [float(matrix[i, 2]) for i in range(3)]
            diagnostic = {"query":query_index+1,"score":float(grasp.score),"approach":approach,"tcp_position":list(grasp.pose.position)}
            candidate_audit.append(diagnostic)
            duplicate = False
            for previous in seen_grasps:
                quaternion = [float(value) for value in grasp.pose.quaternion_wxyz]
                previous_quaternion = [float(value) for value in previous.pose.quaternion_wxyz]
                same_orientation = quaternion == previous_quaternion or quaternion == [-value for value in previous_quaternion]
                current_contact = grasp.metadata.get("contact_point")
                previous_contact = previous.metadata.get("contact_point")
                same_contact = current_contact is not None and previous_contact is not None and [float(value) for value in current_contact] == [float(value) for value in previous_contact]
                same_position = [float(value) for value in grasp.pose.position] == [float(value) for value in previous.pose.position]
                if same_orientation and same_contact and float(grasp.width_m) == float(previous.width_m) and same_position:
                    duplicate = True
                    break
            if duplicate:
                diagnostic["reason"] = "exact_duplicate_pose_contact_width_from_prior_pool"
                continue
            seen_grasps.append(grasp)
            query_report["new_pose_count"] += 1
            if abs(approach[2]) > 0.50 or grasp.width_m > 0.085:
                diagnostic["reason"] = "not_mostly_horizontal_or_gripper_width_incompatible"
                continue
            position = list(grasp.pose.position)
            contact = grasp.metadata.get("contact_point")
            if contact is None or len(contact) != 3 or not all(math.isfinite(float(value)) for value in contact):
                diagnostic["reason"] = "missing_finite_public_contact_point"
                continue
            diagnostic["contact_point"] = [float(value) for value in contact]
            if not all(pot["box"][axis][0]-0.02 <= float(contact[axis]) <= pot["box"][axis][1]+0.02 for axis in range(3)):
                diagnostic["reason"] = "contact_not_associated_with_observed_pot"
                continue
            record = provider_grasp_record(grasp)
            evidence = body_grasp_evidence(record,pot,body)
            diagnostic["body_evidence"] = evidence
            if not evidence["ok"]:
                diagnostic["reason"] = evidence["reason"]
                continue
            if previously_failed(record,pot,failed):
                diagnostic["reason"] = "failed_pose_requires_different_choice"
                continue
            plan = side_entry_plan(record,pot,protected,current_state)
            if not plan["ok"]:
                diagnostic.update(reason="no_strict_feasible_side_entry",entry_plan=plan)
                continue
            centrality = distance(contact,pot["center"])/max(0.02,distance([pair[0] for pair in pot["box"]],[pair[1] for pair in pot["box"]]))
            rank = 1.0-abs(approach[2])+float(grasp.score)-0.10*centrality-failure_penalty(record,pot,failed)
            diagnostic.update(reason="strict_feasible_provided_side_grasp",rank=rank,entry_plan=plan,contact_to_handbase_m=distance(contact,position))
            candidates.append((rank,record,plan))
        query_report["feasible_count"] = len(candidates)
        if candidates:
            query_report["reason"] = "strict_feasible_side_grasp_recovered"
            attempt["grasp_sampling"]["accepted_query"] = query_index+1
            attempt["grasp_sampling"]["outcome"] = "recovered"
            break
        query_report["reason"] = "no_new_strict_feasible_side_grasp"
    if not candidates:
        attempt["grasp_sampling"]["outcome"] = "all_queries_unusable"
        return geometric_body_candidates(pot,protected,body,failed,attempt)
    candidates.sort(key=lambda value: -value[0])
    return candidates[0][1],candidates[0][2]


def run():
    stoves = detect(("flat stove", "black stove cooktop"), "stove")
    pots = detect(("moka pot", "espresso coffee maker"), "moka_pots")
    bottles = detect(("ginger beer bottle",), "protected_bottle")
    boxes = detect(("white storage box",), "protected_box")
    protected = bottles+boxes
    result["perception"] = {"stoves": [summary(x) for x in stoves], "pots": [summary(x) for x in pots], "protected": [summary(x) for x in protected]}
    if len(stoves) != 1:
        return "stove_identity_unresolved"
    if not distinct_pots(pots):
        return "two_distinct_confident_pots_unresolved"
    if len(bottles) != 1 or len(boxes) != 1:
        return "protected_semantic_roles_unresolved"
    stove = stoves[0]
    semantic_objects = [stove]+pots+bottles+boxes
    for first_index, first in enumerate(semantic_objects):
        for second in semantic_objects[first_index+1:]:
            if mask_iou(first["mask"].mask, second["mask"].mask) >= 0.50:
                return "conflicting_semantic_identities"
    box = stove["box"]
    wide = 0 if box[0][1]-box[0][0] >= box[1][1]-box[1][0] else 1
    targets = []
    for fraction in (0.30, 0.70):
        target = list(stove["center"])
        target[wide] = box[wide][0]+fraction*(box[wide][1]-box[wide][0])
        targets.append(target)
    pots.sort(key=lambda x: distance(x["center"], get_robot_state().end_effector_poses["primary"].position))
    references = list(pots)
    completed = []
    failures = [[],[]]
    result["objects"] = [{"object":i,"status":"pending","attempts":[]} for i in range(2)]
    result["completed_objects"] = completed
    view_index = 0
    while not control["stopped"] and control["ticks"] < TOTAL_ACTION_BUDGET:
        if len(completed) == 2:
            observed = detect(("moka pot","espresso coffee maker"),"placement_recheck")
            outside = [obj for obj in observed if not (box[0][0] <= obj["center"][0] <= box[0][1] and box[1][0] <= obj["center"][1] <= box[1][1] and obj["box"][2][0] <= box[2][1]+0.04)]
            if outside:
                misplaced = outside[0]
                index = min(completed,key=lambda i:distance(misplaced["center"][:2]+[0.0],targets[i][:2]+[0.0]))
                completed.remove(index)
                references[index] = misplaced
                result["objects"][index]["status"] = "placement_requires_retry"
            else:
                report = {"reason":"verify_public_releases_while_waiting_native_goal","ticks":control["ticks"]}
                result.setdefault("placement_checks",[]).append(report)
                if not observation_reposition(stove,protected,view_index,report):
                    return "blocked_native_goal_unresolved_no_legal_view" if not control["stopped"] and control["ticks"] < TOTAL_ACTION_BUDGET else "environment_or_budget_stopped"
                view_index += 1
                continue
        pending = [i for i in range(2) if i not in completed]
        index = pending[0]
        item = result["objects"][index]
        attempt = {"attempt":len(item["attempts"])+1,"start_tick":control["ticks"],"stage":"reobserve"}
        item["attempts"].append(attempt)
        fresh = detect(("moka pot","espresso coffee maker"),"retry_target_reobserve")
        reference = references[index]
        matching = [obj for obj in fresh if image_box_iou(obj["image_box"],reference["image_box"]) >= 0.50 or distance(obj["center"][:2]+[0.0],reference["center"][:2]+[0.0]) < 0.06]
        # Original public target identity is retained across recovery; completed
        # objects are never selected merely because their mask is now closest.
        pot = min(matching,key=lambda obj:distance(obj["center"],reference["center"])) if matching else None
        if pot is None:
            attempt["stage"] = "target_reobservation_unresolved"
            if not observation_reposition(reference,protected,view_index,attempt):
                return "blocked_target_reobservation_no_legal_view" if not control["stopped"] and control["ticks"] < TOTAL_ACTION_BUDGET else "environment_or_budget_stopped"
            view_index += 1
            continue
        references[index] = pot
        attempt["selection"] = summary(pot)
        body = body_geometry(pot)
        attempt["body"] = {k:value for k,value in body.items() if k != "points"}
        if not body["ok"]:
            attempt["stage"] = body["reason"]
            chosen = None
        else:
            chosen = choose_body_grasp(pot,protected,body,failures[index],attempt)
        if chosen is None:
            attempt["stage"] = "no_body_candidate_active_view_required"
            if not observation_reposition(pot,protected,view_index,attempt):
                return "blocked_no_strict_body_candidate_or_legal_view" if not control["stopped"] and control["ticks"] < TOTAL_ACTION_BUDGET else "environment_or_budget_stopped"
            view_index += 1
            continue
        grasp,entry = chosen
        stage = execute_grasp_attempt(grasp,entry,pot,protected,attempt)
        attempt["stage"] = stage
        if control["stopped"] or control["ticks"] >= TOTAL_ACTION_BUDGET:
            break
        if stage == "held_verified":
            stage = carry_and_release(grasp,pot,stove,targets[index],protected,attempt)
            attempt["stage"] = stage
        if attempt.get("released"):
            completed.append(index)
            item["status"] = "released_public_target"
            attempt["end_tick"] = control["ticks"]
            continue
        if control["stopped"] or control["ticks"] >= TOTAL_ACTION_BUDGET:
            break
        remember_failure(grasp,pot,failures[index],stage)
        attempt["next_reason"] = "fresh_body_estimate_and_different_grasp_after_strict_recovery"
        if not recover_grasp(grasp,entry,pot,protected,attempt):
            attempt["end_tick"] = control["ticks"]
            return "blocked_strict_recovery" if not control["stopped"] and control["ticks"] < TOTAL_ACTION_BUDGET else "environment_or_budget_stopped"
        attempt["end_tick"] = control["ticks"]
        item["status"] = "retrying_after_"+stage
    return "environment_or_budget_stopped"


result["status"] = run()
if control["stopped"]:
    result["status"] = "native_terminated"
elif control["ticks"] >= TOTAL_ACTION_BUDGET:
    result["status"] = "control_budget_exhausted"
result["control_ticks"] = control["ticks"]
result["native_stop"] = control["native_stop"]

