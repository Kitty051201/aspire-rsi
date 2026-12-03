"""Public RGB-D, SAM3/GraspNet, measured incremental PyRoki with reachable source-height transit."""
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


def percentile(values,fraction):
    values=sorted(float(x) for x in values)
    return values[int((len(values)-1)*fraction)]


def xy_axes(obj):
    points=obj["points"]
    mean=[sum(float(p[i]) for p in points)/len(points) for i in range(2)]
    xx=sum((float(p[0])-mean[0])**2 for p in points)
    yy=sum((float(p[1])-mean[1])**2 for p in points)
    xy=sum((float(p[0])-mean[0])*(float(p[1])-mean[1]) for p in points)
    angle=.5*math.atan2(2*xy,xx-yy)
    long=[math.cos(angle),math.sin(angle)];short=[-long[1],long[0]]
    return mean,long,short


def caddy_back_compartment(caddy):
    mean,long,short=xy_axes(caddy)
    projected=[(sum((float(p[i])-mean[i])*long[i] for i in range(2)),
        sum((float(p[i])-mean[i])*short[i] for i in range(2)),float(p[2])) for p in caddy["points"]]
    lo=[percentile([p[i] for p in projected],.02) for i in range(2)]
    hi=[percentile([p[i] for p in projected],.98) for i in range(2)]
    mid=[.5*(lo[i]+hi[i]) for i in range(2)]
    central=[p for p in projected if abs(p[0]-mid[0])<.12*(hi[0]-lo[0])]
    sides=[[p[2] for p in central if (p[1]-mid[1])*sign>0] for sign in [-1,1]]
    if min([len(side) for side in sides])<10:
        return None
    top=[percentile(side,.90) for side in sides]
    sign=1 if top[1]>=top[0] else -1
    back=[sign*x for x in short]
    center=[mean[i]+mid[0]*long[i]+mid[1]*short[i] for i in range(2)]
    target=[center[i]+.23*(hi[1]-lo[1])*back[i] for i in range(2)]
    return {"center":center,"long_axis":long,"back_axis":back,"observed_spans":[hi[i]-lo[i] for i in range(2)],
        "central_side_heights":top,"target_xy":target,"floor_z":caddy["box"][2][0]+.020,
        "basis":"public RGBD central tall wall determines back; midpoint of rear half of observed footprint"}


def yaw_pose(q,angle):
    c=math.cos(angle/2);s=math.sin(angle/2)
    return [c*q[0]-s*q[3],c*q[1]-s*q[2],c*q[2]+s*q[1],c*q[3]+s*q[0]]


def project_body(camera, point):
    matrix=camera.camera_pose.as_matrix()
    offset=[float(point[i])-float(matrix[i,3]) for i in range(3)]
    local=[sum(float(matrix[j,i])*offset[j] for j in range(3)) for i in range(3)]
    if local[2]<=.02:return None
    u=float(camera.intrinsics[0,0])*local[0]/local[2]+float(camera.intrinsics[0,2])
    v=float(camera.intrinsics[1,1])*local[1]/local[2]+float(camera.intrinsics[1,2])
    height,width=camera.depth_m.shape
    if not (1<=u<width-1 and 1<=v<height-1):return None
    return [u,v,local[2]]


def observed_surface(camera, pixel):
    u,v,z=pixel
    depth=float(camera.depth_m[int(v),int(u)])
    if not math.isfinite(depth) or depth<=0 or abs(depth-z)>.018:return None
    local=[(u-float(camera.intrinsics[0,2]))*depth/float(camera.intrinsics[0,0]),
           (v-float(camera.intrinsics[1,2]))*depth/float(camera.intrinsics[1,1]),depth]
    matrix=camera.camera_pose.as_matrix()
    return [sum(float(matrix[i,j])*local[j] for j in range(3))+float(matrix[i,3]) for i in range(3)]


def registered_book_checks(book,closure,observation,eef):
    delta=[float(eef[i])-closure[i] for i in range(3)]
    bottom,top=book['box'][2]
    # Exclude the tabletop and the gripper; do not require a view-dependent
    # thin-book mask to retain 35% of its original width.
    reference=[list(p) for p in book['points'] if bottom+.025<float(p[2])<min(top-.01,closure[2]-.015)]
    source=[p for p in reference if float(p[2])<bottom+.055]
    rows=[]
    for name in ('agentview','robot0_eye_in_hand'):
        if name not in observation.cameras:continue
        camera=observation.cameras[name]
        points=[];pixels=[];projected=0;source_seen=0;source_hits=0
        for index in range(0,len(reference),max(1,len(reference)//120)):
            predicted=[float(reference[index][i])+delta[i] for i in range(3)]
            pixel=project_body(camera,predicted)
            if pixel is None:continue
            key=[int(pixel[0]),int(pixel[1])]
            if key in pixels:continue
            pixels.append(key);projected+=1
            measured=observed_surface(camera,pixel)
            if measured is not None and measured[2]<float(eef[2])-.015:points.append(measured)
        for index in range(0,len(source),max(1,len(source)//60)):
            pixel=project_body(camera,source[index])
            if pixel is not None:
                source_seen+=1
                if observed_surface(camera,pixel) is not None:source_hits+=1
        row={'camera':name,'source':'motion_registered_RGBD_body','projected_pixels':projected,
             'points':len(points),'source_seen':source_seen,'source_hits':source_hits,'verified':False}
        if len(points)>=12:
            box=bounds(points)
            row['observed']=box
            row['vertical_span_m']=box[2][1]-box[2][0]
            row['verified']=bool(delta[2]>.04 and len(points)>=.25*projected and
                                 box[2][1]-box[2][0]>.025)
        row['stationary_source_supported']=bool(source_seen>=12 and source_hits>=.45*source_seen)
        rows.append(row)
        # Like the moka fallback, request a local mask from visible,
        # depth-supported body pixels rather than another class-name search.
        if points:
            seed=project_body(camera,points[len(points)//2])
            if seed is not None:
                localized=segment_points(name,[[seed[0],seed[1]]])
                if localized.ok:
                    for mask in localized.segmentations:
                        if float(mask.score)<.5:continue
                        cloud=mask_to_point_cloud(mask,name,target_frame=frame)
                        expected=[[book['box'][i][0]+delta[i]-.025,book['box'][i][1]+delta[i]+.025] for i in range(3)]
                        local=[list(p) for p in cloud.points if all(expected[i][0]<=float(p[i])<=expected[i][1] for i in range(3))
                               and float(p[2])<float(eef[2])-.015]
                        if len(local)<30:continue
                        box=bounds(local)
                        rows.append({'camera':name,'source':'depth_supported_point_prompt','points':len(local),
                            'observed':box,
                            'verified':bool(delta[2]>.04 and box[2][1]-box[2][0]>.025)})
    # Seeing the original lower body still at the source is contradictory
    # evidence. A predicted position alone never establishes a held object.
    if any(r.get('stationary_source_supported') for r in rows):
        for row in rows:row['verified']=False
    return rows


def confirm_book_hold(book,closure,item):
    consecutive=0
    checks=item.setdefault('pickup_checks',[])
    for view in range(3):
        state=get_robot_state();eef=list(state.end_effector_poses['primary'].position)
        aperture=float(state.gripper_positions['primary'])
        observation=get_observation()
        rows=registered_book_checks(book,closure,observation,eef)
        eligible=[r for r in rows if r['verified'] and .02<aperture<.94]
        item.setdefault('multi_view_hold_checks',[]).append({'tick':control['ticks'],'aperture':aperture,
            'rows':rows})
        consecutive=consecutive+1 if eligible else 0
        if consecutive>=2:
            checks.extend(eligible)
            item['pickup_state']='held_verified'
            item['pickup_verified']=True
            return True
        if any(r.get('stationary_source_supported') for r in rows):
            item['pickup_state']='source_body_still_supported'
        else:item['pickup_state']='visibility_unknown_grasp_kept_closed'
        if view<2:
            for unused in range(2):
                if not tick(list(get_robot_state().joint_positions['primary'])):return False
    item['pickup_verified']=False
    return False


def run():
    books=[x for x in detect(("black book","book"),.25) if max(x["box"][i][1]-x["box"][i][0] for i in range(2))<.25]
    caddies=[x for x in detect(("desk organizer","desk caddy","pen holder"),.20)
        if max(x["box"][i][1]-x["box"][i][0] for i in range(2))>.20]
    bottles=detect(("beer bottle","bottle"),.15)
    boxes=detect(("white box",),.20)
    pairs=[]
    for box in boxes:
        for bottle in bottles:
            if all(box["box"][i][0]-.02<=bottle["center"][i]<=box["box"][i][1]+.02 for i in range(2)) and abs(box["box"][2][1]-bottle["box"][2][0])<.06:
                pairs.append((box["score"]*bottle["score"],box,bottle))
    result["perception"]={"books":[summary(x) for x in books],"caddies":[summary(x) for x in caddies],
        "bottles":[summary(x) for x in bottles],"boxes":[summary(x) for x in boxes]}
    if not books or not caddies or not pairs:
        return "scene_identity_unresolved"
    book,caddy=books[0],caddies[0]
    pair=max(pairs,key=lambda row:row[0]);protected=[pair[1],pair[2]]
    compartment=caddy_back_compartment(caddy)
    result["compartment"]=compartment
    if compartment is None:return "back_compartment_unresolved"
    mean,long,normal=xy_axes(book)
    normal_angle=math.atan2(normal[1],normal[0])
    target_angle=math.atan2(compartment["back_axis"][1],compartment["back_axis"][0])
    yaw=(target_angle-normal_angle+math.pi/2)%math.pi-math.pi/2
    item={"object":"black_book","selection":summary(book),"book_normal":normal,"insertion_yaw_delta":yaw,
        "status":"grasp_generation","candidates":[]}
    result["objects"].append(item)
    candidates=[]
    generated=generate_grasps("agentview",book["mask"],max_candidates=30)
    if generated.ok:
        for g in generated.grasps:
            matrix=g.pose.as_matrix();approach=[float(matrix[i,2]) for i in range(3)]
            position=[float(g.pose.position[i])+.10*approach[i] for i in range(3)]
            if approach[2]<-.85 and float(g.width_m)<=.08 and book["box"][2][1]-.07<position[2]<book["box"][2][1]+.015:
                pre=[position[i]-.08*approach[i] for i in range(3)]
                candidates.append((position,pre,list(g.pose.quaternion_wxyz),"contact_graspnet"))
    for flip in [0,math.pi]:
        phi=normal_angle+math.pi/2+flip
        q=[0.0,math.cos(phi/2),math.sin(phi/2),0.0]
        position=[book["center"][0],book["center"][1],book["box"][2][1]-.030]
        candidates.append((position,[position[0],position[1],position[2]+.08],q,"public_book_plane_top_pinch"))
    feasible=[]
    for position,pre,q,source in candidates:
        place_q=yaw_pose(q,yaw)
        down=position[2]-book["box"][2][0]
        high=max([o["box"][2][1] for o in protected]+[caddy["box"][2][1],book["box"][2][1]])+max(.12,down+.06)
        offset=[position[i]-book["center"][i] for i in range(2)]
        rotated=[math.cos(yaw)*offset[0]-math.sin(yaw)*offset[1],math.sin(yaw)*offset[0]+math.cos(yaw)*offset[1]]
        target=[compartment["target_xy"][i]+rotated[i] for i in range(2)]
        # Insert the book's bottom edge into the opening, then release above the narrow slot.
        # Keep the hand above the narrow opening rather than target the compartment floor.
        release=target+[caddy["box"][2][1]+down-.015]
        current=get_robot_state()
        seed=current.joint_positions["primary"]
        entry_xy=[float(current.end_effector_poses["primary"].position[0]),pre[1]]
        source_high=None
        height_trials=[]
        for candidate_height in [min(high,pre[2]+.14)-.04*k for k in range(4) if min(high,pre[2]+.14)-.04*k>=pre[2]+.06]:
            reachable=solve_ik(Pose([pre[0],pre[1],candidate_height],q,frame),seed_joints=seed)
            height_trials.append({"z":candidate_height,"ik_ok":bool(reachable.ok)})
            if reachable.ok:
                source_high=candidate_height
                break
        if source_high is None:
            item["candidates"].append({"source":source,"position":position,"quaternion":q,
                "height_trials":height_trials,"reason":"source_clearance_unreachable"})
            continue
        tests=[solve_ik(Pose(point,rotation,frame),seed_joints=seed) for point,rotation in
            [(pre,q),(position,q),([pre[0],pre[1],source_high],q),
             (entry_xy+[high],q),(entry_xy+[high],place_q),(target+[high],place_q),(release,place_q)]]
        row={"source":source,"position":position,"quaternion":q,"place_quaternion":place_q,
            "release_eef":release,"high_z":high,"source_high_z":source_high,"entry_xy":entry_xy,"height_trials":height_trials,"ik_ok":[bool(t.ok) for t in tests]}
        item["candidates"].append(row)
        if all(t.ok for t in tests):
            measured_q=list(get_robot_state().end_effector_poses["primary"].quaternion_wxyz)
            row["motion_cost"]=sum(abs(float(tests[2].joint_positions[i])-float(seed[i])) for i in range(len(seed)))+2*(1-abs(sum(q[i]*measured_q[i] for i in range(4))))
            feasible.append((position,pre,q,place_q,release,high,source_high,entry_xy,row))
    if not feasible:return "whole_task_reachable_grasp_unavailable"
    position,pre,q,place_q,release,high,source_high,entry_xy,selected=min(feasible,key=lambda candidate:candidate[-1]["motion_cost"])
    item["selected_grasp"]=selected
    def go(point,rotation,phase,gentle=False):
        item["status"]=phase
        ok=move(point,rotation,gentle)
        if result["motions"]:result["motions"][-1]["phase"]=phase
        return ok
    if not grip(True):return "gripper_open_interrupted"
    pose=get_robot_state().end_effector_poses["primary"]
    if not go([float(pose.position[0]),float(pose.position[1]),high],list(pose.quaternion_wxyz),"initial_clearance"):
        return "initial_clearance_failed"
    safe_pose=get_robot_state().end_effector_poses["primary"]
    if not go(list(safe_pose.position),q,"orientation_at_clearance",True):return "orientation_clearance_failed"
    if not go(entry_xy+[high],q,"source_lateral_clearance"):
        return "source_lateral_clearance_failed"
    if not go([pre[0],pre[1],source_high],q,"pregrasp_transit") or not go(pre,q,"pregrasp",True) or not go(position,q,"contact",True):
        return "grasp_approach_failed"
    item["status"]="closing"
    if not grip(False):return "gripper_close_interrupted"
    closure=list(get_robot_state().end_effector_poses["primary"].position)
    if not go([closure[0],closure[1],closure[2]+.08],q,"probe_lift",True):return "probe_lift_failed"
    observed=detect(("black book","book"),.15)
    eef=list(get_robot_state().end_effector_poses["primary"].position)
    delta=[eef[i]-closure[i] for i in range(3)]
    expected=[[book["box"][i][0]+delta[i],book["box"][i][1]+delta[i]] for i in range(3)]
    checks=[]
    for obj in observed:
        points=[point for point in obj["points"] if all(expected[i][0]-.025<=float(point[i])<=expected[i][1]+.025 for i in range(3))]
        row={"points":len(points),"expected":expected,"verified":False};checks.append(row)
        if len(points)<30:continue
        box=bounds(points)
        row.update(observed=box,verified=bool(delta[2]>.04 and box[2][1]>book["box"][2][1]+.035 and
            box[2][1]-box[2][0]>.35*(book["box"][2][1]-book["box"][2][0]) and
            all(box[i][1]-box[i][0]>.35*(book["box"][i][1]-book["box"][i][0]) for i in range(2))))
    item["pickup_checks"]=checks;item["pickup_verified"]=any(x["verified"] for x in checks)
    if item["pickup_verified"]:
        item['pickup_state']='held_verified_legacy_RGBD'
    elif not confirm_book_hold(book,closure,item):
        return 'pickup_not_held' if item.get('pickup_state')=='source_body_still_supported' else 'pickup_visibility_unresolved'
    eef=list(get_robot_state().end_effector_poses['primary'].position)
    # Register the held body from the already verified post-lift RGB-D cloud.
    # The initial mask center may contain background or may differ from the actual grasp.
    registered=max([row for row in checks if row["verified"]],key=lambda row:row["points"])
    held_center=[sum(pair)*.5 for pair in registered["observed"]]
    held_offset=[float(eef[i])-held_center[i] for i in range(2)]
    rotated_offset=[math.cos(yaw)*held_offset[0]-math.sin(yaw)*held_offset[1],
        math.sin(yaw)*held_offset[0]+math.cos(yaw)*held_offset[1]]
    nominal_release=list(release)
    release=[compartment["target_xy"][i]+rotated_offset[i] for i in range(2)]+[release[2]]
    item["held_registration"]={"observed_box":registered["observed"],"body_center":held_center,
        "eef_at_registration":eef,"eef_minus_body_xy":held_offset,"insertion_yaw":yaw,
        "nominal_release_eef":nominal_release,"registered_release_eef":list(release),
        "basis":"verified post-lift public RGB-D body, rotated measured grasp offset"}
    if not go([closure[0],closure[1],source_high],q,"carry_lift",True):return "carry_lift_failed"
    if not go(entry_xy+[high],q,"carry_to_reachable_clearance",True):return "carry_clearance_failed"
    if not go(entry_xy+[high],place_q,"book_alignment",True):return "book_alignment_failed"
    if not go([release[0],release[1],high],place_q,"transport"):return "transport_failed"
    if not go(release,place_q,"insertion",True):return "insertion_failed"
    item["status"]="release"
    if not grip(True):return "release_interrupted"
    if not control["stopped"] and not go([release[0],release[1],high],place_q,"retreat",True):return "retreat_failed"
    for unused in range(12):
        if not tick(list(get_robot_state().joint_positions["primary"])):break
    return "sequence_completed_native_goal_unconfirmed"


result["status"]=run()
if control["stopped"]:result["status"]="native_terminated"
elif control["ticks"]>=TOTAL_ACTION_BUDGET:result["status"]="control_budget_exhausted"
result["control_ticks"]=control["ticks"]
result["native_stop"]=control["native_stop"]


