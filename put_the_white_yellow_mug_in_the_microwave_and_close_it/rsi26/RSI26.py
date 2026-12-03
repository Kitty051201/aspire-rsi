"""RSI26 (branch A): decoupled grasp orientation/translation and measured recovery; RGB-D-only policy. Object geometry comes exclusively from public observations."""
import math

TOTAL_ACTION_BUDGET = 4000
robot = get_robot_state()
frame, embodiment = robot.base_frame, robot.embodiment
control = {'ticks': 0, 'stopped': False, 'gripper': 1.0, 'phase': 'observe', 'planning_columns': [], 'recognized_clouds': {}, 'cloud_history': [], 'cloud_version': 0, 'plan_version': 0}
result = {'status': 'not_started', 'motions': [], 'perception': [], 'attempts': [],
          'branch':'branch_a', 'information_setting': {'task_object_CAD': False, 'object_state_truth': False,
                                  'public_RGBD': True, 'robot_self_model_and_calibration': True}}



ROBOT_HAND_VERTICES = [[-0.031635918, -0.000578733, 0.005973075], [-0.031597503, -0.001986504, 0.001152931], [-0.028010866, 0.041784301, -0.006396402], [-0.025980987, 0.075769715, -0.005082233], [-0.02527036, 0.082065113, 0.005197041], [-0.024650248, 0.076668002, -0.006932126], [-0.024495253, 0.085892349, -0.001832729], [-0.023555784, 0.091166317, 0.00460792], [-0.02302609, 0.092896864, 0.009876862], [-0.022761129, 0.080174364, -0.006909539], [-0.022732778, 0.085434474, -0.004120332], [-0.021822143, 0.095441706, 0.021756364], [-0.021324959, 0.090926901, 0.000979802], [-0.020657644, 0.094667912, 0.009537985], [-0.019229222, 0.097260572, 0.050588429], [-0.019066794, 0.097697139, 0.024627481], [-0.018448681, 0.092015527, 0.058393169], [-0.018192638, 0.099517941, 0.043814171], [-0.017510375, -0.097907618, 0.051666163], [-0.01725466, -0.090700313, 0.06308201], [-0.017053667, -0.09552478, 0.022121202], [-0.016994849, 0.099362858, 0.054114785], [-0.016812237, -0.0875329, -0.001206452], [-0.016804168, -0.091906123, 0.006295485], [-0.016767239, 0.090252206, 0.064332202], [-0.016632145, -0.098553985, 0.054733936], [-0.016532693, -0.082236275, -0.005118109], [-0.016045524, 0.093209259, 0.063616872], [-0.016013131, -0.099628635, 0.049301431], [-0.015471708, -0.090706326, 0.065190099], [-0.014623098, 0.100168213, 0.055734918], [-0.014617026, -0.093441695, 0.064500049], [-0.014421957, 0.091276459, 0.065689735], [-0.014017116, -0.100091122, 0.056026947], [-0.012987929, -0.092495754, 0.065711945], [-0.012566711, 0.093712494, 0.06516847], [-0.009323869, -0.099982642, 0.0584892], [-0.004494388, 0.100425877, 0.058119092], [-0.003636815, -0.08358591, -0.024606258], [-0.003616771, -0.101157814, -0.012610325], [-0.003429556, -0.102597848, -0.008964296], [-0.003215091, -0.087765984, -0.023884393], [-0.001616729, 0.097471058, 0.062307335], [-0.001500148, -0.04586985, -0.025924802], [-0.000867829, -0.082548469, -0.0258702], [-0.000833771, 0.080259971, -0.007321717], [-0.000626994, -0.087974742, -0.024961604], [-0.000505639, -0.092945315, 0.065953106], [-0.000337323, 0.08656162, -0.004163281], [-0.000314131, 0.094615348, 0.007574658], [-0.000173406, 0.090995036, 0.000576784], [-0.000112569, 0.092808492, 0.065962151], [-4.1084e-05, -0.10398972, 0.005690876], [-1.7273e-05, -0.103742696, -0.009199305], [-1.5947e-05, 0.098496065, 0.027081793], [3.181e-05, -0.09945143, -0.017161205], [0.000469602, -0.096655883, 0.063078359], [0.001190589, -0.100301482, 0.058623131], [0.00184279, -0.084002309, -0.025524901], [0.001917436, -0.045519941, -0.025659434], [0.003076002, -0.087972894, -0.023978725], [0.00349477, -0.102715641, -0.008029341], [0.003602126, -0.10119468, -0.012627636], [0.003810338, -0.082966186, -0.024449335], [0.009941547, 0.100034736, 0.058340795], [0.012505684, -0.100187518, 0.05689415], [0.013138735, -0.094062887, 0.064683184], [0.013424811, -0.091927007, 0.065731309], [0.013539581, 0.092672139, 0.06568788], [0.015396897, 0.092905588, 0.064556271], [0.015550924, 0.100199789, 0.054672599], [0.015718378, -0.091779575, 0.064912535], [0.015804905, -0.099416263, 0.054970272], [0.016218385, 0.100285217, 0.045869768], [0.016230108, -0.099537522, 0.051584091], [0.016558219, -0.085132174, -0.003872736], [0.016734907, 0.090128921, 0.064431861], [0.016955528, -0.091602914, 0.005562833], [0.017033163, -0.096802257, 0.030322038], [0.017129453, 0.099067219, 0.054305159], [0.017134251, -0.089271225, 0.063614391], [0.017585102, -0.09740705, 0.051984645], [0.017607164, -0.093847573, 0.058448486], [0.018555859, 0.094601944, 0.056617286], [0.019268826, 0.098493569, 0.044941738], [0.019802047, 0.09701106, 0.020913975], [0.020670876, 0.093691841, 0.043308292], [0.02134259, 0.094333127, 0.008942007], [0.021482904, 0.091794685, 0.002684128], [0.022314286, 0.088249974, -0.0019332], [0.022376979, 0.083355196, -0.005526113], [0.022707801, 0.093735553, 0.014340023], [0.022959098, 0.077901378, -0.007399039], [0.023869157, 0.090401404, 0.004368237], [0.024515167, 0.08170259, -0.005051423], [0.024729386, 0.085740104, -0.001231694], [0.02481675, 0.074377544, -0.0071557], [0.025447942, 0.081180505, 0.003500605], [0.026034305, 0.075297579, -0.005030848], [0.028015081, 0.042042349, -0.006349604], [0.031589791, -0.000558518, 0.006214227], [0.031615783, -0.001860857, 0.001179706]]
ROBOT_FINGER_VERTICES = [[-0.010479453, 0.016101561, 0.018988166], [-0.010401266, 0.02630941, 0.00016651], [-0.01038885, 0.025220269, 0.01918762], [-0.010387184, 0.002534183, 0.000131696], [-0.008841175, 0.01391758, 0.050589357], [-0.008730396, -2.3525e-05, 0.036164846], [-0.008622936, -5.6802e-05, 0.050952822], [-0.00777838, 0.014218212, 0.052365921], [-0.005481417, -9.1121e-05, 0.05372471], [-0.00527792, 0.014293112, 0.053849034], [0.005839826, 0.014274294, 0.053803451], [0.006138018, -2.0603e-05, 0.053577621], [0.008616076, 0.013988716, 0.051327914], [0.008692774, -0.000132643, 0.050166227], [0.010359962, 0.026403382, 0.000154629], [0.01040047, 0.02525341, 0.019036589], [0.010448623, 0.002583305, 0.000146801], [0.010494819, 0.015102643, 0.01843559]]


def distance(a, b):
    return math.sqrt(sum((float(a[i])-float(b[i]))**2 for i in range(len(a))))


def quantile(values, q):
    ordered = sorted(float(v) for v in values)
    return ordered[int(q*(len(ordered)-1))]


def bounds(points):
    return [[quantile([p[i] for p in points], .02), quantile([p[i] for p in points], .98)] for i in range(3)]


def summary(obj):
    return {key: obj[key] for key in ('box', 'center', 'query', 'camera', 'score')}


def publish_cloud(obj, role):
    aliases={'lift_verification':'cup','initial_door_geometry':'door','carry_door_geometry':'door'}
    key=aliases.get(role,role)
    control['cloud_version']+=1
    cloud={'points':obj['points'],'observed_step':obj.get('observed_step',control['ticks']),'version':control['cloud_version'],'camera':obj['camera'],'role':key,'recognized_name':obj['query'],'score':obj['score']}
    control['recognized_clouds'][key]=cloud
    control['cloud_history'].append(cloud)


def observe_region(queries, role, camera='agentview'):
    options = []
    audit = {'role': role, 'camera': camera, 'candidates': []}
    result['perception'].append(audit)
    for query in queries:
        found = segment_text(camera, query)
        if not found.ok:
            continue
        for mask in found.segmentations:
            cloud = mask_to_point_cloud(mask, camera, target_frame=frame)
            row = {'query': query, 'score': float(mask.score), 'point_count': len(cloud.points)}
            audit['candidates'].append(row)
            if float(mask.score) < .02 or len(cloud.points) < 40:
                continue
            box = bounds(cloud.points)
            center = [quantile([p[i] for p in cloud.points], .5) for i in range(3)]
            row.update(box=box, center=center)
            if role in ('carry_door_geometry', 'initial_door_geometry', 'door') and control.get('observed_appliance') is not None:
                reference = control['observed_appliance']['box']
                gap = math.sqrt(sum(max(0., reference[i][0]-box[i][1], box[i][0]-reference[i][1])**2 for i in range(3)))
                observed_span = max(reference[i][1]-reference[i][0] for i in range(3))
                row['observed_attachment_gap_m'] = gap
                if gap > .60*observed_span:
                    row['rejected'] = 'not_adjacent_to_observed_appliance'
                    continue
                panel_span = max(box[i][1]-box[i][0] for i in range(2))
                if panel_span < .50*observed_span:
                    row['rejected'] = 'narrow_control_panel_instead_of_door'
                    continue
                if role in ('carry_door_geometry','initial_door_geometry'):
                    outside = sum(any(float(p[i]) < reference[i][0]-.010 or float(p[i]) > reference[i][1]+.010 for i in range(2)) for p in cloud.points)/len(cloud.points)
                    row['outside_observed_housing_fraction'] = outside
                    if outside < .15:
                        row['rejected'] = 'housing_surface_instead_of_open_panel'
                        continue
            options.append({'mask': mask, 'points': cloud.points, 'box': box, 'center': center, 'observed_step':control['ticks'],
                            'query': query, 'camera': camera, 'score': float(mask.score)})
    options.sort(key=lambda obj: -obj['score'])
    if not options:return None
    chosen=options[0]
    audit['selected']=summary(chosen)
    publish_cloud(chosen,role)
    return chosen


def tick(joints):
    if control['stopped'] or control['ticks'] >= TOTAL_ACTION_BUDGET:
        return False
    output = step(RobotAction(arms={'primary': ArmCommand('joint_position', list(joints),
                  gripper_position=control['gripper'], embodiment=embodiment)}))
    control['ticks'] += 1
    if output.terminated or output.truncated or not output.ok:
        control['stopped'] = True
        result['native_stop'] = {'ok': bool(output.ok), 'terminated': bool(output.terminated), 'truncated': bool(output.truncated)}
    return not control['stopped']


def grip(opened):
    control['gripper'] = 1.0 if opened else 0.0
    for unused in range(12):
        if not tick(get_robot_state().joint_positions['primary']):
            return False
    return True


def quaternion_step(first, second):
    a = [float(v) for v in first]
    b = [float(v) for v in second]
    if sum(a[i]*b[i] for i in range(4)) < 0:
        b = [-v for v in b]
    angle = 2*math.acos(max(-1.0, min(1.0, sum(a[i]*b[i] for i in range(4)))))
    fraction = min(1.0, .15/max(angle, .000001))
    q = [(1-fraction)*a[i]+fraction*b[i] for i in range(4)]
    norm = math.sqrt(sum(v*v for v in q))
    return [v/norm for v in q]


def ik_acceptable(answer, tolerance=.012):
    if not answer.ok:
        return False
    errors = answer.diagnostics or {}
    return (float(errors.get('position_error_m', 0)) <= tolerance
            and float(errors.get('orientation_error_rad', 0)) <= .13)


def strict_columns(protected, footprint, down):
    # Robot hand bounding radius is a self-model approximation. Held dimensions
    # are measured from the grasp-time cloud; no object CAD or goal site sizes.
    return [{'xy': [[obj['box'][i][0]-footprint, obj['box'][i][1]+footprint] for i in range(2)],
             'ceiling': obj['box'][2][1]+down+.015} for obj in protected]


def segment_hits(start, finish, column):
    if 'polytopes' in column:
        return any(polytope_segment_hits(start,finish,p) for p in column['polytopes'])
    if 'axes' in column:
        origin, axes = column['origin'], column['axes']
        start = [sum((start[i]-origin[i])*axis[i] for i in range(2)) for axis in axes]+[start[2]]
        finish = [sum((finish[i]-origin[i])*axis[i] for i in range(2)) for axis in axes]+[finish[2]]
    enter, leave = 0.0, 1.0
    intervals = column['xy']+[[-100., column['ceiling']]]
    for i in range(3):
        delta = finish[i]-start[i]
        low, high = intervals[i]
        if abs(delta) < .000001:
            if start[i] < low or start[i] > high:
                return False
        else:
            first, second = (low-start[i])/delta, (high-start[i])/delta
            enter, leave = max(enter, min(first, second)), min(leave, max(first, second))
            if enter > leave:
                return False
    return True


def clear_segment(start, finish, columns):
    return not any(segment_hits(start, finish, column) for column in columns)


def move(position, quaternion, phase, columns, tolerance=.012):
    control['phase'], control['planning_columns'] = phase, columns
    row = {'phase': phase, 'target': list(position), 'start_step': control['ticks']}
    result['motions'].append(row)
    origin = list(get_robot_state().end_effector_poses['primary'].position)
    control['active_target']=list(position)
    if not control.get('transit_active'):
        control['planned_route']=[list(origin),list(position)]
        control['route_status']='LOCAL LINE; LIVE CHECK'
        control['plan_version']+=1
    direction = [position[i]-origin[i] for i in range(3)]
    line_length = math.sqrt(sum(v*v for v in direction))
    unit = [v/max(line_length, .000001) for v in direction]
    best, last_progress = 100., control['ticks']
    best_position,best_angle=100.,100.
    while not control['stopped'] and control['ticks'] < TOTAL_ACTION_BUDGET:
        current = get_robot_state()
        measured = current.end_effector_poses['primary']
        error = distance(measured.position, position)
        alignment = abs(sum(float(measured.quaternion_wxyz[i])*float(quaternion[i]) for i in range(4)))
        if error <= tolerance and alignment >= .998:
            row.update(arrived=True, end_step=control['ticks'], error_m=error)
            return True
        angle=2.*math.acos(max(-1.,min(1.,alignment)))
        if error<best_position-.0005 or angle<best_angle-.003:
            best_position=min(best_position,error)
            best_angle=min(best_angle,angle)
            last_progress=control['ticks']
        if control['ticks']-last_progress >= 100:
            row.update(arrived=False, reason='motion_stagnated_replan', end_step=control['ticks'], error_m=error, orientation_alignment=alignment, measured_position=list(measured.position))
            return False
        along = sum((float(measured.position[i])-origin[i])*unit[i] for i in range(3))
        advance = min(line_length, max(0., along)+.012)
        waypoint = [origin[i]+advance*unit[i] for i in range(3)] if line_length > .000001 else list(position)
        if not clear_segment(list(measured.position), waypoint, columns):
            row.update(arrived=False, reason='protected_region_precheck', end_step=control['ticks'])
            return False
        q = quaternion_step(measured.quaternion_wxyz, quaternion)
        solved = solve_ik(Pose(waypoint, q, frame), seed_joints=current.joint_positions['primary'])
        if not ik_acceptable(solved):
            row.update(arrived=False, reason='ik_rejected', diagnostics=solved.diagnostics, end_step=control['ticks'])
            return False
        joints = current.joint_positions['primary']
        delta = [float(solved.joint_positions[i])-float(joints[i]) for i in range(len(joints))]
        scale = min(1.0, .10/max(.000001, max(abs(v) for v in delta)))
        request = [float(joints[i])+scale*delta[i] for i in range(len(joints))]
        if not tick(request):
            break
    row.update(arrived=False, reason='episode_ended_or_budget', end_step=control['ticks'])
    return False


def planar_route(start, target, columns, height):
    nodes = [start[:2], target[:2]]
    for column in columns:
        if column['ceiling'] < height:
            continue
        x, y = column['xy']
        for a in (x[0]-.030, x[1]+.030):
            for b in (y[0]-.030, y[1]+.030):
                xy = [a, b]
                if 'axes' in column:
                    xy = [column['origin'][i]+a*column['axes'][0][i]+b*column['axes'][1][i] for i in range(2)]
                point = xy+[height]
                if clear_segment(point, point, columns):
                    nodes.append(xy)
    costs = [1000. for unused in nodes]
    parents = [-1 for unused in nodes]
    visited = []
    costs[0] = 0.
    for unused in nodes:
        remaining = [i for i in range(len(nodes)) if i not in visited]
        index = min(remaining, key=lambda i: costs[i])
        if costs[index] >= 1000.:
            return None
        if index == 1:
            path = []
            while index != 0:
                path.append(nodes[index]+[height])
                index = parents[index]
            return list(reversed(path))
        visited.append(index)
        for j in remaining:
            if j == index or not clear_segment(nodes[index]+[height], nodes[j]+[height], columns):
                continue
            cost = costs[index]+distance(nodes[index], nodes[j])
            if cost < costs[j]:
                costs[j], parents[j] = cost, index
    return None


def transit(target, q, columns, phase):
    start = list(get_robot_state().end_effector_poses['primary'].position)
    control['planning_columns']=columns
    control['phase']=phase
    control['active_target']=list(target)
    control['planned_route']=[]
    control['candidate_targets']=[{'point':list(target),'status':'candidate'}]
    control['route_status']='SEARCHING ROUTES'
    control['plan_version']+=1
    plans = [[target]]
    heights = [max(start[2], target[2])+.008]
    heights += sorted(set(c['ceiling']+.020 for c in columns if c['ceiling']+.020 > heights[0]))
    for height in heights:
        high_start = start[:2]+[height]
        high_target = target[:2]+[height]
        if not clear_segment(start, high_start, columns) or not clear_segment(high_target, target, columns):
            continue
        route = planar_route(high_start, high_target, columns, height)
        if route is not None:
            plans.append([high_start]+route+[target])
    feasible = []
    for route in plans:
        previous = start
        seed = get_robot_state().joint_positions['primary']
        valid, cost = True, 0.
        for goal in route:
            if not clear_segment(previous, goal, columns):
                valid = False
                break
            cost += distance(previous, goal)
            count = max(1, int(math.ceil(distance(previous, goal)/.035)))
            for k in range(1, count+1):
                point = [previous[i]+(goal[i]-previous[i])*k/count for i in range(3)]
                solved = solve_ik(Pose(point, q, frame), seed_joints=seed)
                if not ik_acceptable(solved):
                    valid = False
                    break
                seed = solved.joint_positions
            if not valid:
                break
            previous = goal
        if valid:
            feasible.append((cost, route))
    if not feasible:
        control['route_status']='NO FEASIBLE ROUTE'
        result.setdefault('plans',[]).append({'phase':phase,'step':control['ticks'],'status':'no_route','target':target,'columns':columns})
        result['motions'].append({'phase': phase, 'reason': 'no_feasible_observed_route', 'target': target, 'control_step': control['ticks']})
        return False
    feasible.sort(key=lambda item: item[0])
    selected=[start]+[list(p) for p in feasible[0][1]]
    control['planned_route']=selected
    control['route_status']='ACCEPTED ROUTE'
    control['candidate_targets']=[]
    result.setdefault('plans',[]).append({'phase':phase,'step':control['ticks'],'status':'accepted','waypoints':selected,'columns':columns})
    control['transit_active']=True
    try:
        for goal in feasible[0][1]:
            if not move(goal, q, phase, columns, .010):
                control['route_status']='EXECUTION BLOCKED'
                return False
    finally:
        control['transit_active']=False
    control['route_status']='ROUTE REACHED'
    return True



def hand_rotation_columns(protected,start_q,goal_q):
    points=[];q=list(start_q)
    for index in range(45):
        points.extend(robot_hand_offsets(q))
        if abs(sum(float(q[i])*float(goal_q[i]) for i in range(4)))>.99999:break
        q=quaternion_step(q,goal_q)
    points.extend(robot_hand_offsets(goal_q))
    envelope=[[min(point[i] for point in points)-.005,max(point[i] for point in points)+.005] for i in range(3)]
    return envelope_columns(protected,envelope,[points])


def observed_body_side_grasps(cup,audit):
    choices=[];rows=[];audit['RGBD_body_side_candidates']=rows
    low,high=cup['box'][2];height=high-low
    for fraction in (.10,.18,.25,.35,.45,.55):
        z=low+fraction*height
        band=[p for p in cup['points'] if abs(float(p[2])-z)<max(.005,.10*height)]
        if len(band)<40:continue
        mid_y=quantile([p[1] for p in band],.5)
        span_x=quantile([p[0] for p in band],.98)-quantile([p[0] for p in band],.02)
        core=[p for p in band if abs(float(p[1])-mid_y)<.60*span_x]
        if len(core)<40:continue
        box=bounds(core);center=[.5*sum(box[i]) for i in range(2)]+[z]
        for degrees in (30.,20.,10.):
            angle=-degrees*math.pi/180.
            # Public hand Y is the jaw-closing axis; public Z is approach.
            # This inverse cyclic quaternion maps hand Y->world X, Z->world Y.
            base=axis_quaternion([.5,-.5,-.5,-.5],[1.,0.,0.],angle)
            for flip in (False,True):
                q=quaternion_product(base,[0.,0.,0.,1.]) if flip else base
                w,x,y,t=q
                approach=[2*(x*t+y*w),2*(y*t-x*w),1-2*(x*x+y*y)]
                closing=[2*(x*y-t*w),1-2*(x*x+t*t),2*(y*t+x*w)]
                projected=[sum(float(point[i])*closing[i] for i in range(3)) for point in core]
                width=quantile(projected,.98)-quantile(projected,.02)
                pre=[center[i]-.035*approach[i] for i in range(3)]
                row={'body_band_z':z,'observed_jaw_width':width,'center':center,'tilt_degrees':degrees,'symmetric_flip':flip,'q':q,'approach':approach,'closing_axis':closing}
                rows.append(row)
                if not .008<width<.078:row['rejected']='own_gripper_aperture';continue
                before=solve_ik(Pose(pre,q,frame),seed_joints=get_robot_state().joint_positions['primary'])
                contact=solve_ik(Pose(center,q,frame),seed_joints=before.joint_positions if before.ok else get_robot_state().joint_positions['primary'])
                row['ik_pre']=before.diagnostics;row['ik_contact']=contact.diagnostics
                if not ik_acceptable(before) or not ik_acceptable(contact):row['rejected']='body_side_ik';continue
                row['accepted']=True
                choices.append({'position':center,'pre':pre,'q':q,'axis':approach,'provider':'RGBD_body_side','body_tilt_degrees':degrees})
    return choices


def grasp_candidates(cup, audit):
    body_choices=observed_body_side_grasps(cup,audit)
    generated = generate_grasps(cup['camera'], cup['mask'], max_candidates=40)
    if not generated.ok:
        audit['grasp_error'] = 'provider_no_grasps'
        return body_choices
    choices = list(body_choices)
    audit['grasps'] = []
    for grasp in generated.grasps:
        matrix = grasp.pose.as_matrix()
        axis = [float(matrix[i, 2]) for i in range(3)]
        # Shared robot calibration: CGN hand-base -> public Panda EEF, 100mm.
        position = [float(grasp.pose.position[i])+.100*axis[i] for i in range(3)]
        pre = [position[i]-.075*axis[i] for i in range(3)]
        q = list(grasp.pose.quaternion_wxyz)
        row = {'provider': 'contact_graspnet', 'width_m': float(grasp.width_m), 'target': position, 'approach': axis}
        audit['grasps'].append(row)
        if not .004 < float(grasp.width_m) <= .080:
            row['rejected'] = 'robot_aperture'
            continue
        seed = get_robot_state().joint_positions['primary']
        before = solve_ik(Pose(pre, q, frame), seed_joints=seed)
        contact = solve_ik(Pose(position, q, frame), seed_joints=before.joint_positions if before.ok else seed)
        row['ik_pre'], row['ik_contact'] = before.diagnostics, contact.diagnostics
        if not ik_acceptable(before) or not ik_acceptable(contact):
            row['rejected'] = 'ik_residual'
            continue
        row['accepted'] = True
        choices.append({'position': position, 'pre': pre, 'q': q, 'axis': axis, 'provider': 'contact_graspnet'})
    return choices


def approach_quaternion(normal, downward):
    # Orthonormal hand axes built from an observed horizontal panel normal.
    z = [normal[0]*math.cos(downward), normal[1]*math.cos(downward), -math.sin(downward)]
    x = [-normal[1], normal[0], 0.]
    y = [z[1]*x[2]-z[2]*x[1], z[2]*x[0]-z[0]*x[2], z[0]*x[1]-z[1]*x[0]]
    m = [[x[i], y[i], z[i]] for i in range(3)]
    trace = m[0][0]+m[1][1]+m[2][2]
    if trace > 0:
        scale = 2*math.sqrt(1+trace)
        return [.25*scale, (m[2][1]-m[1][2])/scale, (m[0][2]-m[2][0])/scale, (m[1][0]-m[0][1])/scale]
    k = max(range(3), key=lambda i: m[i][i])
    i, j = (k+1)%3, (k+2)%3
    scale = 2*math.sqrt(max(.0000001, 1+m[k][k]-m[i][i]-m[j][j]))
    q = [(m[j][i]-m[i][j])/scale, 0., 0., 0.]
    q[k+1], q[i+1], q[j+1] = .25*scale, (m[i][k]+m[k][i])/scale, (m[j][k]+m[k][j])/scale
    return q


def close_observed_door(appliance, protected):
    columns = strict_columns(protected, .09, .10)
    result['door_attempts'] = []
    while not control['stopped'] and control['ticks'] < TOTAL_ACTION_BUDGET:
        door = observe_region(('microwave door', 'open microwave door'), 'door')
        if door is None:
            return 'door_not_observed'
        points = door['points']
        cx, cy = door['center'][:2]
        xx = sum((float(p[0])-cx)**2 for p in points)
        yy = sum((float(p[1])-cy)**2 for p in points)
        xy = sum((float(p[0])-cx)*(float(p[1])-cy) for p in points)
        angle = .5*math.atan2(2*xy, xx-yy)
        tangent = [math.cos(angle), math.sin(angle)]
        normal = [-tangent[1], tangent[0]]
        toward = [appliance['center'][i]-door['center'][i] for i in range(2)]
        if sum(normal[i]*toward[i] for i in range(2)) < 0:
            normal = [-v for v in normal]
        point = [cx, cy, quantile([p[2] for p in points], .75)]
        chosen = None
        for tilt in (25., 40., 10.):
            q = approach_quaternion(normal, tilt*math.pi/180.)
            axis = [normal[0]*math.cos(tilt*math.pi/180.), normal[1]*math.cos(tilt*math.pi/180.), -math.sin(tilt*math.pi/180.)]
            contact = [point[i]-.015*axis[i] for i in range(3)]
            pre = [contact[i]-.075*axis[i] for i in range(3)]
            solved = solve_ik(Pose(pre, q, frame), seed_joints=get_robot_state().joint_positions['primary'])
            final = solve_ik(Pose(contact, q, frame), seed_joints=solved.joint_positions if solved.ok else get_robot_state().joint_positions['primary'])
            if ik_acceptable(solved) and ik_acceptable(final):
                chosen = {'pre': pre, 'contact': contact, 'q': q, 'tilt': tilt}
                break
        audit = {'door': summary(door), 'observed_normal': normal, 'contact_point': point, 'candidate': chosen}
        result['door_attempts'].append(audit)
        if chosen is None:
            return 'door_approach_ik_unavailable'
        if not grip(False) or not transit(chosen['pre'], chosen['q'], columns, 'door_precontact'):
            return 'door_precontact_failed'
        if not move(chosen['contact'], chosen['q'], 'door_contact', columns):
            return 'door_contact_failed'
        push = [chosen['contact'][i]+(.04*normal[i] if i < 2 else 0.) for i in range(3)]
        audit['push_ok'] = move(push, chosen['q'], 'door_push', columns)
        if control['stopped']:
            return 'native_terminated'
        pose = get_robot_state().end_effector_poses['primary']
        retreat = [float(pose.position[i])-(.055*normal[i] if i < 2 else -.025) for i in range(3)]
        if not move(retreat, chosen['q'], 'door_retreat', columns):
            return 'door_retreat_failed'
    return 'episode_ended_or_budget'


def quaternion_product(a,b):
    w,x,y,z=[float(v) for v in a];u,v,t,s=[float(v) for v in b]
    return [w*u-x*v-y*t-z*s,w*v+x*u+y*s-z*t,w*t-x*s+y*u+z*v,w*s+x*t-y*v+z*u]


def align_camera_forward(q,forward,desired):
    a=[float(v) for v in forward];b=[float(v) for v in desired]
    na=math.sqrt(sum(v*v for v in a));nb=math.sqrt(sum(v*v for v in b))
    a=[v/na for v in a];b=[v/nb for v in b]
    dot=max(-1.,min(1.,sum(a[i]*b[i] for i in range(3))))
    cross=[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    if dot<-.999:return None
    delta=[1.+dot]+cross;norm=math.sqrt(sum(v*v for v in delta));delta=[v/norm for v in delta]
    return quaternion_product(delta,q)


def inspect_cavity_floor(appliance,interior,cup,protected):
    audit={'stage':'active_wrist_depth_floor','initial_support_points':len(interior['points'])}
    result['active_perception']=audit
    home=get_robot_state().end_effector_poses['primary']
    outward=observed_entry_outward(appliance,cup)
    # Position and gaze are derived from the accepted observed cavity and the
    # public wrist camera calibration, never a native fixture transform.
    target=[.5*sum(interior['box'][i]) for i in range(3)]
    target[2]=quantile([p[2] for p in interior['points']],.05)+.040
    view=[target[i]+.22*outward[i] for i in range(2)]+[appliance['box'][2][1]+.080]
    q=list(home.quaternion_wxyz)
    columns=empty_hand_columns(protected,q)
    if not transit(view,q,columns,'inspect_cavity_position'):
        audit['reason']='inspection_position_unreached';return interior
    for attempt in range(3):
        observation=get_observation();camera=observation.cameras['robot0_eye_in_hand'];matrix=camera.camera_pose.as_matrix()
        pose=get_robot_state().end_effector_poses['primary']
        direction=[target[i]-float(matrix[i,3]) for i in range(3)]
        forward=[float(matrix[i,2]) for i in range(3)]
        norm=math.sqrt(sum(v*v for v in direction))
        alignment=sum(forward[i]*direction[i] for i in range(3))/norm
        if alignment>.995:break
        newq=align_camera_forward(pose.quaternion_wxyz,forward,direction)
        if newq is None:break
        points=robot_hand_offsets(pose.quaternion_wxyz)+robot_hand_offsets(newq)
        envelope=[[min(p[i] for p in points)-.010,max(p[i] for p in points)+.010] for i in range(3)]
        columns=envelope_columns(protected,envelope,[points])
        if not move(list(pose.position),newq,'inspect_cavity_gaze',columns,.015):break
    observation=get_observation();camera=observation.cameras['robot0_eye_in_hand'];matrix=camera.camera_pose.as_matrix();k=camera.intrinsics
    floor=quantile([p[2] for p in interior['points']],.05)
    front=quantile([sum(float(p[i])*outward[i] for i in range(2)) for p in appliance['points']],.98)
    points=[]
    height,width=camera.depth_m.shape
    for v in range(0,height,3):
        for u in range(0,width,3):
            d=float(camera.depth_m[v,u])
            if not .03<d<2.:continue
            local=[(u-float(k[0,2]))*d/float(k[0,0]),(v-float(k[1,2]))*d/float(k[1,1]),d]
            point=[sum(float(matrix[i,j])*local[j] for j in range(3))+float(matrix[i,3]) for i in range(3)]
            if abs(point[2]-floor)>.010:continue
            if not all(appliance['box'][i][0]-.015<point[i]<appliance['box'][i][1]+.015 for i in range(2)):continue
            if sum(point[i]*outward[i] for i in range(2))>front-.005:continue
            points.append(point)
    audit.update(measured_floor_points=len(points),observed_step=control['ticks'],view=view,estimated_floor_z=floor,
                 basis='actual wrist depth pixels filtered by observed appliance bounds and observed support plane')
    accepted=interior
    if len(points)>=40:
        accepted={'points':points,'box':bounds(points),'center':[quantile([p[i] for p in points],.5) for i in range(3)],
                  'query':'microwave floor (wrist depth estimate)','camera':'robot0_eye_in_hand','score':interior['score'],'observed_step':control['ticks']}
        publish_cloud(accepted,'interior');audit['accepted']=True;audit['support_bounds']=accepted['box']
    else:audit['accepted']=False
    pose=get_robot_state().end_effector_poses['primary']
    columns=empty_hand_columns(protected,pose.quaternion_wxyz)
    transit(list(home.position),list(pose.quaternion_wxyz),columns,'inspection_return_position')
    pose=get_robot_state().end_effector_poses['primary']
    points=robot_hand_offsets(pose.quaternion_wxyz)+robot_hand_offsets(home.quaternion_wxyz)
    envelope=[[min(p[i] for p in points)-.010,max(p[i] for p in points)+.010] for i in range(3)]
    move(list(home.position),list(home.quaternion_wxyz),'inspection_restore_orientation',envelope_columns(protected,envelope,[points]),.015)
    return accepted


def run_task():
    cup = observe_region(('white yellow mug', 'yellow mug', 'mug'), 'cup')
    appliance = observe_region(('microwave oven', 'microwave'), 'appliance')
    interior = observe_region(('microwave interior', 'inside of microwave'), 'interior')
    soap = observe_region(('bottle of dish soap', 'green bottle'), 'protected_soap')
    box = observe_region(('white box', 'white container'), 'protected_box')
    result['scene'] = {'cup': summary(cup) if cup else None, 'appliance': summary(appliance) if appliance else None,
                       'interior': summary(interior) if interior else None, 'protected': [summary(o) for o in (soap, box) if o]}
    if cup is None or appliance is None or interior is None or soap is None or box is None:
        return 'scene_perception_incomplete'
    protected = [soap, box]
    control['observed_appliance'] = appliance
    initial_door = observe_region(('microwave door', 'open microwave door'), 'initial_door_geometry')
    result['initial_observed_door'] = summary(initial_door) if initial_door is not None else None
    interior=inspect_cavity_floor(appliance,interior,cup,protected)
    result['scene']['interior']=summary(interior)
    audit = {'stage': 'grasp_candidates'}
    result['attempts'].append(audit)
    options = grasp_candidates(cup, audit)
    if not options:
        return 'reachable_grasp_unavailable'
    columns = empty_hand_columns(protected,get_robot_state().end_effector_poses['primary'].quaternion_wxyz)
    grasp = None
    audit['approach_trials'] = []
    initial_pose = get_robot_state().end_effector_poses['primary']
    # Prefer a smaller orientation change; keep CGN sampling fixed across rounds.
    options.sort(key=lambda item: (item['provider']!='RGBD_body_side',-item.get('body_tilt_degrees',0),-abs(sum(float(initial_pose.quaternion_wxyz[i])*item['q'][i] for i in range(4)))))
    for candidate in options:
        if control['stopped'] or control['ticks'] >= TOTAL_ACTION_BUDGET:break
        trial = {'candidate': candidate, 'start_step': control['ticks'], 'orientation_translation_decoupled': True}
        audit['approach_trials'].append(trial)
        current = get_robot_state().end_effector_poses['primary']
        cup_height = cup['box'][2][1]-cup['box'][2][0]
        # Heights are derived from the current pose and observed cup, not CAD.
        heights = [max(float(current.position[2]),candidate['pre'][2]+cup_height+.030),
                   candidate['pre'][2]+.5*cup_height+.030]
        trial['clearance_attempts'] = []
        reached = False
        for height in heights:
            current = get_robot_state().end_effector_poses['primary']
            above = candidate['pre'][:2]+[height]
            columns=hand_rotation_columns(protected,current.quaternion_wxyz,candidate['q'])
            check = solve_ik(Pose(above,candidate['q'],frame),seed_joints=get_robot_state().joint_positions['primary'])
            row = {'height':height,'start_step':control['ticks']}
            trial['clearance_attempts'].append(row)
            if not ik_acceptable(check):
                row['reason']='above_pose_ik_rejected'
                continue
            if not grip(True):break
            # First rotate at the measured empty-hand clearance position. A
            # translation is never validated assuming an unachieved orientation.
            anchor = list(current.position)
            anchor_q = list(current.quaternion_wxyz)
            rotate = solve_ik(Pose(anchor,candidate['q'],frame),seed_joints=get_robot_state().joint_positions['primary'])
            if ik_acceptable(rotate):
                if not move(anchor,candidate['q'],('body_grasp_orient_in_place' if candidate['provider']=='RGBD_body_side' else 'grasp_orient_in_place'),columns,.010):
                    row['reason']='orientation_in_place_failed'
                    if not move(anchor,anchor_q,'grasp_restore_orientation',columns,.010):
                        row['recovery_failed']=True
                    continue
                columns=empty_hand_columns(protected,candidate['q'])
                if not transit(above,candidate['q'],columns,('body_grasp_translate_above' if candidate['provider']=='RGBD_body_side' else 'grasp_translate_above')):
                    row['reason']='translation_above_failed'
                    # Return toward the last attained pose before another trial.
                    row['recovered']=transit(anchor,candidate['q'],columns,'grasp_retreat_after_block')
                    continue
            else:
                # Some grasp orientations are reachable only near the object.
                # Translate with the attained orientation, then rotate locally.
                if not transit(above,anchor_q,columns,'grasp_translate_before_orientation'):
                    row['reason']='translation_before_orientation_failed'
                    row['recovered']=transit(anchor,anchor_q,columns,'grasp_retreat_after_block')
                    continue
                if not move(above,candidate['q'],'grasp_orient_above',columns,.010):
                    row['reason']='orientation_above_failed'
                    row['recovered']=move(above,anchor_q,'grasp_restore_orientation',columns,.010)
                    continue
            if not move(candidate['pre'],candidate['q'],'grasp_precontact',columns):
                row['reason']='precontact_failed'
                row['recovered']=transit(above,candidate['q'],columns,'grasp_retreat_after_block')
                continue
            if not move(candidate['position'],candidate['q'],'grasp_contact',columns,.006):
                row['reason']='contact_failed'
                row['recovered']=move(candidate['pre'],candidate['q'],'grasp_withdraw_contact',columns)
                continue
            reached=True
            row['reason']='grasp_contact_reached'
            break
        if reached:
            grasp=candidate
            trial['reason']='grasp_contact_reached'
            break
        trial['reason']='clearance_attempts_failed'
    if grasp is None:
        return 'all_candidate_approaches_failed'
    audit['grasp'] = grasp
    if not grip(False):
        return 'gripper_close_interrupted'
    closure = list(get_robot_state().end_effector_poses['primary'].position)
    cup_height = cup['box'][2][1]-cup['box'][2][0]
    lift = closure[:2]+[closure[2]+max(.06, .8*cup_height)]
    down = max(.10, closure[2]-cup['box'][2][0])
    footprint = max(.09, max(cup['box'][i][1]-cup['box'][i][0] for i in range(2)))
    held_columns = strict_columns(protected, footprint, down)
    if not move(lift, grasp['q'], 'test_lift', held_columns):
        return 'lift_failed'
    lifted = observe_region(('yellow mug', 'white yellow mug', 'mug'), 'lift_verification')
    verified = lifted is not None and lifted['box'][2][0] > cup['box'][2][0]+.025
    audit['lift_verified'] = verified
    if not verified:
        return 'lift_unverified'
    lifted_raw = summary(lifted)
    held_pose_before_crop = get_robot_state().end_effector_poses['primary']
    expected = [float(held_pose_before_crop.position[i])+cup['center'][i]-closure[i] for i in range(3)]
    spans = [cup['box'][i][1]-cup['box'][i][0] for i in range(3)]
    local_points = [p for p in lifted['points'] if all(abs(float(p[i])-expected[i]) <= .60*spans[i]+.020 for i in range(3))]
    audit['held_localization'] = {'raw':lifted_raw,'expected_from_measured_lift':expected,'cropped_point_count':len(local_points),'reference_spans_from_initial_RGBD':spans}
    if len(local_points) < 40:
        return 'held_geometry_not_supported_near_grasp_prediction'
    lifted = {**lifted,'points':local_points,'box':bounds(local_points),'center':[quantile([p[i] for p in local_points],.5) for i in range(3)]}
    audit['held_localization']['cropped'] = summary(lifted)
    publish_cloud(lifted,'cup')
    envelope = measured_transport_envelope(lifted, grasp['q'])
    audit['measured_held_envelope'] = envelope
    held_columns = envelope_columns(protected, envelope)
    door = observe_region(('microwave door', 'open microwave door'), 'carry_door_geometry')
    if door is None:
        door = initial_door
        audit['door_source'] = 'initial_public_RGBD_reused_before_any_door_manipulation'
    else:
        audit['door_source'] = 'post_lift_public_RGBD'
    if door is not None:
        panel = observed_panel_column(door, envelope)
        if panel is not None:
            held_columns.append(panel)
    entry=select_entry_orientation(cup,lifted,interior,door,protected,grasp['q'],audit)
    if entry is None:return 'no_observed_front_entry'
    placement=entry['placement']
    held_columns=entry['columns']
    grasp['q']=entry['q']
    audit['placement']=placement
    front,insertion,release=placement['front'],placement['insert'],placement['release']
    if not transit(front, grasp['q'], held_columns, 'carry_to_front'):
        return 'front_transport_failed'
    if not move(insertion, grasp['q'], 'insert_cup', held_columns):
        return 'insertion_failed'
    audit['visual_insertion_corrections']=[]
    for correction in range(6):
        visible=observe_region(('yellow mug','white yellow mug','mug'),'lift_verification')
        if visible is None:return 'inserted_cup_not_observed'
        current=get_robot_state().end_effector_poses['primary']
        delta=[placement['floor_center'][i]-visible['center'][i] for i in range(2)]
        error=math.sqrt(sum(v*v for v in delta))
        audit['visual_insertion_corrections'].append({'iteration':correction,'observed':summary(visible),'error_xy_m':error})
        if error<=.018:break
        envelope=measured_transport_envelope(visible,grasp['q']);held_columns=envelope_columns(protected,envelope)+observed_roof_columns(envelope)
        fresh_door=observe_region(('open microwave door','microwave door'),'carry_door_geometry')
        if fresh_door is not None:
            panel=observed_panel_column(fresh_door,envelope)
            if panel is not None:held_columns.append(panel)
        target=[float(current.position[i])+delta[i] for i in range(2)]+[float(current.position[2])]
        if not move(target,grasp['q'],'visual_insert_correction',held_columns,.010):return 'visual_insertion_correction_failed'
    else:return 'visual_insertion_not_aligned'
    # Re-anchor lowering to the observed held cup after any contact/slip.
    current=get_robot_state().end_effector_poses['primary']
    release=list(current.position[:2])+[placement['floor_observed']+float(current.position[2])-visible['box'][2][0]+.006]
    lowered=move(release,grasp['q'],'lower_cup',held_columns,.008)
    if not lowered:
        if control['stopped']:return 'release_interrupted'
        attained=get_robot_state().end_effector_poses['primary']
        visible=observe_region(('yellow mug','white yellow mug','mug'),'lift_verification')
        error=distance(attained.position,release)
        alignment=abs(sum(float(attained.quaternion_wxyz[i])*float(grasp['q'][i]) for i in range(4)))
        gap=(visible['box'][2][0]-placement['floor_observed']) if visible is not None else None
        expected=[placement['floor_center'][i] for i in range(2)]
        xy_error=distance(visible['center'][:2],expected) if visible is not None else 100.
        acceptable=visible is not None and -.010<=gap<=.025 and error<=.020 and alignment>=.998 and xy_error<=.020
        audit['visual_support_release']={'TCP_error_m':error,'observed_bottom_floor_gap_m':gap,'observed_center_error_xy_m':xy_error,'accepted':acceptable,'basis':'fresh RGB-D plus observed floor and measured robot pose; no contact truth'}
        if not acceptable:return 'release_support_not_verified'
    if not grip(True):return 'release_interrupted'
    audit['released'] = True
    if control['stopped']:
        return 'native_terminated'
    columns=empty_hand_columns(protected,grasp['q'])
    if not transit(front, grasp['q'], columns, 'empty_retreat'):
        return 'empty_retreat_failed'
    current=get_robot_state().end_effector_poses['primary']
    observe_pose=[float(robot.end_effector_poses['primary'].position[0]),cup['center'][1],max(float(robot.end_effector_poses['primary'].position[2]),appliance['box'][2][1]+.080)]
    transit(observe_pose,list(current.quaternion_wxyz),columns,'clear_external_door_view')
    return close_observed_door(appliance, protected)


def robot_hand_offsets(q):
    w,x,y,z=[float(v) for v in q]
    rotation=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
              [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
              [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
    opening=max(0.,min(1.,float(get_robot_state().gripper_positions['primary'])))*.040
    local=[]
    # Public quaternion is robot eef-link orientation, not gripper-root
    # orientation. Own root -90deg and hand geom +90deg cancel.
    for p in ROBOT_HAND_VERTICES:local.append([p[0],p[1],p[2]-.097])
    for p in ROBOT_FINGER_VERTICES:
        local.append([p[0],p[1]+opening,p[2]+.0524-.097])
        local.append([-p[0],-p[1]-opening,p[2]+.0524-.097])
    for sign in (-1.,1.):
        for a in (-.008,.008):
            for b in (-.004,.004):
                for c in (-.008,.008):local.append([a,sign*(opening+.0035)+b,-.0036+c])
    return [[sum(rotation[i][j]*p[j] for j in range(3)) for i in range(3)] for p in local]


def measured_transport_envelope(cup,q):
    pose=get_robot_state().end_effector_poses['primary']
    offsets=[[float(p[i])-float(pose.position[i]) for i in range(3)] for p in cup['points']]
    hand=robot_hand_offsets(q)
    control['transport_support_components']=[list(offsets),hand]
    offsets+=hand
    control['transport_support_points']=offsets
    return [[min(p[i] for p in offsets)-.005,max(p[i] for p in offsets)+.005] for i in range(3)]


def empty_hand_columns(protected,q):
    points=robot_hand_offsets(q)
    envelope=[[min(p[i] for p in points)-.005,max(p[i] for p in points)+.005] for i in range(3)]
    return envelope_columns(protected,envelope,[points])


def yaw_quaternion(q,angle):
    a,b=math.cos(angle/2),math.sin(angle/2)
    w,x,y,z=[float(v) for v in q]
    return [a*w-b*z,a*x-b*y,a*y+b*x,a*z+b*w]


def yaw_points(points,origin,angle):
    c,s=math.cos(angle),math.sin(angle)
    return [[origin[0]+c*(float(p[0])-origin[0])-s*(float(p[1])-origin[1]),
             origin[1]+s*(float(p[0])-origin[0])+c*(float(p[1])-origin[1]),float(p[2])] for p in points]


def observed_entry_outward(appliance,cup):
    # Principal normal of the observed appliance facade, signed toward the
    # initial cup. This is a visual estimate, not a native hinge/asset axis.
    pts=appliance['points'];center=appliance['center']
    xx=sum((float(p[0])-center[0])**2 for p in pts)
    yy=sum((float(p[1])-center[1])**2 for p in pts)
    xy=sum((float(p[0])-center[0])*(float(p[1])-center[1]) for p in pts)
    angle=.5*math.atan2(2*xy,xx-yy)
    normal=[-math.sin(angle),math.cos(angle)]
    if sum(normal[i]*(cup['center'][i]-center[i]) for i in range(2))<0:normal=[-v for v in normal]
    return normal


def choose_observed_placement(cup,lifted,interior,columns,q,audit):
    control['phase']='choose_observed_entry'
    control['planning_columns']=columns
    control['planned_route']=[];control['active_target']=None
    control['route_status']='SEARCHING FRONT-ENTRY POSES';control['candidate_targets']=[]
    floor=quantile([p[2] for p in interior['points']],.05)
    floor_points=[p for p in interior['points'] if abs(float(p[2])-floor)<=.006]
    if len(floor_points)<30:return None
    appliance=control['observed_appliance']
    outward=observed_entry_outward(appliance,cup)
    front_plane=quantile([sum(float(p[i])*outward[i] for i in range(2)) for p in appliance['points']],.98)
    support=control['transport_support_points']
    inward_support=min(sum(p[i]*outward[i] for i in range(2)) for p in support)
    pose=get_robot_state().end_effector_poses['primary']
    feasible=[];candidates=[]
    for fx in (.5,.25,.75,.15,.85,.95,.98):
        for fy in (.5,.25,.75,.90):
            desired=[quantile([p[0] for p in floor_points],fx),quantile([p[1] for p in floor_points],fy)]
            point=min(floor_points,key=lambda p:distance([float(p[0]),float(p[1])],desired))
            center=[float(point[0]),float(point[1])]
            release=[center[i]+float(pose.position[i])-lifted['center'][i] for i in range(2)]+[floor+float(pose.position[2])-lifted['box'][2][0]+.006]
            insert=release[:2]+[release[2]+.025]
            cup_front=max(sum((float(point[i])-lifted['center'][i])*outward[i] for i in range(2)) for point in lifted['points'])
            if sum(center[i]*outward[i] for i in range(2))+cup_front>front_plane-.010:
                candidates.append({'floor_center':center,'reason':'observed_cup_not_fully_behind_opening_plane'})
                continue
            amount=max(.025,front_plane+.025-(sum(insert[i]*outward[i] for i in range(2))+inward_support))
            front=[insert[i]+amount*outward[i] for i in range(2)]+[insert[2]]
            row={'floor_center':center,'release':release,'insert':insert,'front':front,'outward':outward,'front_plane_from_RGBD':front_plane}
            candidates.append(row);control['candidate_targets'].append({'point':front,'status':'candidate'})
            if not clear_segment(release,release,columns) or not clear_segment(front,insert,columns):
                row['reason']='front_entry_swept_geometry_blocked';continue
            seed=get_robot_state().joint_positions['primary']
            valid=True
            for target in (front,insert,release):
                ik=solve_ik(Pose(target,q,frame),seed_joints=seed)
                if not ik_acceptable(ik):valid=False;break
                seed=ik.joint_positions
            if not valid:row['reason']='front_entry_ik';continue
            row['reason']='candidate_reachable'
            cost=distance(list(pose.position),front)+distance(front,insert)
            feasible.append((cost,{'floor_observed':floor,'floor_patch_points':len(floor_points),'front':front,'insert':insert,'release':release,'floor_center':center,'entry_outward':outward}))
    audit['placement_search']=candidates
    if not feasible:control['route_status']='NO FRONT-ENTRY POSE';return None
    feasible.sort(key=lambda item:item[0]);chosen=feasible[0][1]
    control['active_target']=chosen['front'];control['route_status']='FRONT ENTRY SELECTED'
    return chosen


def axis_quaternion(q,axis,angle):
    a=math.cos(angle/2);b=[math.sin(angle/2)*v for v in axis]
    w,x,y,z=[float(v) for v in q];u,v,t=b
    return [a*w-u*x-v*y-t*z,a*x+u*w+v*z-t*y,a*y-u*z+v*w+t*x,a*z+u*y-v*x+t*w]


def axis_points(points,origin,axis,angle):
    c,s=math.cos(angle),math.sin(angle);a,b,d=axis;out=[]
    for point in points:
        x,y,z=[float(point[i])-origin[i] for i in range(3)]
        dot=a*x+b*y+d*z
        out.append([origin[0]+c*x+s*(b*z-d*y)+(1-c)*dot*a,
                    origin[1]+c*y+s*(d*x-a*z)+(1-c)*dot*b,
                    origin[2]+c*z+s*(a*y-b*x)+(1-c)*dot*d])
    return out


def held_orientation(q,points,origin,axis,tilt,yaw):
    tilted=axis_points(points,origin,axis,tilt)
    return yaw_quaternion(axis_quaternion(q,axis,tilt),yaw),yaw_points(tilted,origin,yaw)


def observed_roof_columns(envelope):
    appliance=control['observed_appliance']
    z=quantile([p[2] for p in appliance['points']],.98)
    top=[p for p in appliance['points'] if abs(float(p[2])-z)<.012]
    if len(top)<40:return []
    box=bounds(top)
    # Thin surface occupancy and uncertainty from measured roof points, not
    # a solid appliance box, asset thickness, or hidden cavity geometry.
    box[2]=[min(box[2][0],z-.006),max(box[2][1],z+.006)]
    columns=envelope_columns([{'box':box}],envelope)
    for column in columns:
        column['role']='observed_roof_routing_only'
        column['source']='observed appliance top-plane RGB-D support with 6mm depth uncertainty'
        column['observed_surface_box']=box
    return columns


def select_entry_orientation(cup,lifted,interior,door,protected,q,audit):
    # Make room for a held-object rotation above the visually observed table.
    pose=get_robot_state().end_effector_poses['primary'];origin=[float(v) for v in pose.position]
    radius=max(max(distance(p,origin) for p in lifted['points']),max(distance(p,[0.,0.,0.]) for p in robot_hand_offsets(q)))
    rotation_height=max(origin[2],cup['box'][2][0]+radius+.030)
    if rotation_height>origin[2]+.005:
        before=list(origin);origin=origin[:2]+[rotation_height]
        if not move(origin,q,'held_rotation_clearance',strict_columns(protected,.10,.12),.010):return None
        fresh=observe_region(('yellow mug','white yellow mug','mug'),'lift_verification')
        if fresh is None:return None
        expected=[lifted['center'][i]+origin[i]-before[i] for i in range(3)]
        spans=[lifted['box'][i][1]-lifted['box'][i][0] for i in range(3)]
        local=[p for p in fresh['points'] if all(abs(float(p[i])-expected[i])<=.65*spans[i]+.020 for i in range(3))]
        if len(local)<40:return None
        lifted={**fresh,'points':local,'box':bounds(local),'center':[quantile([p[i] for p in local],.5) for i in range(3)]}
        publish_cloud(lifted,'cup')
        origin=[float(v) for v in get_robot_state().end_effector_poses['primary'].position]
    options=[];audit['entry_orientation_search']=[]
    rotations=[([1.,0.,0.],0.)]
    rotations += [([1.,0.,0.],tilt) for tilt in (-60.,60.,-30.,30.)]
    rotations += [([0.,1.,0.],tilt) for tilt in (-60.,60.,-30.,30.)]
    for axis,tilt_degrees in rotations:
        for yaw_degrees in (0.,-45.,45.,-90.,90.):
            tilt=tilt_degrees*math.pi/180.;yaw=yaw_degrees*math.pi/180.
            candidate_q,points=held_orientation(q,lifted['points'],origin,axis,tilt,yaw)
            moved={**lifted,'points':points,'box':bounds(points),'center':[quantile([p[i] for p in points],.5) for i in range(3)]}
            envelope=measured_transport_envelope(moved,candidate_q)
            columns=envelope_columns(protected,envelope)+observed_roof_columns(envelope)
            if door is not None:
                panel=observed_panel_column(door,envelope)
                if panel is not None:columns.append(panel)
            row={'tilt_axis':axis,'tilt_degrees':tilt_degrees,'yaw_degrees':yaw_degrees,'q':candidate_q}
            audit['entry_orientation_search'].append(row)
            placement=choose_observed_placement(cup,moved,interior,columns,candidate_q,row)
            row['placement']=placement
            if placement is None:continue
            robot_home=robot.end_effector_poses['primary']
            sweep_radius=max(max(distance(point,origin) for point in lifted['points']),max(distance(point,[0.,0.,0.]) for point in robot_hand_offsets(q)))
            high=max(origin[2],control['observed_appliance']['box'][2][1]+sweep_radius+.040)
            anchors=[list(origin),origin[:2]+[high],[float(robot_home.position[0]),float(robot_home.position[1]),high]]
            anchor=None
            for proposal in anchors:
                before=solve_ik(Pose(proposal,q,frame),seed_joints=get_robot_state().joint_positions['primary'])
                rotate_ik=solve_ik(Pose(proposal,candidate_q,frame),seed_joints=before.joint_positions if before.ok else get_robot_state().joint_positions['primary'])
                if ik_acceptable(before) and ik_acceptable(rotate_ik):anchor=proposal;break
            if anchor is None:row['reason']='no_reachable_rotation_anchor';continue
            row['rotation_anchor']=anchor
            cost=distance(origin,anchor)+distance(anchor,placement['front'])+.04*(abs(tilt)+abs(yaw))
            options.append((cost,candidate_q,moved,columns,placement,axis,tilt,yaw,anchor))
        # Stop after finding candidates in a lower-complexity tilt family.
        if options:break
    if not options:return None
    options.sort(key=lambda item:item[0])
    for cost,candidate_q,moved,columns,placement,axis,tilt,yaw,anchor in options:
        if distance(origin,anchor)>.005:
            envelope=measured_transport_envelope(lifted,q)
            transfer=envelope_columns(protected,envelope)+observed_roof_columns(envelope)
            if door is not None:
                panel=observed_panel_column(door,envelope)
                if panel is not None:transfer.append(panel)
            if not transit(anchor,q,transfer,'carry_to_rotation_anchor'):
                audit['rotation_anchor_failure']='transfer_failed';return None
            actual=get_robot_state().end_effector_poses['primary']
            shift=[float(actual.position[i])-origin[i] for i in range(3)]
            expected=[lifted['center'][i]+shift[i] for i in range(3)]
            fresh=observe_region(('yellow mug','white yellow mug','mug'),'lift_verification')
            if fresh is None:return None
            span=max(lifted['box'][i][1]-lifted['box'][i][0] for i in range(3))
            local=[point for point in fresh['points'] if distance(point,expected)<span]
            if len(local)<40:return None
            lifted={**fresh,'points':local,'box':bounds(local),'center':[quantile([point[i] for point in local],.5) for i in range(3)]}
            publish_cloud(lifted,'cup')
            origin=[float(v) for v in actual.position]
            predicted=held_orientation(q,lifted['points'],origin,axis,tilt,yaw)[1]
            moved={**lifted,'points':predicted,'box':bounds(predicted),'center':[quantile([point[i] for point in predicted],.5) for i in range(3)]}
            audit['rotation_anchor_used']=origin
        sweep=[];count=max(1,int(math.ceil((abs(tilt)+abs(yaw))/(10.*math.pi/180.))))
        for k in range(count+1):
            qk,ps=held_orientation(q,lifted['points'],origin,axis,tilt*k/count,yaw*k/count)
            sweep.extend([[float(p[i])-origin[i] for i in range(3)] for p in ps[::max(1,len(ps)//500)]])
            sweep.extend(robot_hand_offsets(qk))
        swept_envelope=[[min(p[i] for p in sweep)-.005,max(p[i] for p in sweep)+.005] for i in range(3)]
        rotation_columns=envelope_columns(protected,swept_envelope,[sweep])
        if not clear_segment(origin,origin,rotation_columns):continue
        if abs(tilt)+abs(yaw)>.001:
            if not move(origin,candidate_q,'orient_held_cup_for_entry',rotation_columns,.015):return None
            candidate_q=list(get_robot_state().end_effector_poses['primary'].quaternion_wxyz)
            observed=observe_region(('yellow mug','white yellow mug','mug'),'lift_verification')
            if observed is None:return None
            expected=moved['center'];span=max(moved['box'][i][1]-moved['box'][i][0] for i in range(3))
            local=[p for p in observed['points'] if distance(p,expected)<span]
            if len(local)<40:return None
            moved={**observed,'points':local,'box':bounds(local),'center':[quantile([p[i] for p in local],.5) for i in range(3)]}
            publish_cloud(moved,'cup')
        envelope=measured_transport_envelope(moved,candidate_q);columns=envelope_columns(protected,envelope)+observed_roof_columns(envelope)
        if door is not None:
            panel=observed_panel_column(door,envelope)
            if panel is not None:columns.append(panel)
        chosen=choose_observed_placement(cup,moved,interior,columns,candidate_q,audit)
        if chosen is not None:
            audit['chosen_entry_rotation']={'tilt_axis':axis,'tilt_degrees':tilt*180/math.pi,'yaw_degrees':yaw*180/math.pi}
            return {'q':candidate_q,'placement':chosen,'columns':columns}
    return None





def support_axes():
    axes=[[0.,0.,1.]]
    for degrees in range(0,180,15):
        a=degrees*math.pi/180.;x,y=math.cos(a),math.sin(a)
        axes.append([x,y,0.])
        axes.append([x/math.sqrt(2),y/math.sqrt(2),1/math.sqrt(2)])
        axes.append([x/math.sqrt(2),y/math.sqrt(2),-1/math.sqrt(2)])
    return axes


def tcp_forbidden_polytopes(vertices,components,padding=.015):
    axes=support_axes();bounds_obstacle=[]
    for axis in axes:
        values=[sum(float(p[i])*axis[i] for i in range(3)) for p in vertices]
        bounds_obstacle.append([min(values),max(values)])
    polytopes=[]
    for points in components:
        slabs=[]
        for axis,obstacle in zip(axes,bounds_obstacle):
            values=[sum(float(p[i])*axis[i] for i in range(3)) for p in points]
            slabs.append({'axis':axis,'low':obstacle[0]-max(values)-padding-.005,
                          'high':obstacle[1]-min(values)+padding+.005})
        center=[sum(float(p[i]) for p in vertices)/len(vertices)-sum(float(p[i]) for p in points)/len(points) for i in range(3)]
        polytopes.append({'slabs':slabs,'interior_point':center})
    return polytopes


def polytope_segment_hits(start,finish,polytope):
    enter,leave=0.,1.
    for slab in polytope['slabs']:
        axis=slab['axis'];a=sum(float(start[i])*axis[i] for i in range(3));b=sum(float(finish[i])*axis[i] for i in range(3))
        d=b-a;low,high=slab['low'],slab['high']
        if abs(d)<1e-9:
            if a<low or a>high:return False
        else:
            first,second=(low-a)/d,(high-a)/d
            enter=max(enter,min(first,second));leave=min(leave,max(first,second))
            if enter>leave:return False
    return True


def envelope_columns(objects,envelope,components=None):
    if components is None:components=control.get('transport_support_components')
    columns=[]
    for obj in objects:
        column={'xy':[[obj['box'][i][0]-envelope[i][1]-.015,obj['box'][i][1]-envelope[i][0]+.015] for i in range(2)],
                'ceiling':obj['box'][2][1]-envelope[2][0]+.015,'role':'official_protected_object'}
        if components:
            vertices=[[x,y,z] for x in obj['box'][0] for y in obj['box'][1] for z in obj['box'][2]]
            column['polytopes']=tcp_forbidden_polytopes(vertices,components)
            column['geometry']='3D conservative TCP exclusions; separate robot hand and observed held cloud'
        columns.append(column)
    return columns



def observed_panel_column(door, envelope):
    # Robust vertical-plane fitting to current segmented RGB-D points. The
    # slab width, depth and height all come from these observations, never CAD.
    pts = door['points']
    stride = max(1, len(pts)//90)
    samples = [pts[i] for i in range(0, len(pts), stride)][:90]
    span = max(door['box'][i][1]-door['box'][i][0] for i in range(2))
    candidates = []
    for k in range(70):
        a, b = samples[k%len(samples)], samples[(k*17+29)%len(samples)]
        d = [float(b[i])-float(a[i]) for i in range(2)]
        norm = math.sqrt(sum(v*v for v in d))
        if norm < .25*span:
            continue
        tangent = [v/norm for v in d]
        normal = [-tangent[1], tangent[0]]
        inliers = [p for p in pts if abs(sum((float(p[i])-float(a[i]))*normal[i] for i in range(2))) < .008]
        if len(inliers) >= 40:
            candidates.append((len(inliers), tangent, normal, inliers))
    if not candidates:
        return None
    candidates.sort(key=lambda item: -item[0])
    count, tangent, normal, inliers = candidates[0]
    origin = [quantile([p[i] for p in inliers], .5) for i in range(2)]
    axes = [tangent, normal]
    projected = [[sum((float(p[i])-origin[i])*axis[i] for i in range(2)) for p in inliers] for axis in axes]
    footprint = []
    for axis in axes:
        support=control.get('transport_support_points')
        values=([p[0]*axis[0]+p[1]*axis[1] for p in support] if support else
                [a*axis[0]+b*axis[1] for a in envelope[0] for b in envelope[1]])
        footprint.append([min(values), max(values)])
    box = [[quantile(values, .02)-footprint[i][1]-.010,
            quantile(values, .98)-footprint[i][0]+.010] for i, values in enumerate(projected)]
    publish_cloud({**door,'points':inliers},'door')
    column = {'xy': box, 'axes': axes, 'origin': origin,
              'ceiling': quantile([p[2] for p in inliers], .98)-envelope[2][0]+.015,
              'role': 'observed_door_routing_only', 'observed_inlier_points': count}
    components=control.get('transport_support_components')
    if components:
        depth=[[quantile(values,.02),quantile(values,.98)] for values in projected]
        zrange=[quantile([p[2] for p in inliers],.02),quantile([p[2] for p in inliers],.98)]
        vertices=[[origin[0]+a*axes[0][0]+b*axes[1][0],origin[1]+a*axes[0][1]+b*axes[1][1],z]
                  for a in depth[0] for b in depth[1] for z in zrange]
        column['polytopes']=tcp_forbidden_polytopes(vertices,components,.015)
        column['geometry']='3D TCP exclusions from observed vertical-plane inliers'
    result['observed_door_model'] = {'public_mask': summary(door), 'routing_column': column,
                                     'source': 'current RGB-D vertical-plane fit; not an official safety constraint'}
    return column


result['status'] = run_task()
result['control_steps'] = control['ticks']
control['route_status']='ENDED: '+result['status']
