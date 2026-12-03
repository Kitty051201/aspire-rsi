TOTAL_ACTION_BUDGET = 2000
OBSTACLE_REFRESH_STEPS = 5
import math


def quantile(values, fraction):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("Empty geometry")
    return ordered[int((len(ordered) - 1) * fraction)]


def bounds(points):
    return [
        (
            quantile((point[axis] for point in points), 0.02),
            quantile((point[axis] for point in points), 0.98),
        )
        for axis in range(3)
    ]


def midpoint(box):
    return [(pair[0] + pair[1]) * 0.5 for pair in box]


def distance(first, second):
    return math.sqrt(
        sum((float(first[index]) - float(second[index])) ** 2 for index in range(3))
    )


def horizontal_distance(first, second):
    return math.sqrt(
        sum((float(first[index]) - float(second[index])) ** 2 for index in range(2))
    )


state = get_robot_state()
frame = state.base_frame
embodiment = state.embodiment
report = {
    "task": get_task_context().language,
    "motions": [],
    "grasp_attempts": [],
}
control_state = {
    "ticks": 0,
    "total_ticks": 0,
    "target": "alphabet soup",
    "stopped": False,
    "native_stop": None,
    "gripper_target": 1.0,
}


def control_tick(joints):
    if (
        control_state["stopped"]
        or control_state["total_ticks"] >= TOTAL_ACTION_BUDGET
    ):
        return False
    if not configure_scene():
        control_state["held_screen_rejection"] = {"clear":False,"status":"moving_obstacle_observation_unavailable"}
        report["held_motion_rejection"] = control_state["held_screen_rejection"]
        return False
    screen = predict_held_motion(list(joints))
    if not screen["clear"]:
        control_state["held_screen_rejection"] = screen
        report["held_motion_rejection"] = screen
        return False
    outcome = step(
        RobotAction(
            arms={
                "primary": ArmCommand(
                    "joint_position",
                    list(joints),
                    gripper_position=control_state["gripper_target"],
                    embodiment=embodiment,
                )
            }
        )
    )
    control_state["ticks"] += 1
    control_state["total_ticks"] += 1
    if outcome.terminated or outcome.truncated or not outcome.ok:
        control_state["stopped"] = True
        report["last_control_outcome"] = {
            "ok": bool(outcome.ok),
            "terminated": bool(outcome.terminated),
            "truncated": bool(outcome.truncated),
        }
        control_state["native_stop"] = dict(report["last_control_outcome"])
    return not control_state["stopped"]


def command_gripper(opened):
    count = 8 if opened else 12
    if (
        control_state["stopped"]
        or control_state["total_ticks"] >= TOTAL_ACTION_BUDGET
    ):
        return False
    control_state["gripper_target"] = 1.0 if opened else 0.0
    joints = list(get_robot_state().joint_positions["primary"])
    start = control_state["total_ticks"]
    for unused in range(count):
        if not control_tick(joints):
            break
    executed = control_state["total_ticks"] - start
    native = control_state["native_stop"]
    report["last_gripper_outcome"] = {
        "requested_open": bool(opened),
        "steps_executed": executed,
        "ok": bool(native["ok"]) if native is not None else executed == count,
        "terminated": bool(native["terminated"]) if native is not None else False,
        "truncated": bool(native["truncated"]) if native is not None else False,
        "measured_gripper_position": float(get_robot_state().gripper_positions["primary"]),
    }
    if opened and executed == count and not control_state["stopped"]:
        report["held_object_clearance"] = configure_held_object(None)
    return executed == count and not control_state["stopped"]


def hold(count):
    joints = list(get_robot_state().joint_positions["primary"])
    for unused in range(count):
        if not control_tick(joints):
            break


def move(position, quaternion, tolerance=0.012, gentle=False, check_stall=False,
         record_diagnostics=False, diagnostic_stage="full_arm_motion"):
    """Advance along the collision-planned curve only as measured joints catch up.

    Joint gates are tracking controls, never substitutes for Cartesian arrival.
    Holding a planned point uses the shared global budget; there is no movement
    deadline, local step cap, or stalled-motion termination.
    """
    control_state["held_screen_rejection"] = None
    quaternion = [float(v) for v in quaternion]
    norm = math.sqrt(sum(v*v for v in quaternion))
    quaternion = [v/norm for v in quaternion]
    samples, planning_errors = [], []
    reason, arrived, plans = "total_budget_exhausted", False, 0
    tracking_gate, max_segment = .012, .025
    while not control_state["stopped"] and control_state["total_ticks"] < TOTAL_ACTION_BUDGET:
        state_now = get_robot_state()
        measured = state_now.end_effector_poses["primary"]
        error = distance(measured.position, position)
        alignment = abs(sum(float(measured.quaternion_wxyz[i])*quaternion[i] for i in range(4)))
        samples.append({"control_tick":control_state["ticks"],"position_error_m":error,
                        "alignment":alignment,"measured":[float(v) for v in measured.position]})
        if error <= tolerance and alignment >= .998:
            arrived, reason = True, "arrived"
            break
        if not configure_scene():
            reason="moving_obstacle_observation_unavailable"
            break
        planned = None
        # Retry only computation. A stochastic no_result is not path impossibility.
        for compute_attempt in range(3):
            start = [float(v) for v in get_robot_state().joint_positions["primary"]]
            candidate = plan_motion(Pose(list(position), quaternion, frame), start_joints=start)
            plans += 1
            if candidate.ok and candidate.trajectory is not None and len(candidate.trajectory.joint_positions) >= 2:
                trajectory = [[float(v) for v in row] for row in candidate.trajectory.joint_positions]
                if (all(len(row) == len(start) and all(math.isfinite(v) for v in row) for row in trajectory)
                        and max(abs(a-b) for a,b in zip(trajectory[0], start)) <= .015):
                    planned = trajectory
                    break
                planning_errors.append({"code":"invalid_or_unbound_full_arm_trajectory","details":None})
            else:
                planning_errors.append({"code":candidate.error.code.value,"message":candidate.error.message,"details":dict(candidate.error.details)} if candidate.error is not None else {"code":"missing_trajectory","details":{}})
        if planned is None:
            reason = "full_arm_plan_failed"
            report["last_planning_error"] = planning_errors[-1]
            if "scene_collision" in str(planning_errors[-1]) or "held_swept_envelope_collision" in str(planning_errors[-1]):
                before_wait=control_state["total_ticks"]
                wait_joints=list(get_robot_state().joint_positions["primary"])
                for wait_step in range(OBSTACLE_REFRESH_STEPS):
                    if not control_tick(wait_joints):break
                report.setdefault("dynamic_waits",[]).append({"start_step":before_wait,
                    "end_step":control_state["total_ticks"],"reason":"dynamic_scene_blocks_current_plan"})
                if control_state["total_ticks"]>before_wait and not control_state["stopped"]:
                    continue
            break
        steps_before = control_state["total_ticks"]
        # Densify existing planned segments, preserving their joint-space geometry.
        # Never interpolate measured joints straight to a distant goal or skip the
        # planner's curved route. The first point has been bound to measured start.
        previous = planned[0]
        refresh_due = False
        for waypoint_index, waypoint in enumerate(planned[1:], 1):
            divisions = max(1, int(math.ceil(max(abs(a-b) for a,b in zip(previous, waypoint))/max_segment)))
            for part in range(1, divisions+1):
                command = [a+(b-a)*part/divisions for a,b in zip(previous, waypoint)]
                while not control_state["stopped"] and control_state["total_ticks"] < TOTAL_ACTION_BUDGET:
                    if control_state["total_ticks"]-control_state["obstacle_observed_step"]>=OBSTACLE_REFRESH_STEPS:
                        refresh_due=True
                        break
                    actual = [float(v) for v in get_robot_state().joint_positions["primary"]]
                    tracking_error = max(abs(a-b) for a,b in zip(actual, command))
                    if tracking_error <= tracking_gate:
                        break
                    samples.append({"control_tick":control_state["ticks"],"waypoint_index":waypoint_index,
                                    "joint_tracking_error_rad":tracking_error,
                                    "measured_joints":actual,"commanded_joints":command})
                    if not control_tick(command):
                        break
                if refresh_due or control_state["stopped"] or control_state["total_ticks"] >= TOTAL_ACTION_BUDGET or control_state.get("held_screen_rejection"):
                    break
            previous = waypoint
            if refresh_due or control_state["stopped"] or control_state["total_ticks"] >= TOTAL_ACTION_BUDGET or control_state.get("held_screen_rejection"):
                break
        # Very short correction plans must still advance physics rather than spin
        # forever in computation when the Cartesian test is tighter than the gate.
        if refresh_due:
            continue
        if control_state["total_ticks"] == steps_before and not control_state["stopped"]:
            control_tick(planned[-1])
        if control_state.get("held_screen_rejection"):
            reason = "held_swept_envelope_rejected"
            break
        if control_state["stopped"]:
            reason = "interrupted"
            break
    measured = get_robot_state().end_effector_poses["primary"]
    error = distance(measured.position, position)
    alignment = abs(sum(float(measured.quaternion_wxyz[i])*quaternion[i] for i in range(4)))
    if not control_state["stopped"] and error <= tolerance and alignment >= .998:
        arrived, reason = True, "arrived"
    report["motions"].append({"target":list(position),"measured":[float(v) for v in measured.position],
        "arrived":arrived,"position_error_m":error,"alignment":alignment,"reason":reason,
        "planning_backend":"curobo_full_arm","plans":plans,"planning_errors":planning_errors,
        "tracking_gate_rad":tracking_gate,"max_planned_segment_rad":max_segment,
        "diagnostics":{"stage":diagnostic_stage,"samples":samples,"exit_reason":reason}})
    return arrived


def configure_scene():
    tick=control_state["total_ticks"]
    if tick-control_state.get("obstacle_observed_step",-OBSTACLE_REFRESH_STEPS)<OBSTACLE_REFRESH_STEPS:
        return True
    detection=observe_billiard_balls()
    report.setdefault("ball_detection",[]).append({k:v for k,v in detection.items() if k!='points'})
    if not detection['ok']:
        report["missing_protected_geometry"]="billiard_balls"
        return False
    accepted_points=detection['points']
    accepted_views=detection['cameras']
    accepted_observed_step=detection.get('observed_step',tick)
    protected=[{"kind":"billiard_balls","box":detection['box'],"observation_step":tick,
                "forecast_steps":OBSTACLE_REFRESH_STEPS,"measurement":detection.get('measurement',True),
                "source_observation_step":accepted_observed_step}]
    update=configure_protected_obstacles(protected)
    report["protected_scene"]=update
    report.setdefault("obstacle_updates",[]).append(update)
    control_state["obstacle_observed_step"]=tick
    return True


def descend(position, quaternion):
    # The full-arm curve is paced by measured joints; arrival stays Cartesian.
    return move(position, quaternion, tolerance=0.008, gentle=True)


def color_evidence(camera, segmentation):
    rgb = camera.rgb
    mask = segmentation.mask
    blue = 0
    yellow = 0
    count = 0
    for row in range(0, mask.shape[0], 2):
        for col in range(0, mask.shape[1], 2):
            if not bool(mask[row, col]):
                continue
            red = float(rgb[row, col, 0])
            green = float(rgb[row, col, 1])
            value_blue = float(rgb[row, col, 2])
            count += 1
            if value_blue > 1.20 * red and value_blue > 1.08 * green:
                blue += 1
            if red > 1.30 * value_blue and green > 1.12 * value_blue:
                if green > 0.48 * red:
                    yellow += 1
    if count == 0:
        return (0.0, 0.0)
    return (blue / float(count), yellow / float(count))


def find_soup(camera_name="agentview", reference=None):
    observation = get_observation(camera_names=[camera_name])
    camera = observation.cameras[camera_name]
    best = None
    best_score = -100.0
    is_soup = control_state["target"] == "alphabet soup"
    prompts = (
        (
            "alphabet soup can",
            "blue and yellow can",
            "blue cylindrical can",
            "can",
        )
        if is_soup
        else (
            "cream cheese box",
            "blue and white cream cheese package",
            "small blue rectangular cream cheese box",
            "cream cheese package",
        )
    )
    for prompt_index, prompt in enumerate(prompts):
        segmented = segment_text(camera_name, prompt)
        if not segmented.ok:
            continue
        for segmentation in segmented.segmentations:
            try:
                cloud = mask_to_point_cloud(
                    segmentation, camera_name, target_frame=frame
                )
                points = cloud.points
                if len(points) < 25:
                    continue
                box = bounds(points)
                center = midpoint(box)
                spans = [pair[1] - pair[0] for pair in box]
                if max(spans[0], spans[1]) > 0.13:
                    continue
                if max(spans[0], spans[1]) < 0.018:
                    continue
                if spans[2] > 0.19:
                    continue
                if not is_soup and (
                    max(spans[0], spans[1]) > 0.10
                    or min(spans[0], spans[1]) < 0.012
                    or spans[2] > 0.045
                ):
                    continue
                if reference is None and (
                    spans[2] < 0.035 if is_soup else spans[2] <= 0.0
                ):
                    continue

                blue, yellow = color_evidence(camera, segmentation)
                if reference is None and blue < (0.035 if is_soup else 0.025):
                    continue

                separation = 0.0
                if reference is not None:
                    separation = horizontal_distance(center, reference)
                    if separation > 0.065:
                        continue

                score = (
                    5.0 * min(blue, 0.25)
                    + 2.0 * min(blue, yellow, 0.15)
                    + 1.5 * float(segmentation.score)
                    + (0.15 if prompt_index == 0 else 0.0)
                    - 4.0 * separation
                )
                if score > best_score:
                    best_score = score
                    best = {
                        "points": points,
                        "center": center,
                        "box": box,
                        "blue_fraction": blue,
                        "yellow_fraction": yellow,
                        "camera": camera_name,
                        "score": score,
                        "prompt": prompt,
                        "mask_score": float(segmentation.score),
                    }
            except Exception:
                continue
    return best


def perception_summary(found):
    return {
        "center": list(found["center"]),
        "box": found["box"],
        "camera": found["camera"],
        "prompt": found["prompt"],
        "mask_score": found["mask_score"],
        "blue_fraction": found["blue_fraction"],
        "yellow_fraction": found["yellow_fraction"],
    }


def lid_estimate(found):
    top = found["box"][2][1]
    points = [
        point for point in found["points"] if float(point[2]) >= top - 0.009
    ]
    if len(points) < 20:
        return None
    box = bounds(points)
    widths = [box[index][1] - box[index][0] for index in range(2)]
    if min(widths) < 0.018 or max(widths) > 0.12:
        return None
    if max(widths) > 1.8 * min(widths):
        return None
    center = midpoint(box)
    if horizontal_distance(center, found["center"]) > 0.04:
        return None
    return {"center": center, "top": top, "box": box}


def refine_can(found, attempt_report):
    # Called only after measured arrival at an overhead viewing pose.
    center = list(found["center"])
    top = found["box"][2][1]
    bottom = found["box"][2][0]
    if control_state["target"] == "cream cheese box":
        top_points = [point for point in found["points"] if float(point[2]) >= top - 0.005]
        if len(top_points) >= 20:
            top_center = midpoint(bounds(top_points))
            center[0] = top_center[0]
            center[1] = top_center[1]
        wrist = find_soup("robot0_eye_in_hand", reference=center)
        if wrist is not None:
            attempt_report["wrist_selection"] = perception_summary(wrist)
            if abs(wrist["box"][2][1] - top) < 0.015:
                wrist_top = wrist["box"][2][1]
                top_points = [point for point in wrist["points"] if float(point[2]) >= wrist_top - 0.005]
                if len(top_points) >= 20:
                    top_center = midpoint(bounds(top_points))
                    center[0] = top_center[0]
                    center[1] = top_center[1]
                    top = max(top, wrist_top)
        attempt_report["refinement"] = "box_top_surface"
        return {"center": center, "top": top, "bottom": bottom}
    fallback = lid_estimate(found)
    if fallback is not None:
        center[0] = fallback["center"][0]
        center[1] = fallback["center"][1]

    accepted = False
    wrist = find_soup("robot0_eye_in_hand", reference=found["center"])
    if wrist is not None:
        attempt_report["wrist_selection"] = perception_summary(wrist)
        lid = lid_estimate(wrist)
        if lid is not None:
            if (
                abs(lid["top"] - top) < 0.03
                and horizontal_distance(lid["center"], center) < 0.035
            ):
                center[0] = lid["center"][0]
                center[1] = lid["center"][1]
                top = max(top, lid["top"])
                accepted = True

    attempt_report["refinement"] = (
        "wrist_lid" if accepted else "agent_lid" if fallback is not None else "agent_bounds"
    )
    return {"center": center, "top": top, "bottom": bottom}


def find_basket():
    for prompt in ("woven basket", "basket", "white lined basket"):
        found = localize_object(
            prompt, camera_name="agentview", target_frame=frame
        )
        if not found.ok or found.point_cloud is None:
            continue
        points = found.point_cloud.points
        if len(points) < 30:
            continue
        box = bounds(points)
        spans = [pair[1] - pair[0] for pair in box]
        if max(spans[0], spans[1]) < 0.09:
            continue
        return {"center": midpoint(box), "rim": box[2][1], "box": box}
    return None


def choose_orientation(position, pre_position, tried, found):
    current = get_robot_state()
    best = None
    best_cost = 1000000.0
    yaws = [0.0, 45.0, 90.0, 135.0]
    box_grasp = control_state["target"] == "cream cheese box"
    if box_grasp:
        points = found["points"]
        mean_x = sum(float(point[0]) for point in points) / len(points)
        mean_y = sum(float(point[1]) for point in points) / len(points)
        xx = sum((float(point[0]) - mean_x) ** 2 for point in points)
        yy = sum((float(point[1]) - mean_y) ** 2 for point in points)
        xy = sum((float(point[0]) - mean_x) * (float(point[1]) - mean_y) for point in points)
        principal_yaw = math.degrees(0.5 * math.atan2(2.0 * xy, xx - yy))
        # Local gripper Y closes across the package's short dimension.
        yaws = [principal_yaw, principal_yaw + 180.0]
    for yaw_degrees in yaws:
        if yaw_degrees in tried:
            continue
        yaw = math.radians(yaw_degrees)
        quaternion = [0.0, math.cos(yaw * 0.5), math.sin(yaw * 0.5), 0.0]
        pre_ik = solve_ik(
            Pose(list(pre_position), quaternion, frame),
            seed_joints=current.joint_positions["primary"],
        )
        if not pre_ik.ok:
            continue
        grasp_ik = solve_ik(
            Pose(list(position), quaternion, frame),
            seed_joints=pre_ik.joint_positions,
        )
        if not grasp_ik.ok:
            continue
        cost = sum(
            abs(
                float(pre_ik.joint_positions[index])
                - float(current.joint_positions["primary"][index])
            )
            for index in range(len(pre_ik.joint_positions))
        )
        cost += sum(
            abs(
                float(grasp_ik.joint_positions[index])
                - float(pre_ik.joint_positions[index])
            )
            for index in range(len(grasp_ik.joint_positions))
        )
        if box_grasp:
            projections = [
                -math.sin(yaw) * float(point[0]) + math.cos(yaw) * float(point[1])
                for point in found["points"]
            ]
            closing_width = quantile(projections, 0.98) - quantile(projections, 0.02)
            cost += 30.0 * closing_width
        if tried:
            cost += 0.4 * abs(math.cos(yaw))
        if cost < best_cost:
            best_cost = cost
            best = {"quaternion": quaternion, "yaw": yaw_degrees}
    return best


def lift_evidence(before_z, center, minimum_rise):
    after = find_soup(reference=center)
    if after is None:
        after = find_soup("robot0_eye_in_hand", reference=center)
    aperture = float(get_robot_state().gripper_positions["primary"])
    evidence = {"gripper_position": aperture, "visible": after is not None}
    if after is not None:
        rise = quantile((point[2] for point in after["points"]), 0.5) - before_z
        horizontal_error = horizontal_distance(after["center"], center)
        evidence["observed_rise_m"] = rise
        evidence["horizontal_error_m"] = horizontal_error
        evidence["observed_center"] = list(after["center"])
        evidence["verified"] = rise > minimum_rise and horizontal_error < 0.08
        evidence["basis"] = "observed_object_rise"
    else:
        evidence["verified"] = False
        evidence["basis"] = "unverified_aperture_with_visual_occlusion"
    evidence["capture_supported"] = bool(
        evidence["verified"]
        or (after is None and 0.10 < aperture < 0.95)
    )
    return evidence


def segment_crosses_rectangle(start, finish, rectangle):
    enter = 0.0
    leave = 1.0
    for axis in range(2):
        delta = float(finish[axis]) - float(start[axis])
        low, high = rectangle[axis]
        if abs(delta) < 0.000001:
            if float(start[axis]) < low or float(start[axis]) > high:
                return False
            continue
        first = (low - float(start[axis])) / delta
        second = (high - float(start[axis])) / delta
        enter = max(enter, min(first, second))
        leave = min(leave, max(first, second))
        if enter > leave:
            return False
    return True


def transport_feasibility(route, height, quaternion, release_position):
    # Observation-only sweep; returned joints are seeds, never action commands.
    current = get_robot_state()
    previous = [float(value) for value in current.end_effector_poses["primary"].position]
    seed = list(current.joint_positions["primary"])
    goals = [([previous[0], previous[1], height], 0.012)]
    goals += [([point[0], point[1], height], 0.012) for point in route]
    goals.append((list(release_position), 0.010))
    maximum_position = 0.0
    maximum_orientation = 0.0
    unknown = False
    queries = 0
    orientation_limit = 2.0 * math.acos(0.998)
    for goal, tolerance in goals:
        count = max(1, int(math.ceil(distance(previous, goal) / 0.035)))
        start = list(previous)
        for index in range(1, count + 1):
            position = [
                start[axis] + (float(goal[axis]) - start[axis]) * index / count
                for axis in range(3)
            ]
            # Do not impose a new IK test on the already measured initial pose.
            if distance(previous, position) < 0.000001:
                continue
            if queries >= 96:
                return {"status": "unknown", "reason": "query_bound", "queries": queries}
            response = solve_ik(Pose(position, list(quaternion), frame), seed_joints=seed)
            queries += 1
            if not response.ok:
                return {
                    "status": "rejected", "reason": "public_ik_rejection",
                    "position": position, "queries": queries,
                }
            diagnostics = response.diagnostics or {}
            position_error = diagnostics.get("position_error_m")
            orientation_error = diagnostics.get("orientation_error_rad")
            if position_error is None or orientation_error is None:
                unknown = True
            else:
                position_error = float(position_error)
                orientation_error = float(orientation_error)
                if (
                    not math.isfinite(position_error)
                    or not math.isfinite(orientation_error)
                    or position_error < 0.0 or orientation_error < 0.0
                ):
                    unknown = True
                else:
                    maximum_position = max(maximum_position, position_error)
                    maximum_orientation = max(maximum_orientation, orientation_error)
                    if position_error > tolerance or orientation_error > orientation_limit:
                        return {
                            "status": "rejected", "reason": "residual_outside_motion_criteria",
                            "position": position, "position_error_m": position_error,
                            "orientation_error_rad": orientation_error, "queries": queries,
                        }
            seed = list(response.joint_positions)
            previous = position
        previous = [float(value) for value in goal]
    return {
        "status": "unknown" if unknown else "supported",
        "maximum_position_residual_m": maximum_position,
        "maximum_orientation_residual_rad": maximum_orientation,
        "queries": queries,
    }


def run():
    if not configure_scene():
        report["status"] = "protected_geometry_unavailable"
        return report
    basket = find_basket()
    if basket is None:
        report["status"] = "basket_localization_failed"
        return report

    soup = find_soup()
    if soup is None:
        report["status"] = (
            "soup_localization_failed"
            if control_state["target"] == "alphabet soup"
            else "cream_cheese_localization_failed"
        )
        return report

    report["basket"] = basket
    report[
        "initial_soup"
        if control_state["target"] == "alphabet soup"
        else "initial_cream_cheese"
    ] = perception_summary(soup)
    initial_pose = get_robot_state().end_effector_poses["primary"]
    clearance_z = max(
        float(initial_pose.position[2]),
        basket["rim"] + 0.14,
        soup["box"][2][1] + 0.12,
        control_state.get("pickup_return", {}).get("height", float(initial_pose.position[2])),
    )
    if not move([float(initial_pose.position[0]), float(initial_pose.position[1]), clearance_z], list(initial_pose.quaternion_wxyz), gentle=True):
        report["status"] = "environment_stopped" if control_state["stopped"] else "initial_vertical_motion_failed"
        return report
    if not command_gripper(True):
        report["status"] = "opening_interrupted"
        return report

    return_plan = control_state.pop("pickup_return", None)
    report["pickup_route_mode"]="full_arm_direct_to_current_object_view_pose"

    held = False
    quaternion = None
    held_offset = 0.0
    held_xy_offset = [0.0, 0.0]
    tried = []

    for attempt in range(3):
        if control_state["stopped"] or control_state["total_ticks"] >= TOTAL_ACTION_BUDGET or control_state.get("held_screen_rejection"):
            break

        if attempt > 0:
            if not command_gripper(True):
                break
            soup = find_soup()
            if soup is None:
                break

        attempt_report = {
            "selection": perception_summary(soup),
            "attempt": attempt + 1,
        }
        report["grasp_attempts"].append(attempt_report)

        # Establish the viewing pose before using the wrist image.
        center = list(soup["center"])
        top = soup["box"][2][1]
        bottom = soup["box"][2][0]
        height = max(0.006, top - bottom)
        depth = (
            min(0.010, height * 0.40)
            if control_state["target"] == "cream cheese box"
            else min(0.035, height * 0.48)
        )
        pre_z = max(top + 0.10, basket["rim"] + 0.08)
        pre_position = [center[0], center[1], pre_z]
        coarse_grasp = [center[0], center[1], top - depth]
        orientation = choose_orientation(coarse_grasp, pre_position, tried, soup)
        if orientation is None:
            attempt_report["stage"] = "no_untried_orientation"
            break
        quaternion = orientation["quaternion"]
        tried.append(orientation["yaw"])
        attempt_report["yaw_degrees"] = orientation["yaw"]

        if not move(pre_position, quaternion):
            attempt_report["stage"] = "view_pose_failed"
            continue

        refreshed = find_soup(reference=soup["center"])
        if refreshed is not None:
            if (
                abs(refreshed["box"][2][1] - top) < 0.03
                and refreshed["box"][2][1] - refreshed["box"][2][0] > 0.025
            ):
                soup = refreshed

        can = refine_can(soup, attempt_report)
        center = can["center"]
        height = max(0.006, can["top"] - can["bottom"])
        depth = (
            min(0.010, height * 0.40)
            if control_state["target"] == "cream cheese box"
            else min(0.035, height * 0.48)
        )
        grasp_z = can["top"] - depth
        grasp_position = [center[0], center[1], grasp_z]
        pre_position = [center[0], center[1], pre_z]
        attempt_report["grasp_position"] = list(grasp_position)

        if not move(pre_position, quaternion, gentle=True):
            attempt_report["stage"] = "centering_failed"
            continue

        intermediate = [center[0], center[1], can["top"] + 0.035]
        if not move(intermediate, quaternion, tolerance=0.01, gentle=True):
            attempt_report["stage"] = "approach_failed"
            if not move(pre_position, quaternion):
                break
            continue

        if not descend(grasp_position, quaternion):
            attempt_report["stage"] = "grasp_pose_failed"
            if not move(pre_position, quaternion):
                break
            continue

        before_z = quantile((point[2] for point in soup["points"]), 0.5)
        if not command_gripper(False):
            attempt_report["stage"] = "closing_interrupted"
            break
        report["held_object_initial_attachment"] = configure_held_object(soup["box"])
        hold(4)

        short_lift = [center[0], center[1], grasp_z + 0.065]
        if not move(short_lift, quaternion, gentle=True):
            attempt_report["stage"] = "short_lift_failed"
            break
        hold(3)
        short_evidence = lift_evidence(before_z, center, 0.020)
        attempt_report["short_lift"] = short_evidence

        if not short_evidence["capture_supported"]:
            attempt_report["stage"] = "capture_unverified"
            # Return above the observed object before reopening and re-localizing.
            if not move(pre_position, quaternion):
                break
            continue

        short_pose=get_robot_state().end_effector_poses["primary"]
        estimated_bottom=can["bottom"]+float(short_evidence.get("observed_rise_m",0.0))
        estimated_offset=max(0.02,float(short_pose.position[2])-estimated_bottom)
        lift_z=max(grasp_z+0.10,basket["rim"]+estimated_offset+0.045)
        attempt_report["lift_height_basis"]={"observed_basket_rim":basket["rim"],
            "estimated_held_bottom_offset":estimated_offset,"bottom_margin":0.045,"target_z":lift_z}
        if not move([center[0], center[1], lift_z], quaternion, gentle=True):
            attempt_report["stage"] = "lift_failed"
            break
        hold(4)
        evidence = lift_evidence(before_z, center, 0.045)
        attempt_report["full_lift"] = evidence
        held = bool(evidence["capture_supported"])
        attempt_report["lift_verified"] = bool(evidence["verified"])
        if held:
            actual_position = get_robot_state().end_effector_poses["primary"].position
            actual_z = float(actual_position[2])
            observed_bottom = can["bottom"]
            if evidence["verified"]:
                observed_bottom += evidence["observed_rise_m"]
                held_xy_offset = [
                    float(actual_position[index])
                    - float(evidence["observed_center"][index])
                    for index in range(2)
                ]
            else:
                observed_bottom += actual_z - grasp_z
                held_xy_offset = [
                    float(actual_position[index]) - float(center[index])
                    for index in range(2)
                ]
            held_center = evidence["observed_center"] if evidence["verified"] else center
            held_box = [[float(held_center[i])-(soup["box"][i][1]-soup["box"][i][0])/2,
                         float(held_center[i])+(soup["box"][i][1]-soup["box"][i][0])/2] for i in range(2)]
            held_box.append([observed_bottom, observed_bottom+soup["box"][2][1]-soup["box"][2][0]])
            report["held_object_lift_attachment"] = configure_held_object(held_box)
            held_offset = max(0.02, actual_z - observed_bottom)
            attempt_report["stage"] = (
                "lifted" if evidence["verified"] else "capture_inferred"
            )
            break

        attempt_report["stage"] = "lift_unverified"

    if not held or quaternion is None:
        report["status"] = (
            "environment_stopped" if control_state["stopped"] else "grasp_unverified"
        )
        return report

    if control_state["stopped"]:
        report["status"] = "environment_stopped"
        return report

    target = list(basket["center"])
    for index in range(2):
        target[index] += held_xy_offset[index]
    report["transport_grasp_offset_xy_m"] = list(held_xy_offset)
    release_z = basket["rim"] + max(0.075, held_offset + 0.025)
    current = get_robot_state().end_effector_poses["primary"].position
    transfer_surface_top = float(basket["rim"])
    # A downward gripper allowance complements the existing XY footprint.
    # This approximate transport envelope does not model the whole arm.
    transfer_clearance_offset = max(held_offset, 0.02)
    transfer_geometry = []
    geometry_observations = []
    for prompt in (
        "black ball", "black sphere",
    ):
        localized = localize_object(
            prompt, camera_name="agentview", target_frame=frame
        )
        if not localized.ok or localized.point_cloud is None:
            geometry_observations.append({"prompt": prompt, "accepted": False})
            continue
        points = localized.point_cloud.points
        if len(points) < 30:
            geometry_observations.append({"prompt": prompt, "accepted": False})
            continue
        observed_box = bounds(points)
        spans = [float(pair[1]) - float(pair[0]) for pair in observed_box]
        valid = (
            all(math.isfinite(float(value)) for pair in observed_box for value in pair)
            and min(spans) > 0.003
            and max(spans[:2]) <= 0.25
            and 0.015 <= spans[2] <= 0.45
        )
        if not valid:
            geometry_observations.append({"prompt": prompt, "accepted": False})
            continue
        duplicate = None
        for geometry_index, geometry in enumerate(transfer_geometry):
            existing = geometry["box"]
            overlap = 1.0
            observed_volume = 1.0
            existing_volume = 1.0
            for axis in range(3):
                overlap *= max(
                    0.0,
                    min(float(existing[axis][1]), float(observed_box[axis][1]))
                    - max(float(existing[axis][0]), float(observed_box[axis][0])),
                )
                observed_volume *= spans[axis]
                existing_volume *= float(existing[axis][1]) - float(existing[axis][0])
            union_volume = observed_volume + existing_volume - overlap
            if union_volume > 0.0 and overlap / union_volume >= 0.55:
                duplicate = geometry_index
                break
        if duplicate is None:
            duplicate = len(transfer_geometry)
            transfer_geometry.append({
                "prompt": prompt, "prompts": [prompt], "box": observed_box,
            })
        else:
            geometry = transfer_geometry[duplicate]
            geometry["prompts"].append(prompt)
            geometry["box"] = [
                (
                    min(float(geometry["box"][axis][0]), float(observed_box[axis][0])),
                    max(float(geometry["box"][axis][1]), float(observed_box[axis][1])),
                )
                for axis in range(3)
            ]
        geometry_observations.append({
            "prompt": prompt, "accepted": True, "geometry_index": duplicate,
            "box": observed_box,
        })
        transfer_surface_top = max(transfer_surface_top, float(observed_box[2][1]))
    report["transfer_geometry"] = transfer_geometry
    report["transfer_geometry_observations"] = geometry_observations
    report["transfer_clearance_offset_m"] = transfer_clearance_offset
    report["transfer_surface_top_m"] = transfer_surface_top
    base_transit_z = max(
        basket["rim"] + max(0.10, held_offset + 0.045),
        release_z + 0.035,
        float(current[2]),
    )
    transit_z = max(
        base_transit_z,
        transfer_surface_top + transfer_clearance_offset + 0.020,
    )
    # Whole-arm planning owns the detour. Axis-aligned outer corner endpoints
    # can be unreachable even when a path to the basket exists (RSI21 failures).
    # These are alternative goal heights, never unplanned movement commands.
    heights = []
    for height in (base_transit_z, transit_z, transit_z + .06, base_transit_z + .06):
        if not any(abs(height-prior) < .015 for prior in heights):
            heights.append(height)
    report["transport_feasibility_backend"] = "full_arm_direct_goal_alternative_heights"
    report["transport_height_candidates_m"] = heights
    transported = False
    transfer_route = [[target[0], target[1]]]
    for height in heights:
        if control_state["stopped"] or control_state["total_ticks"] >= TOTAL_ACTION_BUDGET or control_state.get("held_screen_rejection"):
            break
        if move([target[0], target[1], height], quaternion, gentle=True,
                record_diagnostics=True, diagnostic_stage="direct_basket_transport"):
            transit_z = height
            transported = True
            break
    report["transfer_route_xy_m"] = transfer_route
    report["transfer_height_m"] = transit_z
    if not transported:
        report["status"] = "transport_alternatives_exhausted"
        return report

    if not move([target[0], target[1], release_z], quaternion, tolerance=0.01, gentle=True):
        report["status"] = "release_pose_failed"
        return report

    if control_state["stopped"]:
        report["status"] = "environment_stopped"
        return report

    report["release_requested"] = True
    opened = command_gripper(True)
    if control_state["stopped"]:
        report["status"] = "environment_stopped_during_release"
        return report
    if not opened:
        report["status"] = "opening_failed_at_release"
        return report

    report["release_completed"] = True
    hold(6)
    if not control_state["stopped"]:
        retreat_z = min(
            transit_z,
            max(basket["rim"] + 0.14, release_z + 0.035),
        )
        report["empty_gripper_retreat_z_m"] = retreat_z
        move([target[0], target[1], retreat_z], quaternion, gentle=True)
        hold(4)
    if control_state["stopped"]:
        report["status"] = "environment_stopped"
        return report
    placed = find_soup(reference=basket["center"])
    report["placement_observation"] = {"visible": placed is not None, "inside_basket_observed": None}
    if placed is not None:
        observed = placed["center"]
        basket_box = basket["box"]
        report["placement_observation"].update({
            "selection": perception_summary(placed),
            "inside_basket_observed": bool(
                basket_box[0][0] < observed[0] < basket_box[0][1]
                and basket_box[1][0] < observed[1] < basket_box[1][1]
                and placed["box"][2][0] < basket["rim"] + 0.015
            ),
        })
    control_state["pickup_return"] = {
        "height": transit_z,
        "route": [[float(current[0]), float(current[1])]]
        + [list(waypoint) for waypoint in transfer_route],
    }
    report["status"] = "released"
    return report


result = {
    "task": report["task"],
    "stage": "alphabet soup",
    "status": "not_started",
    "objects": [],
}
for target_name in ("alphabet soup", "cream cheese box"):
    result["stage"] = target_name
    if control_state["stopped"]:
        result["status"] = "environment_stopped"
        break
    if control_state["total_ticks"] >= TOTAL_ACTION_BUDGET:
        result["status"] = "control_budget_exhausted"
        break

    control_state["ticks"] = 0
    control_state["target"] = target_name
    report.clear()
    report.update({
        "task": result["task"],
        "object": target_name,
        "motions": [],
        "grasp_attempts": [],
    })
    object_report = run()
    object_report["control_ticks"] = control_state["ticks"]
    object_report["total_control_ticks"] = control_state["total_ticks"]
    result["objects"].append(dict(object_report))

    if control_state["stopped"]:
        native_stop = control_state["native_stop"]
        result["status"] = (
            "native_error" if not native_stop["ok"]
            else "native_truncated" if native_stop["truncated"]
            else "native_terminated"
        )
        break
    if object_report["status"] != "released":
        result["status"] = (
            "control_budget_exhausted"
            if control_state["total_ticks"] >= TOTAL_ACTION_BUDGET
            else "object_failed"
        )
        break
    result["status"] = (
        "both_release_sequences_completed" if target_name == "cream cheese box" else "first_release_sequence_completed"
    )

result["control_ticks"] = control_state["total_ticks"]
result["native_stop"] = control_state["native_stop"]
