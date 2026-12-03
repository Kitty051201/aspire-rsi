"""Host-only geometry and bindings for the new supported-fixtures-v1 protocol."""
import hashlib
import itertools
import re
import numpy as np

PROTOCOL = 'supported-fixtures-v1'
SUPPORT = 'white_place_box_1'
BOTTLE = 'bottle_of_carrot_juice_1'
MARGIN = 0.003


class InitializationError(RuntimeError):
    pass


def _array(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise InitializationError('Invalid shape or nonfinite geometry/pose')
    return a


def _sha(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise InitializationError('Missing or invalid source-state SHA256')
    return value


def source_state_sha256(state):
    """Use the original vector's dtype and bytes, without float conversion."""
    return hashlib.sha256(np.asarray(state).tobytes(order='C')).hexdigest()


def model_id(model, kind, name):
    try:
        method = getattr(model, kind + '_name2id', None)
        result = method(name) if callable(method) else getattr(model, kind)(name).id
        result = int(result)
        if result < 0:
            raise ValueError(name)
        return result
    except Exception as exc:
        raise InitializationError(f'Unknown {kind}: {name}') from exc


def model_name(model, kind, index):
    method = getattr(model, kind + '_id2name', None)
    value = method(index) if callable(method) else getattr(model, kind)(index).name
    return value.decode() if isinstance(value, bytes) else value


def nearest_feasible_translation(footprint_min, footprint_max, support_min,
                                 support_max, fixture_xy, origin_bounds,
                                 margin=MARGIN):
    """Nearest world-XY translation; bounds have rows [xmin,xmax],[ymin,ymax]."""
    lo, hi, sl, sh, xy = [_array(v, (2,)) for v in
                         (footprint_min, footprint_max, support_min, support_max, fixture_xy)]
    bounds = _array(origin_bounds, (2, 2))
    if not np.isfinite(margin) or margin < 0 or np.any(lo > hi) or np.any(sl >= sh):
        raise InitializationError('Invalid support bounds or margin')
    lower = np.maximum(bounds[:, 0], xy + hi + margin - sh)
    upper = np.minimum(bounds[:, 1], xy + lo - margin - sl)
    if np.any(lower > upper):
        raise InitializationError('Empty feasible fixture-origin region')
    return np.minimum(np.maximum(xy, lower), upper) - xy


def geom_world_vertices(sim, geom_id):
    """Collision box corners or compiled mesh vertices, transformed to world."""
    m, d, g = sim.model, sim.data, int(geom_id)
    kind = int(m.geom_type[g])
    if kind == 6:
        size = _array(m.geom_size[g], (3,))
        if np.any(size <= 0):
            raise InitializationError('Degenerate box')
        vertices = np.array(list(itertools.product((-1., 1.), repeat=3))) * size
    elif kind == 7:
        mid = int(m.geom_dataid[g])
        if mid < 0 or mid >= len(m.mesh_vertadr):
            raise InitializationError('Invalid collision mesh ID')
        start, count = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        vertices = np.asarray(m.mesh_vert[start:start + count], dtype=float)
        if count < 4 or vertices.shape != (count, 3) or not np.isfinite(vertices).all():
            raise InitializationError('Invalid collision mesh vertices')
    else:
        raise InitializationError(f'Unsupported collision geom type {kind}')
    rotation = _array(np.asarray(d.geom_xmat[g]).reshape(3, 3), (3, 3))
    return vertices @ rotation.T + _array(d.geom_xpos[g], (3,))


def geom_world_aabb(sim, geom_id):
    vertices = geom_world_vertices(sim, geom_id)
    return vertices.min(axis=0), vertices.max(axis=0)


def _geom_ids(domain, name):
    names = list(domain.get_object(name).contact_geoms)
    if not names:
        raise InitializationError(f'No collision geoms for {name}')
    return [model_id(domain.sim.model, 'geom', n) for n in names]


def _top_surface(domain):
    sim, candidates = domain.sim, []
    for g in _geom_ids(domain, SUPPORT):
        geom_world_vertices(sim, g)  # Reject unsupported collision types explicitly.
        if int(sim.model.geom_type[g]) != 6:
            continue
        size = _array(sim.model.geom_size[g], (3,))
        r = np.asarray(sim.data.geom_xmat[g]).reshape(3, 3)
        axis = int(np.argmin(size))
        if abs(r[2, axis]) < np.cos(np.deg2rad(1.0)):
            continue
        normal = r[:, axis] * (1 if r[2, axis] >= 0 else -1)
        center = np.asarray(sim.data.geom_xpos[g]) + normal * size[axis]
        others = [i for i in range(3) if i != axis]
        points = np.array([center + a * size[others[0]] * r[:, others[0]]
                           + b * size[others[1]] * r[:, others[1]]
                           for a, b in itertools.product((-1, 1), repeat=2)])
        # Reject yawed rectangles whose AABB would overstate usable support.
        edges = r[:2, others]
        if np.any(np.min(np.abs(edges), axis=0) > 1e-7):
            raise InitializationError('Top surface is not aligned with world XY')
        candidates.append((float(center[2]), g, points))
    if not candidates:
        raise InitializationError('No nearly horizontal top box surface')
    _, g, points = max(candidates, key=lambda item: item[0])
    return g, points.min(axis=0), points.max(axis=0)


def support_report(domain, margin=MARGIN):
    bounds = [geom_world_aabb(domain.sim, g) for g in _geom_ids(domain, BOTTLE)]
    lo = np.min([b[0] for b in bounds], axis=0)
    hi = np.max([b[1] for b in bounds], axis=0)
    g, sl, sh = _top_surface(domain)
    return {'supported_xy': bool(np.all(lo[:2] - margin >= sl[:2] - 1e-12)
                                 and np.all(hi[:2] + margin <= sh[:2] + 1e-12)),
            'bottle_min': lo.tolist(), 'bottle_max': hi.tolist(),
            'top_min': sl.tolist(), 'top_max': sh.tolist(),
            'top_geom': model_name(domain.sim.model, 'geom', g), 'margin': margin}


def _fixture_names(domain):
    names = {'floor', SUPPORT}
    for attr in ('fixtures_dict', 'fixtures'):
        fixtures = getattr(domain, attr, None)
        if isinstance(fixtures, dict):
            names.update(fixtures)
        elif isinstance(fixtures, (list, tuple)):
            names.update(x if isinstance(x, str) else x.name for x in fixtures)
    for values in domain.parsed_problem.get('fixtures', {}).values():
        names.update([values] if isinstance(values, str) else values)
    return sorted(names)


def _fixture_body(domain, name):
    """Resolve the workspace directly: native get_object(workspace) may be None."""
    model = domain.sim.model
    workspace = getattr(domain, 'workspace_name', 'floor')
    if name == workspace:
        body = model_id(model, 'body', workspace)
    else:
        obj = domain.get_object(name)
        if obj is None:
            raise InitializationError(f'Missing fixture object: {name}')
        if list(obj.joints or []):
            raise InitializationError(f'{name} is not a jointless fixture')
        body = model_id(model, 'body', obj.root_body)
    if int(model.body_jntnum[body]) != 0:
        raise InitializationError(f'{name} is not a jointless model body')
    return body


def capture_fixture_poses(domain):
    m, poses = domain.sim.model, {}
    for name in _fixture_names(domain):
        body = _fixture_body(domain, name)
        parent = int(m.body_parentid[body])
        row = {'body_id': body, 'body_name': model_name(m, 'body', body), 'parent_id': parent,
               'parent_name': model_name(m, 'body', parent),
               'position': np.asarray(m.body_pos[body]).tolist(),
               'quaternion': np.asarray(m.body_quat[body]).tolist()}
        _validate_pose(row)
        poses[name] = row
    return poses


def _validate_pose(row):
    position = _array(row['position'], (3,))
    quaternion = _array(row['quaternion'], (4,))
    if abs(float(np.linalg.norm(quaternion)) - 1.) > 1e-6:
        raise InitializationError('Fixture quaternion is not normalized')
    return position, quaternion


def fixture_origin_bounds(domain):
    region = domain.parsed_problem.get('regions', {}).get('floor_obs_init_region')
    if region is None:
        return np.array([[.05, .15], [.05, .10]]), 'task-specific fallback'
    ranges = _array(region.get('ranges'), (1, 4))[0]
    if region.get('target', 'floor') != 'floor':
        raise InitializationError('Unexpected fixture placement-region target')
    floor = _fixture_body(domain, 'floor')
    rotation = np.asarray(domain.sim.data.body_xmat[floor]).reshape(3, 3)
    if not np.allclose(rotation, np.eye(3), atol=1e-9, rtol=0):
        raise InitializationError('Rotated floor placement frame is unsupported')
    offset = np.asarray(domain.sim.data.body_xpos[floor])[:2]
    bounds = np.array([[ranges[0], ranges[2]], [ranges[1], ranges[3]]]) + offset[:, None]
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise InitializationError('Invalid BDDL placement ranges')
    return bounds, 'parsed_problem.regions.floor_obs_init_region'


def apply_fixture_binding(domain, binding, source_sha):
    """Validate the complete binding before restoring local model poses."""
    if not isinstance(binding, dict) or binding.get('initialization_protocol') != PROTOCOL:
        raise InitializationError('Missing source fixture binding or wrong protocol')
    if _sha(binding.get('source_original_state_sha256')) != _sha(source_sha):
        raise InitializationError('Source-state SHA256 mismatch')
    current = capture_fixture_poses(domain)
    rows = binding.get('fixtures')
    if not isinstance(rows, dict) or set(rows) != set(current):
        raise InitializationError('Missing fixture binding or fixture inventory mismatch')
    validated = []
    for name, row in rows.items():
        for key in ('body_id', 'body_name', 'parent_id', 'parent_name'):
            if row.get(key) != current[name][key]:
                raise InitializationError(f'Fixture topology mismatch: {name}/{key}')
        position, quaternion = _validate_pose(row)
        validated.append((row['body_id'], position, quaternion))
    sim = domain.sim
    old = [(i, sim.model.body_pos[i].copy(), sim.model.body_quat[i].copy())
           for i, _, _ in validated]
    try:
        for i, position, quaternion in validated:
            sim.model.body_pos[i] = position
            sim.model.body_quat[i] = quaternion
        sim.forward()
    except Exception:
        for i, position, quaternion in old:
            sim.model.body_pos[i], sim.model.body_quat[i] = position, quaternion
        sim.forward()
        raise


def reconstruct_fixture_binding(domain, source_sha):
    """Reconstruct only support XY; never change saved object state or dynamics."""
    _sha(source_sha)
    sim = domain.sim
    sim.forward()
    before = capture_fixture_poses(domain)
    report = support_report(domain)
    bounds, bounds_source = fixture_origin_bounds(domain)
    body = before[SUPPORT]['body_id']
    origin = np.asarray(sim.data.body_xpos[body])[:2]
    delta = nearest_feasible_translation(report['bottle_min'][:2], report['bottle_max'][:2],
                                         report['top_min'][:2], report['top_max'][:2],
                                         origin, bounds)
    if report['supported_xy']:
        if np.any(origin < bounds[:, 0]) or np.any(origin > bounds[:, 1]):
            raise InitializationError('Compatible observed fixture lies outside task bounds')
        delta = np.zeros(2)
    binding = {'initialization_protocol': PROTOCOL, 'source_original_state_sha256': source_sha,
               'fixtures': capture_fixture_poses(domain), 'observed_fixtures': before,
               'reconstructed_fixture_names': [], 'bounds_source': bounds_source,
               'reconstruction_note': 'Original per-state fixture/XML poses unavailable; '
                                      'compatible observed poses preserved; otherwise nearest feasible XY.'}
    if np.any(delta != 0):
        parent = before[SUPPORT]['parent_id']
        rotation = np.asarray(sim.data.body_xmat[parent]).reshape(3, 3)
        local_delta = rotation.T @ np.r_[delta, 0.]
        if abs(local_delta[2]) > 1e-12:
            raise InitializationError('World XY repair would require changing fixture local z')
        position = np.array(binding['fixtures'][SUPPORT]['position'])
        position[:2] += local_delta[:2]
        binding['fixtures'][SUPPORT]['position'] = position.tolist()
        binding['reconstructed_fixture_names'] = [SUPPORT]
    qpos, qvel = sim.data.qpos.copy(), sim.data.qvel.copy()
    try:
        apply_fixture_binding(domain, binding, source_sha)
        binding['support_verification'] = support_report(domain)
        if not binding['support_verification']['supported_xy']:
            raise InitializationError('Reconstructed fixture does not support bottle footprint')
        if not np.array_equal(qpos, sim.data.qpos) or not np.array_equal(qvel, sim.data.qvel):
            raise InitializationError('Fixture reconstruction changed object/robot state')
    except Exception:
        rollback = dict(binding, fixtures=before)
        apply_fixture_binding(domain, rollback, source_sha)
        raise
    return binding
