"""Host-side robustness distribution. No object state enters the policy API."""
from dataclasses import replace
import hashlib
import json
import math
import random

import numpy as np

CONFIG = {
    'version': 'joint_domain_randomization_v1',
    'layout': {'root_xy_range_extension_per_side_m': 0.05,
               'root_z_yaw_extension_deg': 15.0,
               'method': 'expand independent workspace placement samplers; retain conditional support sampling'},
    'lighting': {'position_perturbation_m': 0.20,
                 'direction_perturbation_rad': 0.35,
                 'ambient_rgb_perturbation': 0.15,
                 'diffuse_rgb_perturbation': 0.25,
                 'specular_rgb_perturbation': 0.20,
                 'active_lights_preserved': True},
    'texture': {'types': ['rgb', 'checker', 'noise', 'gradient'],
                'local_rgb_interpolation': 0.25,
                'local_material_interpolation': 0.30,
                'semantic_base_color_preserved_by_local_blending': True},
    'cameras': {'agentview': {'position_perturbation_m': 0.05,
                             'rotation_perturbation_rad': math.radians(10),
                             'fovy_perturbation_deg': 5.0},
                'robot0_eye_in_hand': {'position_perturbation_m': 0.003,
                                       'rotation_perturbation_rad': math.radians(2),
                                       'fovy_perturbation_deg': 2.0}},
    'noise': {'rgb_gaussian_sigma_255_range': [2.0, 6.0],
              'rgb_blur_sigma_px_range': [0.25, 0.65],
              'depth_gaussian_sigma_m_range': [0.001, 0.003],
              'depth_missing_probability_range': [0.002, 0.008]},
    'episode_constant': ['layout', 'lighting', 'texture', 'camera_mounts', 'noise_strength'],
    'per_frame': ['rgb_noise', 'depth_noise', 'depth_missing_pixels'],
    'dynamics_randomization': False,
    'calibration': 'publish current randomized camera intrinsics and extrinsics',
    'scoring': 'unchanged native predicates plus existing contactfix-v2',
    'distribution_label': 'custom joint robustness evaluation, not official saved-layout protocol',
}


def digest(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def child_seed(seed, name):
    return int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:4], 'little')


def noise_parameters(seed, config=CONFIG):
    rng = np.random.RandomState(child_seed(seed, 'sensor_strength'))
    return {key.removesuffix('_range'): float(rng.uniform(*bounds))
            for key, bounds in config['noise'].items()}


def corrupt(rgb, depth, seed, camera_name, timestamp_s, parameters):
    import cv2
    # Repeated reads at the same physical timestamp receive identical noise.
    tick = round(float(timestamp_s) * 1_000_000)
    rng = np.random.RandomState(child_seed(seed, f'frame:{camera_name}:{tick}'))
    rgb_f = cv2.GaussianBlur(np.asarray(rgb, dtype=np.float32), (3, 3),
                             parameters['rgb_blur_sigma_px'])
    rgb_f += rng.normal(0, parameters['rgb_gaussian_sigma_255'], rgb_f.shape)
    noisy_rgb = np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8)
    depth = np.asarray(depth)
    valid = np.isfinite(depth) & (depth > 0)
    noisy_depth = np.zeros_like(depth)
    noisy_depth[valid] = np.maximum(1e-6, depth[valid] + rng.normal(
        0, parameters['depth_gaussian_sigma_m'], int(valid.sum())))
    noisy_depth[rng.random_sample(depth.shape) < parameters['depth_missing_probability']] = 0
    return np.ascontiguousarray(noisy_rgb), np.ascontiguousarray(noisy_depth)


def broaden_layout(domain, config):
    changes = []
    margin = config['layout']['root_xy_range_extension_per_side_m']
    yaw = math.radians(config['layout']['root_z_yaw_extension_deg'])
    # Only root workspace placement samplers are changed. Conditional samplers
    # keep bottle-on-box, bowl-on-stove, and other support relations together.
    for name, sampler in domain.placement_initializer.samplers.items():
        if not (hasattr(sampler, 'x_ranges') and hasattr(sampler, 'y_ranges')):
            continue
        before = {'x_ranges': np.asarray(sampler.x_ranges).tolist(),
                  'y_ranges': np.asarray(sampler.y_ranges).tolist(),
                  'rotation': None if sampler.rotation is None else np.asarray(sampler.rotation).tolist()}
        sampler.x_ranges = [(float(lo) - margin, float(hi) + margin) for lo, hi in sampler.x_ranges]
        sampler.y_ranges = [(float(lo) - margin, float(hi) + margin) for lo, hi in sampler.y_ranges]
        if (getattr(sampler, 'rotation_axis', None) == 'z' and sampler.rotation is not None
                and not isinstance(sampler.rotation, dict)):
            r = np.asarray(sampler.rotation)
            if r.ndim == 0:
                sampler.rotation = (float(r) - yaw, float(r) + yaw)
            elif r.size == 2:
                sampler.rotation = (float(r.min()) - yaw, float(r.max()) + yaw)
        changes.append({'sampler': name, 'before': before,
                        'after': {'x_ranges': sampler.x_ranges, 'y_ranges': sampler.y_ranges,
                                  'rotation': None if sampler.rotation is None else np.asarray(sampler.rotation).tolist()}})
    return changes


def model_snapshot(sim):
    m = sim.model
    return {'camera_pos': np.asarray(m.cam_pos).copy(),
            'camera_quat': np.asarray(m.cam_quat).copy(),
            'camera_fovy': np.asarray(m.cam_fovy).copy(),
            'light_pos': np.asarray(m.light_pos).copy(),
            'light_dir': np.asarray(m.light_dir).copy(),
            'light_ambient': np.asarray(m.light_ambient).copy(),
            'light_diffuse': np.asarray(m.light_diffuse).copy(),
            'light_specular': np.asarray(m.light_specular).copy(),
            'texture_sha256': digest(m.tex_rgb if hasattr(m, 'tex_rgb') else m.tex_data),
            'geom_rgba_sha256': digest(m.geom_rgba),
            'material_sha256': digest(m.mat_rgba),
            'dynamics_sha256': digest(np.concatenate([
                np.asarray(m.body_mass).ravel(), np.asarray(m.body_inertia).ravel(),
                np.asarray(m.geom_friction).ravel(), np.asarray(m.dof_damping).ravel(),
                np.asarray(m.actuator_gainprm).ravel(), np.asarray(m.jnt_range).ravel()]))}


def randomize_visuals(domain, seed, config):
    from robosuite.utils.mjmod import CameraModder, LightingModder, TextureModder
    import mujoco
    sim = domain.sim
    if not hasattr(sim.model, 'tex_rgb'):
        sim.model.tex_rgb = sim.model.tex_data

    class InstalledTextureModder(TextureModder):
        # robosuite 1.4 uses the pre-3.2 texture API. Preserve its actual
        # randomization algorithms while adapting the installed MuJoCo fields.
        def _texture_id(self, name):
            geom_id = self.model.geom_name2id(name)
            material_id = int(self.model.geom_matid[geom_id])
            if material_id < 0:
                return -1
            ids = np.asarray(self.model.mat_texid[material_id])
            return int(ids) if ids.ndim == 0 else int(ids[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])

        def _check_geom_for_texture(self, name):
            return self._texture_id(name) >= 0

        def _name_to_tex_id(self, name):
            if name == 'skybox':
                return super()._name_to_tex_id(name)
            result = self._texture_id(name)
            assert result >= 0
            return result

        def upload_texture(self, name, device_id=0):
            context = self.sim._render_context_offscreen
            if context is not None:
                context.gl_ctx.make_current()
                mujoco.mjr_uploadTexture(self.model._model, context.con, int(self.get_texture(name).id))
            else:
                super().upload_texture(name, device_id)

        def whiten_materials(self):
            geom_alpha = np.asarray(self.model.geom_rgba[:, 3]).copy()
            material_alpha = np.asarray(self.model.mat_rgba[:, 3]).copy()
            super().whiten_materials()
            self.model.geom_rgba[:, 3] = geom_alpha
            self.model.mat_rgba[:, 3] = material_alpha

    before = model_snapshot(sim)
    t = config['texture']
    texture = InstalledTextureModder(sim, random_state=np.random.RandomState(child_seed(seed, 'textures')),
                           randomize_local=True, randomize_material=True,
                           local_rgb_interpolation=t['local_rgb_interpolation'],
                           local_material_interpolation=t['local_material_interpolation'],
                           texture_variations=t['types'], randomize_skybox=False)
    texture.randomize()
    l = config['lighting']
    lighting = LightingModder(sim, random_state=np.random.RandomState(child_seed(seed, 'lighting')),
                             randomize_active=False, position_perturbation_size=l['position_perturbation_m'],
                             direction_perturbation_size=l['direction_perturbation_rad'],
                             ambient_perturbation_size=l['ambient_rgb_perturbation'],
                             diffuse_perturbation_size=l['diffuse_rgb_perturbation'],
                             specular_perturbation_size=l['specular_rgb_perturbation'])
    lighting.randomize()
    for name, c in config['cameras'].items():
        camera = CameraModder(sim, random_state=np.random.RandomState(child_seed(seed, 'camera:' + name)),
                              camera_names=[name],
                              position_perturbation_size=c['position_perturbation_m'],
                              rotation_perturbation_size=c['rotation_perturbation_rad'],
                              fovy_perturbation_size=c['fovy_perturbation_deg'])
        camera.randomize()
    sim.forward()
    after = model_snapshot(sim)
    assert before['dynamics_sha256'] == after['dynamics_sha256'], 'visual randomizer changed physics'
    return {'backend': 'installed robosuite 1.4 TextureModder/LightingModder/CameraModder',
            'before': before, 'after': after,
            'changed': {k: digest(before[k]) != digest(after[k]) if isinstance(before[k], np.ndarray)
                        else before[k] != after[k] for k in before},
            'noise_parameters': noise_parameters(seed, config)}


def install(adapter_class, seed, record, config=CONFIG):
    original_create = adapter_class._create_environment
    original_camera = adapter_class._camera_observation
    parameters = noise_parameters(seed, config)
    np.random.seed(seed)
    random.seed(seed)

    def create(self, metadata):
        env = original_create(self, metadata)
        if getattr(env, '_joint_randomization_installed', False):
            return env
        domain = env.native.env
        layout = broaden_layout(domain, config)
        setup = domain._setup_placement_initializer

        def setup_randomized(*args, **kwargs):
            setup(*args, **kwargs)
            layout[:] = broaden_layout(domain, config)

        # A hard reset rebuilds samplers; apply the distribution to the rebuilt
        # sampler before its first placement sample as well.
        domain._setup_placement_initializer = setup_randomized
        native_reset = env.native.reset

        def reset():
            native_reset()
            visual = randomize_visuals(domain, seed, config)
            domain._update_observables(force=True)
            raw = domain._get_observations()
            record.update(version=config['version'], configuration=config,
                          seed=seed, layout_sampler_changes=layout, applied=visual,
                          runtime_policy_inputs='corrupted RGB-D, robot self-state/model, current camera calibration only')
            return raw

        env.reset = reset
        env._joint_randomization_installed = True
        return env

    def camera(self, camera_name, raw, timestamp_s):
        observation = original_camera(self, camera_name, raw, timestamp_s)
        rgb, depth = corrupt(observation.rgb, observation.depth_m, seed, camera_name, timestamp_s, parameters)
        return replace(observation, rgb=rgb, depth_m=depth)

    adapter_class._create_environment = create
    adapter_class._camera_observation = camera

