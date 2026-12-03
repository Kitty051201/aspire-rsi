"""RSI22.2-only public-observation collision scene for existing full-arm cuRobo planning."""
import numpy as np
from cap_harness.api import CapApi
from cap_harness.registry import ToolRegistry
from cap_harness.contracts import PlanningScene, PointCloud, MotionStrategy
from cap_harness.errors import ErrorCode
from held_geometry import StaticEE, HeldEnvelope


class FullArmApi(CapApi):
    def configure_protected_obstacles(self, objects):
        """Accept RGB-D-derived boxes for tall dark bottle and white support only."""
        self._protected_boxes = []
        clouds = []
        kinds = set()
        for item in objects:
            kind = item['kind']
            if kind not in {'tall_bottle', 'white_box'}:
                raise ValueError('Only benchmark-protected objects belong in this scene')
            box = np.asarray(item['box'], dtype=float)
            if box.shape != (3, 2) or not np.isfinite(box).all() or np.any(box[:, 1] <= box[:, 0]):
                raise ValueError('Invalid public-observation box')
            self._protected_boxes.append({'kind':kind,'box':box + np.array([-.020,.020])})
            # 20 mm public-depth/occlusion and residual tracking allowance.
            # Full robot geometry (including calibrated palm/fingers) remains enabled.
            axes = [np.linspace(a-.020, b+.020, max(2, int(np.ceil((b-a+.04)/.008))+1))
                    for a, b in box]
            clouds.append(np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3))
            kinds.add(kind)
        if kinds != {'tall_bottle', 'white_box'}:
            raise ValueError('Both protected objects must be grounded before moving')
        state = self.get_robot_state()
        self._protected_scene = PlanningScene(PointCloud(np.concatenate(clouds), state.base_frame),
                                              voxel_size_m=.008)
        return {'ok': True, 'objects': sorted(kinds), 'scene_points': len(self._protected_scene.point_cloud.points),
                'padding_m': .020, 'other_objects_constrained': False}

    def _planning_scene_request(self, arm, *, target_point_cloud=None):
        scene = getattr(self, '_protected_scene', None)
        if scene is None:
            raise ValueError('Configure public protected-object geometry first')
        return scene

    def configure_held_object(self, box=None):
        if box is None:
            self._held_envelope = None
            return {'ok':True,'attached':False}
        state = self.get_robot_state()
        predictor = getattr(self, '_held_predictor', None) or StaticEE(self._adapter)
        predictor.calibrate(state.joint_positions['primary'], state.end_effector_poses['primary'])
        envelope = HeldEnvelope(box, state.end_effector_poses['primary'])
        self._held_predictor, self._held_envelope = predictor, envelope
        return {'ok':True,'attached':True,'public_box':np.asarray(box).tolist(),
                'ee_local_center_offset_m':envelope.offset.tolist(),
                'geometry_radius_m':envelope.geometry_radius,'screen_radius_m':envelope.radius,
                'max_joint_sample_rad':.01,'safety_guarantee':False}

    def predict_held_motion(self, joints):
        envelope = getattr(self, '_held_envelope', None)
        if envelope is None:
            return {'clear':True,'status':'no_held_object'}
        try:
            state = self.get_robot_state()
            return envelope.screen([state.joint_positions['primary'],joints],
                                   self._held_predictor,self._protected_boxes)
        except Exception as exc:
            return {'clear':False,'status':'held_prediction_error','error':str(exc)}

    def plan_motion(self, goal, start_joints=None, *, arm='primary', strategy=None, target_point_cloud=None):
        result = super().plan_motion(goal, start_joints, arm=arm,
            strategy=MotionStrategy(pose_planner='curobo-integrated', time_dilation_factor=.5),
            target_point_cloud=None)
        envelope = getattr(self, '_held_envelope', None)
        if result.ok and envelope is not None:
            try:
                screen = envelope.screen(result.trajectory.joint_positions,
                                         self._held_predictor,self._protected_boxes)
            except Exception as exc:
                screen = {'clear':False,'status':'held_prediction_error','error':str(exc)}
            if not screen['clear']:
                return self._plan_failure(ErrorCode.PLANNING_FAILED,
                    'Public held-object swept envelope rejected planned curve',details=screen)
        return result

    def register_tools(self, registry):
        assert not registry.all_specs(), "Expected an empty episode registry"
        registry = ToolRegistry(shared_public_names=registry.shared_public_names | {"configure_protected_obstacles", "configure_held_object", "predict_held_motion"},
                                public_extension_allowlist=registry.public_extension_allowlist)
        result = super().register_tools(registry)
        result.register(self.configure_protected_obstacles, name='configure_protected_obstacles',
                        layer='shared_atomic', capability='planning', public=True)
        for name in ['configure_held_object', 'predict_held_motion']:
            result.register(getattr(self,name), name=name,
                            layer='shared_atomic', capability='planning', public=True)
        return result
