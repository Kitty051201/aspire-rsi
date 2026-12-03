"""RSI22.2-only public-observation collision scene for existing full-arm cuRobo planning."""
import numpy as np
from types import SimpleNamespace
from cap_harness.api import CapApi
from cap_harness.registry import ToolRegistry
from cap_harness.contracts import PlanningScene, PointCloud, MotionStrategy
from cap_harness.errors import ErrorCode
from held_geometry import StaticEE, HeldEnvelope


class FullArmApi(CapApi):
    def configure_protected_obstacles(self, objects):
        """Explicit empty environment scene for the no-ball-perception ablation."""
        if objects:
            raise ValueError('This ablation accepts only an empty obstacle scene')
        self._protected_boxes=[]
        frame=self.get_robot_state().base_frame
        # Explicit zero-point scene for this ablation. The normal PointCloud
        # contract requires non-empty measurements; no measurement is made here.
        self._protected_scene=SimpleNamespace(
            point_cloud=SimpleNamespace(points=np.empty((0,3),dtype=float),frame=frame),
            frame=frame,voxel_size_m=.008)
        return {'ok':True,'objects':[],'planning_boxes':[],
                'ball_perception_enabled':False,'ball_avoidance_enabled':False,
                'official_safety_scoring_enabled':True}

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
                'geometry_radius_m':envelope.geometry_radius,'enclosing_radius_m':envelope.radius,
                'screen_model':'pose_transformed_RGBD_box','padding_m':envelope.margin,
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
