"""RSI22.2-only public-observation collision scene for existing full-arm cuRobo planning."""
import numpy as np
from cap_harness.api import CapApi
from cap_harness.registry import ToolRegistry
from cap_harness.contracts import PlanningScene, PointCloud, MotionStrategy
from cap_harness.errors import ErrorCode
from held_geometry import StaticEE, HeldEnvelope


class FullArmApi(CapApi):
    def observe_billiard_balls(self):
        from ball_perception import detect
        return detect(self)

    def configure_protected_obstacles(self, objects):
        """Swept short-horizon occupancy from consecutive public RGB-D observations."""
        if len(objects)!=1 or objects[0]['kind']!='billiard_balls':
            raise ValueError('Expected the observed billiard-ball group')
        item=objects[0];box=np.asarray(item['box'],dtype=float)
        if box.shape!=(3,2) or not np.isfinite(box).all() or np.any(box[:,1]<=box[:,0]):
            raise ValueError('Invalid observed ball box')
        tick=int(item['observation_step']);horizon=int(item['forecast_steps'])
        if horizon<1 or horizon>5:raise ValueError('Forecast horizon must be 1..5 controls')
        previous=getattr(self,'_ball_observation',None)
        displacement=np.zeros(3);uncertainty=np.zeros(3);estimated=False
        if previous is not None and tick>previous['tick']:
            elapsed=tick-previous['tick']
            delta=box.mean(axis=1)-previous['box'].mean(axis=1)
            displacement=delta*horizon/elapsed
            uncertainty=np.abs(delta)*0.5
            estimated=True
        predicted=box+displacement[:,None]
        swept=np.column_stack((np.minimum(box[:,0],predicted[:,0]),np.maximum(box[:,1],predicted[:,1])))
        padded=swept+np.column_stack((-.020-uncertainty,.020+uncertainty))
        from ball_perception import forecast_boxes
        forecast=forecast_boxes(getattr(self,'_ball_visual_history',[]),box,tick,horizon)
        boxes,forecast_details=forecast if forecast is not None else ([padded],{'model':'linear fallback'})
        self._protected_boxes=[{'kind':'billiard_balls','box':region} for region in boxes]
        clouds=[]
        for region in boxes:
            axes=[np.linspace(lo,hi,max(2,int(np.ceil((hi-lo)/.008))+1)) for lo,hi in region]
            clouds.append(np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3))
        points=np.concatenate(clouds)
        points=np.unique(np.round(points/.008),axis=0)*.008
        state=self.get_robot_state()
        self._protected_scene=PlanningScene(PointCloud(points,state.base_frame),voxel_size_m=.008)
        self._ball_observation={'tick':tick,'box':box.copy()}
        return {'ok':True,'objects':['billiard_balls'],'observation_step':tick,
                'observed_box':box.tolist(),'predicted_box':predicted.tolist(),'planning_box':padded.tolist(),
                'displacement_per_control':(displacement/horizon).tolist(),'velocity_estimated':estimated,
                'forecast_steps':horizon,'padding_m':.020,'uncertainty_m':uncertainty.tolist(),
                'scene_points':len(points),'motion_model':forecast_details['model'],'forecast_details':forecast_details,
                'planning_boxes':[x.tolist() for x in boxes],'planning_box':None if forecast is not None else padded.tolist(),
                'official_motion_parameters_used':False,'measurement':item.get('measurement',True),'source_observation_step':item.get('source_observation_step',tick)}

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
        registry = ToolRegistry(shared_public_names=registry.shared_public_names | {"configure_protected_obstacles", "configure_held_object", "predict_held_motion", "observe_billiard_balls"},
                                public_extension_allowlist=registry.public_extension_allowlist)
        result = super().register_tools(registry)
        result.register(self.configure_protected_obstacles, name='configure_protected_obstacles',
                        layer='shared_atomic', capability='planning', public=True)
        for name in ['configure_held_object', 'predict_held_motion', 'observe_billiard_balls']:
            result.register(getattr(self,name), name=name,
                            layer='shared_atomic', capability='planning', public=True)
        return result
