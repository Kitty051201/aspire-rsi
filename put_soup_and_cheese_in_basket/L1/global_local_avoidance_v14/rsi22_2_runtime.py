"""RSI22.2-only public-observation collision scene for existing full-arm cuRobo planning."""
import numpy as np
import json
from dataclasses import replace
from collections.abc import Mapping
from cap_harness.api import CapApi
from cap_harness.registry import ToolRegistry
from cap_harness.contracts import PlanningScene, PointCloud, MotionStrategy, Pose
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from cap_harness.errors import ErrorCode
from held_geometry import StaticEE, HeldEnvelope


def normalize_planning_failure(result):
    if result.ok:return result
    if not isinstance(result.error.details,Mapping):return result
    details=dict(result.error.details)
    try:parsed=json.loads(details.get('response','{}')).get('detail',{})
    except (ValueError,TypeError,AttributeError):return result
    if isinstance(parsed,dict) and parsed.get('failure_kind'):
        details['failure_kind']=parsed['failure_kind']
        return replace(result,error=replace(result.error,details=details))
    return result


class FullArmApi(CapApi):
    def _holding_tracker(self):
        from holding_flow import HoldingFlow
        if not hasattr(self,'_holding_flow'):self._holding_flow=HoldingFlow()
        return self._holding_flow

    def select_object_track(self, camera_name, segmentation, label):
        observation=self.get_observation()
        return self._holding_tracker().select(observation,camera_name,segmentation,label)

    def anchor_holding_track(self):
        return self._holding_tracker().anchor(self.get_observation())

    def holding_track_evidence(self, minimum_rise):
        return self._holding_tracker().evidence(self.get_observation(),minimum_rise)

    def step(self, action):
        result=super().step(action)
        self._holding_flow_steps=getattr(self,'_holding_flow_steps',0)+1
        if getattr(self,'_holding_flow',None) is not None and self._holding_flow_steps%4==0:
            self._holding_flow.advance(self.get_observation())
        return result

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
        from ball_perception import forecast_boxes
        boxes,forecast_details=forecast_boxes(getattr(self,'_ball_visual_history',[]),box,tick,horizon)
        centers=np.asarray(forecast_details['forecast_centers'])
        half=np.diff(box,axis=1).ravel()/2
        predicted=np.column_stack((centers[-1]-half,centers[-1]+half))
        displacement=centers[-1]-centers[0]
        uncertainty=np.asarray(forecast_details['sample_padding_m'][-1])-forecast_details['base_padding_m']
        estimated=forecast_details['fit_observations']>=2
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
                'observed_box':box.tolist(),'predicted_box':predicted.tolist(),
                'displacement_per_control':forecast_details['velocity_m_per_control'],'velocity_estimated':estimated,
                'forecast_steps':horizon,'padding_m':.020,'uncertainty_m':uncertainty.tolist(),
                'scene_points':len(points),'motion_model':forecast_details['model'],'forecast_details':forecast_details,
                'planning_boxes':[x.tolist() for x in boxes],'planning_box':None,
                'official_motion_parameters_used':False,'measurement':item.get('measurement',True),'source_observation_step':item.get('source_observation_step',tick)}

    def _planning_scene_request(self, arm, *, target_point_cloud=None):
        scene = getattr(self, '_protected_scene', None)
        if scene is None:
            raise ValueError('Configure public protected-object geometry first')
        return scene

    def _planning_scene(self, *, target_point_cloud=None):
        return self._planning_scene_request('primary')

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

    def _local_plan_motion(self, goal, start_joints=None, *, arm='primary', strategy=None, target_point_cloud=None):
        result = super().plan_motion(goal, start_joints, arm=arm,
            strategy=MotionStrategy(pose_planner='curobo-integrated', trajectory_planner='curobo', time_dilation_factor=.5),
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
        return normalize_planning_failure(result)

    def plan_motion(self, goal, start_joints=None, *, arm='primary', strategy=None, target_point_cloud=None):
        state=self.get_robot_state()
        start=np.asarray(state.joint_positions[arm] if start_joints is None else start_joints)
        key=tuple(np.round(np.r_[goal.position,goal.quaternion_wxyz],6))
        route=getattr(self,'_global_route',None)
        if route is None or getattr(self,'_global_key',None)!=key:
            live_scene=self._protected_scene
            self._protected_scene=SimpleNamespace(frame=state.base_frame,voxel_size_m=.008,
                point_cloud=SimpleNamespace(points=np.empty((0,3))))
            try:
                nominal=CapApi.plan_motion(self,goal,start.tolist(),arm=arm,
                    strategy=MotionStrategy(pose_planner='curobo-integrated',time_dilation_factor=.5),target_point_cloud=None)
            finally:self._protected_scene=live_scene
            if not nominal.ok:return normalize_planning_failure(nominal)
            self._global_route=np.asarray(nominal.trajectory.joint_positions)
            self._global_key=key;self._global_cursor=0;self._local_failures=0
            route=self._global_route
        cursor=self._global_cursor
        nearest=cursor+int(np.argmin(np.linalg.norm(route[cursor:]-start,axis=1)))
        self._global_cursor=nearest
        # Use the actual joint configurations on the nominal route as local
        # targets. FK is used for display only; no second IK solve is introduced.
        predictor=getattr(self,'_global_fk',None)
        if predictor is None:predictor=StaticEE(self._adapter);self._global_fk=predictor
        predictor.calibrate(state.joint_positions[arm],state.end_effector_poses[arm])
        indices=[]
        for lookahead in (.12,.24,.06):
            index=nearest;length=0.
            while index<len(route)-1 and length<lookahead:
                length+=float(np.max(np.abs(route[index+1]-route[index])))
                index+=1
            if index not in indices:indices.append(index)
        self._local_attempts=[]
        for index in indices:
            self._local_target=predictor.pose(route[index])[:3,3].tolist()
            result=self._local_plan_motion(route[index].tolist(),start.tolist(),arm=arm)
            self._local_attempts.append({'route_index':index,'target_joints':route[index].tolist(),
                'ok':result.ok,'error':None if result.ok else str(result.error)})
            if result.ok:break
        if not result.ok:
            self._local_failures+=1
            if self._local_failures>=3:self._global_route=None
        else:self._local_failures=0
        return result

    def check_grasp_approach(self, pre_goal, grasp_goal):
        """Robot-only route feasibility from live joints through observed grasp poses.

        This is candidate ranking. Live obstacle checks still run before every
        executed short segment using the unchanged protected RGB-D scene.
        """
        state=self.get_robot_state()
        seed=list(state.joint_positions['primary'])
        live=self._protected_scene
        records=[]
        self._protected_scene=SimpleNamespace(frame=state.base_frame,voxel_size_m=.008,
            point_cloud=SimpleNamespace(points=np.empty((0,3))))
        try:
            for stage,goal in [('pregrasp',pre_goal),('descent',grasp_goal)]:
                result=None
                for retry in range(2):
                    result=normalize_planning_failure(CapApi.plan_motion(self,goal,seed,arm='primary',
                        strategy=MotionStrategy(pose_planner='curobo-integrated',time_dilation_factor=.5),target_point_cloud=None))
                    if result.ok:break
                records.append({'stage':stage,'ok':result.ok,'error':None if result.ok else str(result.error)})
                if not result.ok:return {'ok':False,'stage':stage,'checks':records,'basis':'robot_self_model_and_RGBD_goal'}
                seed=np.asarray(result.trajectory.joint_positions[-1]).tolist()
            return {'ok':True,'checks':records,'basis':'robot_self_model_and_RGBD_goal'}
        finally:self._protected_scene=live

    def register_tools(self, registry):
        assert not registry.all_specs(), "Expected an empty episode registry"
        registry = ToolRegistry(shared_public_names=registry.shared_public_names | {"configure_protected_obstacles", "configure_held_object", "predict_held_motion", "observe_billiard_balls", "select_object_track", "anchor_holding_track", "holding_track_evidence", "check_grasp_approach"},
                                public_extension_allowlist=registry.public_extension_allowlist)
        result = super().register_tools(registry)
        result.register(self.configure_protected_obstacles, name='configure_protected_obstacles',
                        layer='shared_atomic', capability='planning', public=True)
        for name in ['configure_held_object', 'predict_held_motion', 'observe_billiard_balls', 'select_object_track', 'anchor_holding_track', 'holding_track_evidence', 'check_grasp_approach']:
            result.register(getattr(self,name), name=name,
                            layer='shared_atomic', capability='planning', public=True)
        return result
