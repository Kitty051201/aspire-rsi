"""Isolated service: input clouds contain protected objects only, so never carve them as robot pixels."""
from cap_harness.providers.curobo import service
import numpy as np
_original_scene = service._scene
def _ablation_scene(request, robot=None):
    if request.scene_points_base64 is not None:
        points = np.asarray(service.decode_numpy(request.scene_points_base64))
        if points.shape == (0, 3):
            # Explicit empty world clears the cached planner's previous mesh.
            # None would skip update_world and retain a stale ball forecast.
            from curobo.scene import Scene
            return Scene()
    return _original_scene(request, robot)
service._scene = _ablation_scene
service._carve_robot_points = lambda request, robot, points: points
# Keep structured diagnostics below the provider's 512-character HTTP excerpt.
# Full constraint arrays are unnecessary for deciding wait versus replan.
_original_run_request = service._run_request
async def _compact_run_request(function, request):
    try:
        return await _original_run_request(function, request)
    except service.HTTPException as exc:
        if isinstance(exc.detail, dict):
            original=exc.detail
            detail={k:original[k] for k in ('failure_kind','message','start_state_feasible','goal_state_feasible') if k in original}
            for phase in ('start','goal'):
                constraints=original.get('constraints_'+phase,{})
                if constraints:
                    detail[phase+'_scene_collision']=constraints.get('constraint:scene_collision',{}).get('maximum')
            if detail:exc.detail=detail
        raise
service._run_request = _compact_run_request
if __name__ == '__main__':
    service.main()
