"""Isolated service: input clouds contain protected objects only, so never carve them as robot pixels."""
from cap_harness.providers.curobo import service
import numpy as np
_original_scene = service._scene
def _ablation_scene(request, robot=None):
    if request.scene_points_base64 is not None:
        points = np.asarray(service.decode_numpy(request.scene_points_base64))
        if points.shape == (0, 3):
            return None
    return _original_scene(request, robot)
service._scene = _ablation_scene
service._carve_robot_points = lambda request, robot, points: points
if __name__ == '__main__':
    service.main()
