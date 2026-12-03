"""Isolated service: input clouds contain protected objects only, so never carve them as robot pixels."""
from cap_harness.providers.curobo import service
service._carve_robot_points = lambda request, robot, points: points
if __name__ == '__main__':
    service.main()
