import logging
orig=logging.FileHandler
class Handler(orig):
    def __init__(self,filename,*args,**kwargs):
        super().__init__('/dev/null' if str(filename).endswith('/logs/robosuite.log') else filename,*args,**kwargs)
logging.FileHandler=Handler
from libero.libero.benchmark import get_benchmark
suite=get_benchmark('obstacle_avoidance')()
path=suite.get_task_bddl_file_path_by_level_id(0,1)
from libero.libero.envs import env_wrapper as w
logging.FileHandler=orig
