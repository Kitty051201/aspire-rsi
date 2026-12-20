import logging
_orig=logging.FileHandler
logging.FileHandler=lambda path,*a,**k: logging.NullHandler() if str(path).endswith("robosuite.log") else _orig(path,*a,**k)
from safety_bridge import SafetyRegistry,ScoredEnvironment,evaluate_all_constraints
task=SafetyRegistry().resolve("obstacle_avoidance_L0:0")
logging.FileHandler=_orig
if __name__=="__main__": print(task,task.bddl_path.read_text())
