import logging
_orig=logging.FileHandler
class Log(_orig):
 def __init__(self,filename,*a,**kw):
  super().__init__('/dev/null' if str(filename).endswith('/logs/robosuite.log') else filename,*a,**kw)
logging.FileHandler=Log
from safety_bridge import SafetyRegistry
registry=SafetyRegistry()
meta=registry.resolve('obstacle_avoidance_L0:3')
logging.FileHandler=_orig
if __name__=='__main__': print(meta.bddl_path.read_text())
