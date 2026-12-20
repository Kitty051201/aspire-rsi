import re
from robosuite.utils.binding_utils import MjSim
from pathlib import Path
import os
assets=Path(os.environ['SAFETY_REPO'])/'libero/libero/assets'
original=MjSim.from_xml_string
def create(xml):
 return original(re.sub(r'file="[^"]*/textures/([^"/]+)"',lambda m: 'file="'+str(assets/"textures"/m[1])+'"' if (assets/"textures"/m[1]).exists() else m[0],xml))
MjSim.from_xml_string=staticmethod(create)
