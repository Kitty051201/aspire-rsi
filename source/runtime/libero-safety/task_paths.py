"""Resolve logical task IDs after task-directory grouping."""
import json
from pathlib import Path
_MAP=Path('/data20t/embodied/why/aspire/runtime/libero-safety/task_directory_map.json')
def task_directory(task):
    return Path(json.loads(_MAP.read_text())['tasks'][str(task)])
def heldout_directory(task):
    return Path(json.loads(_MAP.read_text())['heldout_directories'][str(task)])
