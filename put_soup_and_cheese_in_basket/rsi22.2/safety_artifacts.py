from state_layout import result_path
"""Storage helpers; initialized episodes and initialization failures share one result."""
from pathlib import Path
import json

def write_result(directory, record):
    directory=Path(directory)
    target=directory/'safety_result.json'
    temporary=directory/'safety_result.json.tmp'
    temporary.write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(target)

def read_initialization(directory):
    directory=Path(directory)
    receipt_path=result_path(directory)
    result=json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    if result.get('valid_episode') is False:
        raise ValueError('Invalid initialization: episode must not enter policy statistics')
    embedded=result.get('initialization')
    legacy_path=directory/'initialization.json'
    legacy=json.loads(legacy_path.read_text()) if legacy_path.exists() else None
    if embedded is not None and legacy is not None and embedded!=legacy:
        raise ValueError('Conflicting initialization receipts')
    value=embedded if embedded is not None else legacy
    if not isinstance(value,dict):
        raise ValueError('Missing initialization receipt')
    return value

def consolidate_legacy(directory):
    directory=Path(directory)
    legacy=directory/'initialization.json'
    if not legacy.exists():return False
    result=json.loads((directory/'safety_result.json').read_text())
    provenance=read_initialization(directory)
    result['initialization']=provenance
    result.setdefault('valid_episode',True)
    result.setdefault('evaluation_status','completed')
    result['record_format_version']='safety-result-with-initialization-v1'
    write_result(directory,result)
    assert read_initialization(directory)==provenance
    legacy.unlink()
    return True
