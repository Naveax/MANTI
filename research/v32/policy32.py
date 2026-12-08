"""Calibration policy: exact topology fingerprint, not reusable across arbitrary DAGs or hardware."""
import hashlib,json,pathlib
ROOT=pathlib.Path(__file__).parent
def key(nodes):return hashlib.sha256(json.dumps(nodes,separators=(',',':')).encode()).hexdigest()
def select(nodes,profiles):
    return profiles.get(key(nodes),-8)

def select_public(nodes,profiles,materialize=False):
    """Resident or materialized policy; caller must use matching calibrated hardware/build."""
    entry=profiles.get(key(nodes))
    return -8 if entry is None else entry['materialized' if materialize else 'resident']
