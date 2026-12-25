"""Lock S5 indices from sequence lengths and existing project sampling code."""
import sys
import hashlib
import json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
WS=D/"models/full_304/workspace"
sys.path[:0]=[str(WS),str(WS/"lib"),str(WS/"exps/fd_simlpe_h36m")]
from lib.datasets.fd_h36m import ACTIONS
from lib.utils.misc import find_indices_256
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[];sequences=[]
for action in ACTIONS:
    sizes=[]
    for sub in (1,2):
        p=ROOT/f"data/h3.6m/S5/{action}_{sub}.txt"
        count=0
        with p.open() as f:
            for line in f:
                values=np.fromstring(line,sep=",")
                assert len(values)==99 and np.isfinite(values).all(),p
                count+=1
        size=(count+1)//2
        sizes.append(size)
        sequences.append(dict(sequence=f"S5/{action}_{sub}",raw_frames=count,frames25hz=size,data_sha256=sha(p)))
    selected=find_indices_256(*sizes,75,input_n=50)
    for sub,indices in enumerate(selected,1):
        for occurrence,window in enumerate(indices):
            start=int(window[0])
            assert start>=0 and start+75<=sizes[sub-1]
            rows.append(dict(sample_id=len(rows),action=action,sequence=f"S5/{action}_{sub}",occurrence=occurrence,start25hz=start,history=list(range(start,start+50)),target=list(range(start+50,start+75))))
obj=dict(subject="S5",sequences=sequences,windows=rows,samples=len(rows),per_action={a:sum(r["action"]==a for r in rows) for a in ACTIONS},boundary="75 frames within one downsampled sequence; preserve duplicate draws",invalid="Fail on missing/nonfinite/wrong-width frames; no skipped samples",action_weight=1/15,time_weight=1/8,frames_zero_based=[1,3,7,9,13,17,21,24])
out=D/"protocol/s5_test_window_manifest.json"
with out.open("x",encoding="utf8") as f:json.dump(obj,f)
hashes={str(p.relative_to(WS)):sha(p) for p in WS.rglob("*.py")}
with (D/"protocol/window_and_source_hashes.json").open("x") as f:json.dump(dict(window_sha256=sha(out),source=hashes),f,indent=2)
print("Locked",len(rows),"S5 windows",sha(out))
