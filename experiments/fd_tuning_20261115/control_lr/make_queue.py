from pathlib import Path
import json
C=Path(__file__).resolve().parent;S=C.parent
src=(S/"queue.py").read_text(encoding="utf-8-sig")
src=src.replace("ROOT=S.parents[1]","ROOT=S.parents[2]")
start=src.index("OPTIONS=[");end=src.index("\ndef read",start)
src=src[:start]+'OPTIONS=[("C2x",{"control_lr_multiplier":2.}),("C4x",{"control_lr_multiplier":4.})]'+src[end:]
src=src.replace('S/"base_config.json"','S.parent/"base_config.json"')
src=src.replace('    assert "OK" in (S/"regression.err").read_text()','    assert read(S/"preflight.json")["passed"]')
src=src.replace('read(S/"diagnostics/decision.json")','read(S.parent/"diagnostics/decision.json")')
src=src.replace('sha(S/"requirements.md")','sha(S/"preregistration.md")')
src=src.replace('    for seed in (304,2026):execute(f"simlpe_{seed}","baseline",seed,35000,{})','')
src=src.replace('best(S/f"trials/simlpe_{seed}/workspace/runs/train")','best(S.parent/f"trials/simlpe_{seed}/workspace/runs/train")')
src=src.replace('"optimization_screening_complete_review_required"','"control_lr_complete_review_required"')
(C/"queue.py").write_text(src,encoding="utf8")
print("Prepared sequential queue")
