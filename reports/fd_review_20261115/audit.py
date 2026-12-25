import os,json,hashlib,csv
from pathlib import Path
ROOT=Path.cwd();OUT=ROOT/"reports/fd_review_20261115"
rows=[];errors=[];texts={};runs=[]
for folder,dirs,files in os.walk(ROOT,followlinks=False):
    dirs[:]=[d for d in dirs if not (Path(folder)/d).is_symlink() and d!=".git"]
    for name in files:
        p=Path(folder)/name
        try:
            st=p.stat();rel=p.relative_to(ROOT).as_posix()
            row=dict(path=rel,size=st.st_size,type=p.suffix,sha256="",review="metadata")
            if p.suffix.lower() in (".md",".py",".json",".jsonl",".csv",".log",".txt",".yaml",".diff") and not rel.startswith(("data/",".runtime_fd/",".vs/","reports/")):
                raw=p.read_bytes();row["sha256"]=hashlib.sha256(raw).hexdigest()
                row["review"]="text_indexed"
                if p.suffix==".md":texts.setdefault(row["sha256"],(rel,raw.decode("utf-8-sig",errors="replace")))
                if name=="best.json":
                    b=json.loads(raw.decode("utf-8-sig"));cfg=p.parent/"config.json"
                    if "validation_mean_mm" in b:
                        c=json.loads(cfg.read_text(encoding="utf-8-sig")) if cfg.exists() else {}
                        runs.append(dict(path=rel,mode=c.get("mode"),seed=c.get("seed"),best_step=b["iteration"],s11=b["validation_mean_mm"],config=c))
            rows.append(row)
        except Exception as e:errors.append(dict(path=str(p),error=str(e)))
with (OUT/"文件审计索引.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/"去重文档汇编.txt").write_text(chr(10).join("FILE "+p+chr(10)+t for p,t in texts.values()),encoding="utf8")
(OUT/"检查点配置索引.json").write_text(json.dumps(runs,ensure_ascii=False,indent=2),encoding="utf8")
(OUT/"扫描统计.json").write_text(json.dumps(dict(files=len(rows),text_indexed=sum(r["review"]=="text_indexed" for r in rows),unique_md=len(texts),best_records=len(runs),errors=errors),ensure_ascii=False,indent=2),encoding="utf8")
print("files",len(rows),"unique_md",len(texts),"best",len(runs),"errors",len(errors))
for r in runs:
    if "/trials/" in r["path"] and "/source/" not in r["path"]:print(r["path"],r["mode"],r["s11"])
