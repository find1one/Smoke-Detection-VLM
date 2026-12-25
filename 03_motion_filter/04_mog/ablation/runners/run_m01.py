"""Paired prefilter experiment on the frozen Smoke-Detection-VLM cohort.
Only M0 uses GaussianBlur. Nothing is sent over the network by this program.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
SCORES = Path("03_motion_filter/comparison/motion_dense/results/scores.csv")
LABELS = Path("01_dataset/annotations/gt_dense_draft.csv")
CACHE = {"Qwen": "02_model_comparison/qwen_dense/predictions.csv",
         "YOLO": "02_model_comparison/yolo_baseline/results/yolo_dense_predictions.csv"}
REGULAR = ["Fire5", "fire20", "fire22", "fire23", "fire26", "fire28", "fire29"]
LAPSE = ["Fire1", "Fire2", "Fire7", "Fire8"]
IDS = REGULAR + LAPSE
# decoded frames, positive, negative, M0 total kept, M0 positive kept, M0 negative kept, M0 positive zero-area
EXPECTED = {
 "Fire1": (1863,1574,289,113,102,11,270), "Fire2": (1183,1183,0,432,432,0,6),
 "Fire5": (299,299,0,155,155,0,0), "Fire7": (1947,1916,0,373,373,0,66),
 "Fire8": (2999,2964,31,1398,1395,3,47), "fire20": (5960,1557,4298,879,295,584,674),
 "fire22": (7706,7706,0,334,334,0,5779), "fire23": (6103,4985,1073,33,17,13,4152),
 "fire26": (851,851,0,2,2,0,740), "fire28": (6046,4936,1110,12,4,8,4901),
 "fire29": (609,609,0,104,104,0,178)
}
# One-based inclusive first smoke interval, and expected M0 first sent ID
ONSETS = {"Fire1":(290,1863,348), "Fire8":(35,2490,71), "fire20":(281,1837,311),
          "fire23":(107,504,None), "fire28":(781,5676,4201)}
PARAM = dict(history=60, varThreshold=16, detectShadows=False)
AREA = 0.0005
KERNEL = np.ones((3,3),np.uint8)
METHODS = ("M0","M1")
REF = "5b5270b642e70b71cd2e2b2ecc4b666807191443"
def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def csv_read(path):
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)

def save(path, data):
    if not data:
        return
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def pick_folder(title):
    try:
        from tkinter import Tk, filedialog
        root=Tk()
        root.withdraw()
        root.attributes("-topmost",True)
        value=filedialog.askdirectory(title=title,parent=root,mustexist=True)
        root.destroy()
    except Exception:
        value=input(title+" > ").strip().strip('"')
    check(value,"未选择文件夹 / no folder selected.")
    return Path(value).expanduser().resolve()

def find_repo(hint):
    bases=[Path(hint).resolve()] if hint else [Path.cwd(),HERE,*HERE.parents[:4]]
    for base in bases:
        if (base/SCORES).is_file():
            return base
    if not hint:
        bases=[pick_folder("1/2  请选择解压后的 Smoke-Detection-VLM 仓库根目录（包含 03_motion_filter）")]
    base=bases[0]
    matches=[q for q in [base,*base.glob("*")] if q.is_dir() and (q/SCORES).is_file()]
    check(len(matches)==1,"找不到唯一的 "+str(SCORES)+" 。请先解压 GitHub 仓库，选择包含 03_motion_filter 的目录。")
    return matches[0]

def video_files(base):
    wanted={v.lower():v for v in IDS}
    def collect(seq):
        found=defaultdict(list)
        for p in seq:
            if p.suffix.lower() in (".mp4",".avi") and p.stem.lower() in wanted and p.is_file():
                found[wanted[p.stem.lower()]].append(p)
        return found
    found=collect(base.iterdir())
    if len(found)<len(IDS):
        found=collect(base.rglob("*"))
    bad=[f"{v} ({len(found[v])} files)" for v in IDS if len(found[v])!=1]
    check(not bad,"原视频缺失或有重复，请选择只含一套原视频的文件夹。"+", ".join(bad))
    return {v:found[v][0] for v in IDS}

def load_truth(repo):
    records={v:{} for v in IDS}
    for r in csv_read(repo/SCORES):
        v=r["video_id"]
        i=int(r["frame_idx"])
        gt=r["smoke_gt"]
        check(v in records and i not in records[v] and gt in ("1","0","U"),f"Bad score row {v} {i}")
        check(int(r["first"])==int(i==0) and r["mog2_keep"] in ("0","1"),f"Bad flags {v} {i}")
        px=int(float(r["mog2_px"])) if r.get("mog2_px","") else None
        records[v][i]=(gt,int(r["mog2_keep"]),px,float(r["fps"]))
    for v,d in records.items():
        n,pos,neg,kept,tp,fp,_=EXPECTED[v]
        check(set(d)==set(range(n)),f"Frame keys mismatch {v}, expected {n}, found {len(d)}")
        rr=[d[i] for i in range(n)]
        observed=(sum(x[0]=="1" for x in rr),sum(x[0]=="0" for x in rr),sum(x[1] for x in rr),
                  sum(x[1] for x in rr if x[0]=="1"),sum(x[1] for x in rr if x[0]=="0"))
        check(observed==(pos,neg,kept,tp,fp),f"Unexpected archived counts {v}: {observed} (expected revision {REF[:7]})")
        check(rr[0][3]>0 and len({x[3] for x in rr})==1,f"Invalid FPS {v}")
        if v in ONSETS:
            a,b,_=ONSETS[v]
            check(rr[0][0]=="0" and all(x[0]!="1" for x in rr[:a-1]) and all(x[0]=="1" for x in rr[a-1:b])
                  and (b==n or rr[b][0]!="1"),f"Unexpected first smoke interval {v}")
        records[v]=rr
    if (repo/LABELS).exists():
        seen=set()
        for r in csv_read(repo/LABELS):
            k=(r["video_id"],int(r["frame_idx"]))
            check(k not in seen and k[1]>=0 and records[k[0]][k[1]][0]==r["smoke"],f"Label mismatch {k}")
            seen.add(k)
        check(len(seen)==sum(map(len,records.values())),"Ground truth table incomplete")
    return records

def cached_predictions(repo,truth):
    result,notes={},{}
    target={(v,i) for v,arr in truth.items() for i in range(len(arr))}
    for name,relative in CACHE.items():
        path=repo/relative
        if not path.is_file():
            notes[name]="missing, skipped"
            continue
        try:
            pred={}
            for r in csv_read(path):
                if name=="Qwen":
                    k=(r["video"],int(r["frame"])-1)
                    check(r["pred_smoke"] in ("0","1"),"invalid Qwen output")
                    yes=int(r["pred_smoke"])
                else:
                    k=(r["video_id"],int(r["frame_idx"]))
                    conf=float(r["smoke_max_conf"])
                    check(math.isfinite(conf),"invalid confidence")
                    yes=int(conf>=0.25)
                check(k not in pred and r.get("status","ok")=="ok","bad status or duplicate")
                pred[k]=yes
            check(target==pred.keys(),"frame key mismatch")
            tp=sum(y for (v,i),y in pred.items() if truth[v][i][0]=="1")
            fp=sum(y for (v,i),y in pred.items() if truth[v][i][0]=="0")
            check((tp,fp)=={"Qwen":(27695,1624),"YOLO":(20176,258)}[name],"full-frame TP/FP differ")
            result[name]=pred
            notes[name]="verified, fixed full-frame predictions only"
        except Exception as e:
            notes[name]="skipped: "+type(e).__name__+" (invalid or incompatible archive)"
    return result,notes

def open_video(path):
    cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    if not cap.isOpened():
        cap.release()
        cap=cv.VideoCapture(str(path),cv.CAP_FFMPEG)
    check(cap.isOpened(),"视频无法解码，请检查文件，必要时将视频放到纯英文路径。"+path.name)
    return cap

def evaluate_one(gray,model,blur,first):
    image=cv.GaussianBlur(gray,(5,5),0) if blur else gray
    raw=model.apply(image,learningRate=-1)
    clean=cv.morphologyEx(raw,cv.MORPH_OPEN,KERNEL)
    before=cv.countNonZero(raw)
    after=cv.countNonZero(clean)
    peak=0
    if after and not first:
        _,_,stats,_=cv.connectedComponentsWithStatsWithAlgorithm(clean,8,cv.CV_32S,cv.CCL_GRANA)
        peak=int(stats[1:,cv.CC_STAT_AREA].max())
    keep=int(first or peak/gray.size>=AREA)
    reason=("first" if first else "sent" if keep else "no_raw" if not before else
            "removed_open" if not after else "small_peak")
    return dict(raw_px=before,clean_px=after,peak_px=peak,keep=keep,reason=reason),raw,clean

def diagnostic(path,frame,masks):
    # Native pixels are preserved. Rows M0/M1, columns input, raw foreground, opened foreground.
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    top=np.hstack([cv.GaussianBlur(gray,(5,5),0),*masks[0]])
    bot=np.hstack([gray,*masks[1]])
    ok,buf=cv.imencode(".png",np.vstack([top,bot]))
    check(ok,"PNG write error")
    with path.open("xb") as f:
        f.write(buf.tobytes())

def paired(v,video,ref,cases):
    started=time.perf_counter()
    cap=open_video(video)
    actual_fps=cap.get(cv.CAP_PROP_FPS)
    models=[cv.createBackgroundSubtractorMOG2(**PARAM) for _ in METHODS]
    output=[]
    saved=set()
    try:
        for i,(gt,base,base_px,fps) in enumerate(ref):
            ok,frame=cap.read()
            check(ok,f"{v} failed to decode frame {i+1} / {len(ref)}")
            gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
            h,w=gray.shape
            if not i:
                shape=gray.shape
            check(shape==gray.shape,f"{v} resolution changed")
            row=dict(video_id=v,frame_idx=i,frame_id=i+1,fps=fps,smoke_gt=gt,first=int(i==0),
                     width=w,height=h,baseline_keep=base,baseline_peak_px=base_px)
            masks=[]
            for m,model in zip(METHODS,models):
                val,raw,clean=evaluate_one(gray,model,m=="M0",i==0)
                row.update({m+"_"+k:x for k,x in val.items()})
                masks.append((raw,clean))
            row["changed_decision"]=int(base!=row["M0_keep"])
            row["changed_peak"]=int(base_px!=row["M0_peak_px"]) if base_px is not None and i else ""
            output.append(row)
            if v in ("fire20","fire23","fire28"):
                tags=[]
                if i+1==ONSETS[v][0]:tags.append("onset")
                if i and gt=="1" and not row["M0_keep"]:tags.append("M0_skip")
                if i and gt=="0" and (row["M1_keep"] or row["M0_keep"]):tags.append("clear_sent")
                if i and gt=="1" and row["M0_keep"]!=row["M1_keep"]:tags.append("smoke_diff")
                tags=[a for a in tags if a not in saved]
                if tags:
                    diagnostic(cases/(f"{v}_{i+1}_"+"_".join(tags)+".png"),frame,masks)
                    saved.update(tags)
            if v=="fire23" and i==149:
                diff=sum(x["changed_decision"] for x in output)
                print(f"[check] fire23 first 150: changed decisions = {diff} (expected 0)",flush=True)
            if (i+1)%1500==0:
                print(f"  {v}  {i+1}/{len(ref)}",flush=True)
        check(not cap.read()[0],f"Unexpected extra frames in {v}. Check the source video.")
    finally:
        cap.release()
    delta=sum(x["changed_decision"] for x in output)
    px=sum(x["changed_peak"] or 0 for x in output)
    s=dict(video_id=v,frames=len(output),width=w,height=h,archive_fps=fps,video_fps=round(actual_fps,6),
           changed_decisions=delta,compared_peaks=sum(r["changed_peak"]!="" for r in output),
           changed_peaks=px,paired_wall_s=round(time.perf_counter()-started,3))
    print(f"[done] {v}: {len(output)} frames, M0 changed decisions={delta}, changed peaks={px}",flush=True)
    return output,s

def ratio(n,d):
    return round(100*n/d,6) if d else ""

def summary(group,rr,m,pred=None):
    keep=m+"_keep"
    counts=Counter((r["smoke_gt"],r[keep]) for r in rr)
    tp,fn=counts["1",1],counts["1",0]
    fp,tn=counts["0",1],counts["0",0]
    uk=counts["U",1]
    sent=tp+fp+uk
    s=dict(group=group,method=m,frames=len(rr),positive=tp+fn,negative=tn+fp,
           unknown=uk+counts["U",0],sent=sent,sent_unknown=uk,keep_pct=ratio(sent,len(rr)),
           positive_pct=ratio(tp,tp+fn),negative_pct=ratio(fp,fp+tn))
    if pred is not None:
        a=sum(pred[r["video_id"],r["frame_idx"]] for r in rr if r[keep] and r["smoke_gt"]=="1")
        b=sum(pred[r["video_id"],r["frame_idx"]] for r in rr if r[keep] and r["smoke_gt"]=="0")
        s.update(skipped_smoke=fn,sent_smoke_missed=tp-a)
        tp,fp,fn,tn=a,b,fn+tp-a,tn+fp-b
    s.update(TP=tp,FP=fp,TN=tn,FN=fn,precision_pct=ratio(tp,tp+fp),recall_pct=ratio(tp,tp+fn),
             FPR_pct=ratio(fp,fp+tn),F1_pct=ratio(2*tp,2*tp+fp+fn))
    if pred is None:
        why=Counter(r[m+"_reason"] for r in rr if r["smoke_gt"]=="1" and not r[keep])
        s.update(pos_no_raw=why["no_raw"],pos_removed_open=why["removed_open"],
                 pos_small_peak=why["small_peak"],positive_zero_area=why["no_raw"]+why["removed_open"])
        check(sum(why.values())==fn,"stage accounting error")
    return s

def transitions(group,rr):
    counter=Counter((r["smoke_gt"],r["M0_keep"],r["M1_keep"]) for r in rr)
    return [dict(group=group,gt=g,both_sent=counter[g,1,1],both_skipped=counter[g,0,0],
                 added_M1=counter[g,0,1],lost_M1=counter[g,1,0],
                 net_M1_minus_M0=counter[g,0,1]-counter[g,1,0]) for g in ("1","0","U")]

def events(data,preds):
    result=[]
    for v,(a,b,expected_hit) in ONSETS.items():
        part=data[v][a-1:b]
        fps=part[0]["fps"]
        for m in METHODS:
            sent=[r for r in part if r[m+"_keep"]]
            hit=sent[0]["frame_id"] if sent else None
            d=dict(video_id=v,method=m,first_id=a,end_id=b,fps=fps,first_sent_id=hit or "",
                   missed_interval=int(not sent),delay_frames=hit-a if hit else "",
                   delay_play_s=round((hit-a)/fps,6) if hit else "",
                   first_second_sent=sum(r[m+"_keep"] for r in part[:round(fps)]),
                   first_5s_sent=sum(r[m+"_keep"] for r in part[:round(5*fps)]),
                   baseline_first_match=int(hit==expected_hit) if m=="M0" else "")
            for name,p in preds.items():
                first=next((r["frame_id"] for r in sent if p[v,r["frame_idx"]]),None)
                d[name+"_first_tp_delay_frames"]=first-a if first else ""
                d[name+"_missed_interval"]=int(first is None)
            result.append(d)
    return result

def report(data,checks,output,preds,meta):
    all_rows=[r for v in IDS for r in data[v]]
    groups={"all":all_rows,"other7":[r for v in REGULAR for r in data[v]],
            "lapse4":[r for v in LAPSE for r in data[v]],"exclude_first":[r for r in all_rows if not r["first"]]}
    groups.update(data)
    ss=[summary(g,rr,m) for g,rr in groups.items() for m in METHODS]
    ev=events(data,preds)
    replay=[dict(model=name,**summary(g,rr,m,p)) for name,p in preds.items() for g,rr in groups.items() for m in METHODS]
    changes=[x for g,rr in groups.items() for x in transitions(g,rr)]
    save(output/"summary.csv",ss[:8])
    save(output/"per_video.csv",ss[8:])
    save(output/"events.csv",ev)
    save(output/"paired_changes.csv",changes)
    save(output/"frames.csv",all_rows)
    save(output/"cached_replay.csv",replay)
    save(output/"baseline_check.csv",checks)
    save(output/"mismatches.csv",[r for r in all_rows if r["changed_decision"] or r["changed_peak"]])
    diffs=sum(c["changed_decisions"] for c in checks)
    peaks=sum(c["changed_peaks"] for c in checks)
    n_compare=sum(c["compared_peaks"] for c in checks)
    bad_fps=[c["video_id"] for c in checks if abs(c["archive_fps"]-c["video_fps"])>0.02]
    bad_counts=[s["group"] for s in ss[8:] if s["method"]=="M0" and
                tuple(s[k] for k in ("frames","positive","negative","sent","TP","FP","positive_zero_area"))!=EXPECTED[s["group"]]]
    status="REVIEW" if diffs or peaks or bad_counts or bad_fps or any(r["baseline_first_match"]==0 for r in ev) else "PASS"
    meta.update(baseline_status=status,changed_decisions=diffs,changed_peaks=peaks,
                compared_peaks=n_compare,count_mismatches=bad_counts,fps_mismatches=bad_fps,
                fire23_first150_changed=sum(r["changed_decision"] for r in data["fire23"][:150]))
    (output/"run.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
    text=[f"Baseline {status} | M0 changed decisions {diffs} | peak differences {peaks}/{n_compare}",
          "cohort   arm  total%   smoke%   clear%    TP     FP     TN     FN     no_raw / open / small"]
    for s in ss[:8]:
        text.append("{group:9} {method}  {keep_pct:6.2f}   {positive_pct:6.2f}   {negative_pct:6.2f}  {TP:5}  {FP:5}  {TN:5}  {FN:5}   {pos_no_raw} / {pos_removed_open} / {pos_small_peak}".format(**s))
    text.append("First smoke interval | delay frames from onset (MISS = no frame sent in this run)")
    for r in ev:
        text.append(f"{r['video_id']:7} {r['method']}  "+("MISS" if r["missed_interval"] else str(r["delay_frames"])))
    text.append("Cache replay: "+json.dumps(meta["cache_notes"]))
    if status=="REVIEW":
        text.append("M0 differs from the archive. Keep diagnostics, review before comparing.")
    (output/"quick.txt").write_text("\n".join(text)+"\n",encoding="utf-8")
    print("\n"+"\n".join(text),flush=True)
    return status

def main():
    parser=argparse.ArgumentParser(description="Paired MOG2 ablation (Gaussian 5x5 vs off).")
    parser.add_argument("--repo",help="Local Smoke-Detection-VLM root")
    parser.add_argument("--videos",help="Local FirstSelectedvideos directory")
    parser.add_argument("--workers",type=int,default=min(4,os.cpu_count() or 1))
    parser.add_argument("--out",help="Parent of timestamped result folder")
    args=parser.parse_args()
    check(1<=args.workers<=11,"--workers must be 1..11")
    print("OpenCV",cv.__version__,"NumPy",np.__version__,flush=True)
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    repo=find_repo(args.repo)
    print("Loading archived frame decisions...",flush=True)
    truth=load_truth(repo)
    folder=Path(args.videos).resolve() if args.videos else pick_folder("2/2  请选择原视频目录 FirstSelectedvideos（可含 14 段）")
    paths=video_files(folder)
    parent=Path(args.out).resolve() if args.out else HERE/"results"
    out=parent/datetime.now().strftime("M01_%Y%m%d_%H%M%S_%f")
    cases=out/"cases"
    cases.mkdir(parents=True,exist_ok=False)
    print("Output:",out,flush=True)
    start=time.perf_counter()
    preds,notes=cached_predictions(repo,truth)
    data,checks={},{}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures={v:executor.submit(paired,v,paths[v],truth[v],cases) for v in ["fire23","fire28","fire20",*[i for i in IDS if i not in ("fire23","fire28","fire20")]]}
        ids={f:v for v,f in futures.items()}
        for f in as_completed(ids):
            try:
                data[ids[f]],checks[ids[f]]=f.result()
            except Exception:
                for q in ids:q.cancel()
                raise
    meta=dict(reference_revision=REF,script_sha256=digest(Path(__file__)),scores_sha256=digest(repo/SCORES),
              python=sys.version.split()[0],platform=sys.platform,cv=cv.__version__,numpy=np.__version__,
              M0="BGR2GRAY, Gaussian 5x5 sigma=0",M1="BGR2GRAY, no Gaussian",
              params=PARAM,learningRate=-1,opening="3x3 ones",area_ratio=AREA,
              first="learn and force keep; peak_px placeholder 0; excluded from miss attribution",
              threads_per_video=1,workers=args.workers,cache_notes=notes,
              paired_elapsed_s=round(time.perf_counter()-start,3),
              timer_scope="cache reading plus paired video processing, excluding final reports; no model inference",
              stage_rule="positive misses: no_raw, removed_open, small_peak are mutually exclusive",
              unit="percent (0..100); event frames one-based, frame_idx zero-based; delays in playback time")
    status=report(data,[checks[v] for v in IDS],out,preds,meta)
    dest=out/"M01_return.zip"
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in (".csv",".json",".txt"):
                z.write(p,p.name)
    with zipfile.ZipFile(dest) as z:
        check(z.testzip() is None,"ZIP validation failed")
    print("\nReturn this ZIP:",dest,flush=True)
    if os.name=="nt" and not args.videos:
        try:os.startfile(str(out))
        except OSError:pass
    return 0 if status=="PASS" else 2

if __name__=="__main__":
    sys.exit(main())
