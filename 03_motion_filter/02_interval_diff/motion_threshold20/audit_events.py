"""Frame distribution and offline YOLO decisions, not actual device alarm logs."""
from pathlib import Path
import csv
from itertools import groupby
from collections import Counter,defaultdict

root=Path(__file__).resolve().parent
def read(path):
    with (root/path).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))

def save(name,rows):
    with (root/name).open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.DictWriter(stream,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

videos=defaultdict(list)
for r in read("scores.csv"):
    videos[r["video_id"]].append(r)
pred={(r["video_id"],int(r["frame_idx"])+1):float(r["smoke_max_conf"] or 0)>=.25
      for r in read("../yolo_baseline/results/yolo_dense_predictions.csv")}
assert len(pred)==35566 and sum(pred[v,int(r["frame_id"])] and r["smoke_gt"]=="0"
                               for v,seq in videos.items() for r in seq)==258
summary,runs,events=[],[],[]
for v,seq in videos.items():
    labels=[r["smoke_gt"] for r in seq]
    if "0" not in labels:
        continue
    assert labels[0]=="0"
    start=labels.index("1")
    end=next((j for j in range(start,len(seq)) if labels[j]!="1"),len(seq))
    for field,area in [("all",0),("max3_10",71),("sum5_10",64),("sum5_12",28),("sum5_10",19)]:
        key=dict(group=seq[0]["group"],video_id=v,method=field,area_percent=area/1000)
        kept=[j for j,r in enumerate(seq) if j==0 or not area or int(r[field])*100000>=int(r["pixels"])*area]
        neg=[j for j in kept if labels[j]=="0"]
        refs=Counter(labels[int(seq[j]["reference"])-1] if j else "first" for j in neg)
        intervals=[]
        for _,segment in groupby(enumerate(neg),lambda x:x[1]-x[0]):
            ids=[j for i,j in segment]
            intervals.append(dict(**key,first=ids[0]+1,last=ids[-1]+1,frames=len(ids)))
        runs.extend(intervals)
        summary.append(dict(**key,negative=labels.count("0"),sent=len(neg),fraction=len(neg)/labels.count("0"),
                            first=refs["first"],ref_positive=refs["1"],ref_negative=refs["0"],ref_unknown=refs["U"],
                            full20=sum(int(seq[j]["full_history"]) for j in neg),runs=len(intervals),
                            longest=max(x["frames"] for x in intervals),
                            yolo_false_frames=sum(pred[v,j+1] for j in neg),
                            yolo_false_before=sum(pred[v,j+1] for j in neg if j<start)))
        hits=[j for j in kept if start<=j<end]
        positives=[j for j in hits if pred[v,j+1]]
        events.append(dict(**key,first_positive=start+1,last_positive=end,
                           first_sent=hits[0]+1 if hits else "",send_delay=hits[0]-start if hits else "",
                           first_yolo_tp=positives[0]+1 if positives else "",
                           yolo_delay=positives[0]-start if positives else "",no_yolo_tp=int(not positives)))
for ref in read("compare.csv"):
    if ref["group"] not in ("lapse4","other7"):
        continue
    subset=[x for x in summary if x["group"]==ref["group"] and x["method"]==ref["method"]+"_"+ref["gray"]
            and x["area_percent"]==float(ref["area_percent"])]
    if subset:
        assert sum(x["sent"] for x in subset)==int(ref["FP"])
save("negative_distribution.csv",summary)
save("negative_runs.csv",runs)
save("first_event_yolo.csv",events)
