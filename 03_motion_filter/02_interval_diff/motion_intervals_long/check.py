"""Cross-check the ten intervals and the two sets of metrics without re-decoding."""
from collections import Counter
from run import ROOT, ALL, base

rows=base.read_csv(ROOT/"scores.csv")
stats=base.read_csv(ROOT/"metrics.csv")
previous=base.read_csv(ROOT.parent/"motion_intervals/metrics.csv")
for r in previous:
    if r["group"]!="common_10s":
        assert r in stats, r
assert len({(r["video_id"],r["frame_id"]) for r in rows})==len(rows)==35566
for tag,batch in (("all",rows),("common_30s",[r for r in rows if int(r["frame_id"])-1>=30*float(r["fps"])])):
    for m in ALL:
        line=next(r for r in stats if r["group"]==tag and r["method"]==m)
        sent=Counter(r["smoke_gt"] for r in batch if r["frame_id"]=="1" or
                     int(r[m+"_px"])>=(int(r["pixels"])+1999)//2000)
        assert [int(line[k]) for k in ("TP","FP","unknown_keep","keep","frames")]==[
            sent["1"],sent["0"],sent["U"],sum(sent.values()),len(batch)]
for m in ("s10","s15","s20","s30"):
    selected=[r for r in rows if r["video_id"]=="Fire8" and int(r["frame_id"])>=2492]
    print(m,"backlight",sum(int(r[m+"_keep"]) for r in selected),len(selected))
print("All previous full, per-video and speed-group results matched. Recount verified.")
