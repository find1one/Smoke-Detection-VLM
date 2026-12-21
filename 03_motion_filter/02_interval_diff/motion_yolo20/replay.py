from pathlib import Path
import pandas as pd
import numpy as np
import hashlib

here = Path(__file__).resolve().parent
src = here.parent / "motion_threshold20"
paths = [src/"scores.csv", here.parent/"yolo_baseline/results/yolo_dense_predictions.csv", src/"first_event_yolo.csv"]
x, y, old = [pd.read_csv(p,low_memory=False) for p in paths]
y["frame_id"] = y.frame_idx + 1
x = x.merge(y, on=["video_id","frame_id"], how="outer", validate="1:1", indicator=True)
assert len(x)==35566 and x._merge.eq("both").all()
configs = {"full":("all",0), "A":("max3_10",71), "B":("sum5_10",64), "C":("sum5_12",28), "D":("sum5_10",19)}
rows, events, alarms = [], [], []
for v,g in x.groupby("video_id"):
    g = g.sort_values("frame_id").reset_index(drop=True)
    n = len(g)
    assert np.array_equal(g.frame_id,np.arange(1,n+1)) and g.fps.nunique()==1
    fps = g.fps[0]
    hold = int(np.ceil(fps))
    pos, neg = g.smoke_gt.eq("1"), g.smoke_gt.eq("0")
    for c,(field,a) in configs.items():
        key = dict(group=g.group[0],config=c,video_id=v)
        sent = g.frame_id.eq(1) | (g[field]*100000 >= g.pixels*a) if a else g.frame_id.gt(0)
        hit = sent & g.smoke_max_conf.fillna(0).ge(.25)
        # A new trigger requires a full second of intervening frames without hits.
        trigger = hit & ~hit.shift(1,fill_value=False).rolling(hold,min_periods=1).max().astype(bool)
        for i in np.flatnonzero(trigger):
            alarms.append(dict(**key, frame_id=i+1, smoke_gt=g.smoke_gt[i]))
        rows.append(dict(**key,frames=n,positive=pos.sum(),negative=neg.sum(),clear_play_s=neg.sum()/fps,
                         sent=sent.sum(),sent_pos=(sent&pos).sum(),sent_neg=(sent&neg).sum(),
                         tp=(hit&pos).sum(),fp=(hit&neg).sum(),false_triggers=(trigger&neg).sum(),
                         unknown_triggers=(trigger&~(pos|neg)).sum()))
        if not neg[0]:
            continue
        start = np.flatnonzero(pos)[0]
        end = next((i for i in range(start,n) if not pos[i]),n)
        def delay(mask):
            return next(iter(np.flatnonzero(mask.iloc[start:end])),None)
        ref = old[(old.video_id==v)&(old.method==field)&(old.area_percent==a/1000)]
        assert len(ref)==1 and (delay(sent),delay(hit))==(ref.iloc[0].send_delay,ref.iloc[0].yolo_delay)
        events.append(dict(**key, fps=fps,start=start+1,end=end,send=delay(sent),first_tp=delay(hit),
                           new_alarm=delay(trigger),prior_false=(trigger&neg).iloc[:start].sum(),
                           active_before=hit.iloc[max(0,start-hold):start].any()))
per = pd.DataFrame(rows)
total = per.groupby(["group","config"]).sum(numeric_only=True).reset_index()
assert total[total.config=="full"][["tp","fp"]].sum().tolist()==[20176,258]
for df in (per,total):
    for k,num,den in [("keep_pct","sent","frames"),("positive_pct","sent_pos","positive"),
                      ("negative_pct","sent_neg","negative"),("yolo_recall_pct","tp","positive")]:
        df[k]=100*df[num]/df[den].replace(0,np.nan)
    df["false_per_clear_play_min"]=60*df.false_triggers/df.clear_play_s.replace(0,np.nan)
ev = pd.DataFrame(events)
ev["extra_tp"]=ev.first_tp-ev.video_id.map(ev[ev.config=="full"].set_index("video_id").first_tp)
assert len(ev)==25 and len(per)==55
for name,df in [("summary",total),("per_video",per),("events",ev),("alarms",pd.DataFrame(alarms))]:
    df.to_csv(here/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.6f")
(here/"inputs.txt").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.relative_to(here.parent).as_posix()+"\n" for p in paths),encoding="utf8")
print(total.round(3).to_string(index=False))
print(ev.to_string(index=False))

