"""Offline comparisons from archived decisions and remeasured intermediate counts."""
from collections import Counter
import csv
from pathlib import Path

HERE=Path(__file__).resolve().parent
with (HERE/"stages.csv").open(encoding="utf-8") as f:
    rows=list(csv.DictReader(f))
for r in rows:
    for k in ("minimum_px","after_px","before_px","max_delta","changed_pixels"):
        r[k]=int(r[k])

def summary(tag, condition):
    counts=Counter(r["smoke_gt"] for r in rows if r["stage"]=="first" or condition(r))
    return dict(rule=tag,keep=sum(counts.values()),smoke=counts["1"],clear=counts["0"],
                uncertain=counts["U"],recall=counts["1"]/28580,fpr=counts["0"]/6801)

experiments=[
    summary("baseline",lambda r:r["after_px"]>=r["minimum_px"]),
    summary("half_area",lambda r:r["after_px"]*2>=r["minimum_px"]),
    summary("one_fifth_area",lambda r:r["after_px"]*5>=r["minimum_px"]),
    summary("any_surviving_pixel",lambda r:r["after_px"]>0),
    summary("no_opening",lambda r:r["before_px"]>=r["minimum_px"]),
    summary("all_changed_pixels_no_opening",lambda r:r["changed_pixels"]>=r["minimum_px"]),
]
counts=Counter((r["video_id"],r["smoke_gt"],r["stage"]) for r in rows)
by_video=[dict(video_id=v,smoke_gt=g,stage=s,frames=n) for (v,g,s),n in sorted(counts.items())]
for filename,records in (("comparisons.csv",experiments),("breakdown.csv",by_video)):
    with (HERE/filename).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
for label in ("1","0","U"):
    print(label,Counter(r["stage"] for r in rows if r["smoke_gt"]==label))
