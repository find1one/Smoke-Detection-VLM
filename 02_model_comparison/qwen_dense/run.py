import csv, json, os, sys, sqlite3, io
from collections import Counter
from pathlib import Path
from time import perf_counter as clock

out = Path(__file__).resolve().parent
import msvcrt
lock = (out/"run.lock").open("a+b")
msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
root = Path(os.environ["SMOKE_DATA_ROOT"]).resolve()
os.chdir(root)
base = root / "Qwen3-VL_fire_baseline_all14.2/Qwen3-VL_fire_baseline_all14/qwen_fire_baseline"
sys.path.insert(0, str(base / "visible_v1_qwen/prompt_independent_last_frame"))
sys.path.append(str(out.parent/"yolo_baseline/.venv/Lib/site-packages"))
import cv2
sys.path.pop()
import rerun_qwen as h

def read(path):
    return json.loads(path.read_text("utf8"))

cfg = read(base / "visible_v1_qwen/prompt_ablation/v2-A/run_config.json")
meta = read(base / "union14_full/run_config.json")["video_metadata"]
h.benchmark.PROMPT = cfg["prompt"]
with (out.parent / "dense_labeling/gt_dense_draft.csv").open(encoding="utf-8-sig") as f:
    counts = Counter(r["video_id"] for r in csv.DictReader(f))
assert len(counts) == 11 and sum(counts.values()) == 35566
db = sqlite3.connect(out / "results.sqlite")
db.execute("CREATE TABLE IF NOT EXISTS batches(video TEXT, first_idx INTEGER, n INTEGER, infer_s REAL, total_s REAL, rows_json TEXT, PRIMARY KEY(video,first_idx))")
stop = out / "STOP"

def run():
    done = db.execute("SELECT coalesce(sum(n),0) FROM batches").fetchone()[0]
    print("Resuming at",done,"PID",os.getpid())
    if done == 35566 or stop.exists():
        return
    assert h.torch.cuda.is_available()
    model,proc,load = h.load_model(str(Path(sys.prefix)/cfg["model_commit"]))
    proc.tokenizer.padding_side = "left"
    print("Loaded",h.torch.cuda.get_device_name(),load)
    start = clock()
    for v,n in counts.items():
        m = meta[v]
        stride = m["stride_frames"]
        fps = m["fps"]/stride
        offset = 0
        for first,size in db.execute("SELECT first_idx,n FROM batches WHERE video=? ORDER BY first_idx",(v,)):
            assert first == offset
            offset += size
        if offset == n:
            continue
        cap = cv2.VideoCapture(str(root/"FirstSelectedvideos.2/FirstSelectedvideos"/Path(m["path"]).name))
        assert cap.isOpened() and m["frame_count"] == n, v
        # fire22 reports 22520 in the header but decodes to 7706 frames.
        # Check each read and EOF below against the dense labels.
        buf = {}
        batch = []
        for i in range(n):
            if stop.exists():
                cap.release()
                print("Stopped at",done)
                return
            ok,frame = cap.read()
            assert ok,(v,i)
            if i < offset-3*stride:
                continue
            ok,jpg = cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,cfg["jpeg_quality"]])
            assert ok
            buf[i] = jpg.tobytes()
            buf.pop(i-3*stride-1,None)
            if i < offset:
                continue
            clip = [io.BytesIO(buf[max(0,i-k*stride)]) for k in (3,2,1,0)]
            batch.append((v,i+1,round(i/m["fps"],6),clip))
            if len(batch)<cfg["batch_size"] and i+1<n:
                continue
            t = clock()
            replies = h.answers_with_retry(model,proc,batch,fps)
            rows = []
            for w,a in zip(batch,replies,strict=True):
                row = h.make_row(w,a)
                if row["status"] != "ok":
                    row = h.make_row(w,h.infer(model,proc,w[3],fps)[0])
                rows.append(row)
            elapsed = clock()-t
            with db:
                db.execute("INSERT INTO batches VALUES(?,?,?,?,?,?)",(v,i+1-len(rows),len(rows),elapsed,clock()-start,json.dumps(rows)))
            done += len(rows)
            print(f"{done}/35566 {v} frame={i+1} infer={elapsed:.3f}s total={clock()-start:.3f}s invalid={sum(r['status']!='ok' for r in rows)}")
            batch.clear()
            start = clock()
        assert not cap.read()[0]
        cap.release()
    assert done == 35566

if __name__ == "__main__":
    run()
    with (out/"predictions.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=h.FIELDS)
        writer.writeheader()
        for (data,) in db.execute("SELECT rows_json FROM batches ORDER BY rowid"):
            writer.writerows(json.loads(data))
    print("Exported")
