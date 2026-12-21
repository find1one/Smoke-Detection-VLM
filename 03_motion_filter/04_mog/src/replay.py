import argparse, csv, json, sys
from pathlib import Path
here = Path(__file__).resolve().parents[1]
base = here.parent/'comparison/motion_dense'
sys.path.insert(0,str(base))
import run_dense as ref

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('videos', type=Path)
    parser.add_argument('--video')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--config', type=Path, default=here/'configs/naive.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8-sig'))
    area = cfg.pop('area')
    ref.cv.setNumThreads(1)
    records = ref.read_csv(base/'results/scores.csv')
    videos = list(dict.fromkeys(row['video_id'] for row in records))
    if args.video and args.video not in videos:
        parser.error('Unknown video')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',newline='',encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['video_id','frame_idx','smoke_gt','pixels','keep','baseline_keep'])
        for v in ([args.video] if args.video else videos):
            cap = ref.capture(ref.source(args.videos,v))
            model = ref.cv.createBackgroundSubtractorMOG2(**cfg)
            changed = 0
            subset = [row for row in records if row['video_id']==v][:args.limit]
            try:
                for row in subset:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError((v,row['frame_idx']))
                    mask = model.apply(ref.prepare(frame))
                    first = row['first']=='1'
                    pixels = 0 if first else ref.peak(mask)[0]
                    keep = int(first or pixels/mask.size>=area)
                    changed += keep != int(row['mog2_keep'])
                    writer.writerow([v,row['frame_idx'],row['smoke_gt'],pixels,keep,row['mog2_keep']])
            finally:
                cap.release()
            print(v,len(subset),'changed decisions',changed)

if __name__=='__main__':
    main()
