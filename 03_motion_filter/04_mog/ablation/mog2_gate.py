"""Standalone streaming M5 filter. Pass one sequential BGR frame at a time, one instance per video."""
import argparse
import csv
import json
from pathlib import Path
import cv2 as cv
import numpy as np

HERE=Path(__file__).resolve().parent

class M5Gate:
    def __init__(self, config=HERE/"configs/M5_050.json"):
        self.cfg=c=json.loads(Path(config).read_text(encoding="utf-8"))
        if (c["gaussian"] or not c["force_first"] or c["grayscale"]!="BGR2GRAY"
                or not 0<c["area"]<=1 or c["warmup_frames"]<1
                or c["warmup_learning_rate"]!=-1 or c["learning_rate_after_warmup"]!=0):
            raise ValueError("Expected the M5 grayscale, no-blur, frozen-background protocol")
        self.model=cv.createBackgroundSubtractorMOG2(history=c["history"],varThreshold=c["varThreshold"],
                                                    detectShadows=c["detectShadows"])
        self.kernel=np.ones(c["open_kernel"],np.uint8)
        self.n=0
        self.shape=None

    def step(self, frame):
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        if self.shape is not None and gray.shape!=self.shape:
            raise ValueError("Image size changed. Start a new gate for a new stream.")
        self.shape=gray.shape
        self.n+=1
        rate=self.cfg["warmup_learning_rate"] if self.n<=self.cfg["warmup_frames"] else self.cfg["learning_rate_after_warmup"]
        raw=self.model.apply(gray,learningRate=rate)
        clean=cv.morphologyEx(raw,cv.MORPH_OPEN,self.kernel)
        peak=0
        if self.n>1 and cv.countNonZero(clean):
            stats=cv.connectedComponentsWithStatsWithAlgorithm(clean,self.cfg["connectivity"],cv.CV_32S,cv.CCL_GRANA)[2]
            peak=int(stats[1:,cv.CC_STAT_AREA].max())
        keep=self.n==1 or peak/gray.size>=self.cfg["area"]
        return dict(frame_id=self.n,learning_rate_arg=rate,peak_px=peak,keep=int(keep))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video",type=Path)
    ap.add_argument("--config",type=Path,default=HERE/"configs/M5_050.json")
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    cv.setNumThreads(1)
    gate=M5Gate(args.config)
    cap=cv.VideoCapture(str(args.video),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
    try:
        ok,frame=cap.read()
        if not ok:
            raise ValueError("Cannot decode input video")
        with args.out.open("x",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=["frame_id","learning_rate_arg","peak_px","keep"])
            w.writeheader()
            while ok:
                w.writerow(gate.step(frame))
                ok,frame=cap.read()
    finally:
        cap.release()
    print(gate.n,"frames processed")

if __name__=="__main__":
    main()
