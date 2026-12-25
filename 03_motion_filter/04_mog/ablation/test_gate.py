"""Check the standalone M5 detector against the original paired runner using synthetic frames."""
import unittest
from pathlib import Path
import cv2 as cv
import numpy as np
from runners.run_pairs import evaluate_one, rate_for, PARAM
from mog2_gate import M5Gate

class GateTest(unittest.TestCase):
    def test_matches_pair(self):
        for h,w in ((184,320),(288,352)):
            rng=np.random.default_rng(410)
            auto=cv.createBackgroundSubtractorMOG2(**PARAM)
            gates=[M5Gate(Path(__file__).parent/"configs"/cfg) for cfg in ["M5_050.json","M5_030.json"]]
            for n in range(1,104):
                frame=rng.integers(45,50,(h,w,3),dtype=np.uint8)
                if n>30 and n%5:
                    frame[12:18,40:40+n%20]=200
                expected,_,_=evaluate_one(cv.cvtColor(frame,cv.COLOR_BGR2GRAY),auto,False,n==1,rate_for(n,0.))
                for gate,t in zip(gates,[50,30]):
                    got=gate.step(frame)
                    self.assertEqual(got["learning_rate_arg"],-1 if n<=30 else 0)
                    self.assertEqual(got["peak_px"],expected["peak_px"])
                    self.assertEqual(got["keep"],int(n==1 or expected["peak_px"]*100000>=t*w*h))
    def test_new_stream(self):
        gate=M5Gate()
        self.assertEqual(gate.step(np.zeros((64,64,3),np.uint8))["keep"],1)
        with self.assertRaises(ValueError):
            gate.step(np.zeros((64,80,3),np.uint8))

if __name__=="__main__":
    unittest.main()
