import unittest
import numpy as np
import pandas as pd
from lab import *
class LabTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42); n=10000; c=100*np.exp(np.cumsum(rng.normal(0,.004,n))); o=np.r_[c[0],c[:-1]]
        self.df=pd.DataFrame(dict(ts=np.arange(n)*TF,open=o,high=np.maximum(c,o)*1.002,low=np.minimum(c,o)*.998,close=c,volume=rng.uniform(100,1000,n)))
    def test_no_lookahead(self):
        for p in candidates():
            np.testing.assert_array_equal(signals(self.df,p)[:5000],signals(self.df.iloc[:5000],p))
            self.assertEqual(simulate(self.df,p,0,5000),simulate(self.df.iloc[:5000],p,0,5000))
    def test_metrics(self):
        for p in candidates():
            m=simulate(self.df,p,7000,10000); self.assertTrue(math.isfinite(m['net'])); self.assertGreaterEqual(m['dd'],0); self.assertTrue(0<=dsr(m,18,.01)<=1)
    def test_flat(self):
        df=self.df.copy();df[['open','high','low','close']]=100
        for p in candidates():self.assertEqual(simulate(df,p,0,len(df))['net'],0)
if __name__=='__main__':unittest.main()
