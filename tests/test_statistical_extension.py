import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import statistical_extension as s
import numpy as np
class TestExtension(unittest.TestCase):
    def test_holm(self):
        self.assertTrue(np.allclose(s.holm([.04,.01,.03]),[.06,.03,.06]))
    def test_holm_missing(self):
        self.assertEqual(s.holm([.01,None,.04]),[.03,None,.08])
    def test_exact(self):
        self.assertEqual(s.resample(np.ones(3),100,100)[2:],(.25,'exact',8))
    def test_zero(self):
        r=s.summarize([2,4],[2,4],100,100); self.assertEqual((r['delta'],r['p_raw'],r['ties'],r['cohen_dz']),(0,1,2,None))
    def test_missing_single(self):
        for a,b in [([],[]),([1],[2])]:
            r=s.summarize(a,b,100,100); self.assertIsNone(r['p_raw']); self.assertIsNone(r['ci95_low'])
    def test_orientation(self):
        r=s.summarize([10,20,30],[12,19,33],100,100); self.assertAlmostEqual(r['delta'],4/3); self.assertEqual((r['wins'],r['ties'],r['losses']),(2,0,1))
    def test_mc(self):
        a=s.resample(np.ones(16),100,1000); self.assertEqual(a,s.resample(np.ones(16),100,1000)); self.assertGreaterEqual(a[2],1/1001)
    def test_cohort_family(self):
        rows={(ds,i,c):dict.fromkeys(s.METRICS,float(j)) for ds in s.CORPORA for i in range(3) for j,c in enumerate(s.CONDS)}
        del rows['arxiv',2,'nap_chi']; r,d,c=s.analyze(rows,100,100)
        self.assertEqual(len(r),100); self.assertEqual(c[0]['common'],2)
        for cohort in ('common','pairwise'):
            for f,n in [('primary',30),('complementary',20)]: self.assertEqual(sum(x['cohort']==cohort and x['family']==f for x in r),n)
        q=[x for x in r if x['dataset']=='arxiv' and x['condition_a']=='vanilla' and x['condition_b']=='nap_fixo' and x['metric']=='rouge2_f1']
        self.assertEqual([x['n_pairs'] for x in q],[2,3])
if __name__=='__main__': unittest.main()
