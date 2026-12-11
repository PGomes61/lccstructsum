import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import statistical_analysis as s

class StatisticsTests(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(s.permutation([1,1,1]),(.25,'exact',8))
    def test_zero(self):
        r=s.summarize([20,30],[20,30])
        self.assertEqual((r['delta'],r['ties'],r['p_raw'],r['cohen_dz']),(0,2,1,None))
        self.assertEqual((r['ci95_low'],r['ci95_high']),(0,0))
    def test_orientation(self):
        r=s.summarize([10,20,30],[12,19,33])
        self.assertAlmostEqual(r['delta'],4/3)
        self.assertEqual((r['wins'],r['ties'],r['losses']),(2,0,1))
    def test_monte_carlo(self):
        a=s.permutation([1]*16,count=1000)
        self.assertEqual(a,s.permutation([1]*16,count=1000))
        self.assertGreaterEqual(a[0],1/1001)
        self.assertEqual(a[1],'monte_carlo_plus_one')
    def test_single(self):
        r=s.summarize([1],[2])
        self.assertIsNone(r['p_raw']);self.assertIsNone(r['ci95_low']);self.assertIsNone(r['cohen_dz'])
    def test_pair_intersection(self):
        cohort=[(ds,i) for ds in s.CORPORA for i in (1,2)]
        rows={(ds,i,c):dict.fromkeys(s.METRICS,20 if c=='vanilla' else 21) for ds,i in cohort for c in ('vanilla','nap_fixo')}
        del rows['arxiv',2,'nap_fixo']
        result,details,coverage=s.analyze(cohort,rows)
        self.assertEqual([r['n_pairs'] for r in result],[1,1,1,2,2,2])
        self.assertEqual(coverage[0]['excluded_doc_ids'],[2])
        self.assertEqual(len(details),9)
    def test_percentile(self):
        self.assertAlmostEqual(s.percentile([0,10],.25),2.5)
    def test_reference(self):
        self.assertAlmostEqual(s.PAPER['arxiv'][2][1]-s.PAPER['arxiv'][2][0],1.44)
        self.assertAlmostEqual(s.PAPER['pubmed'][2][1]-s.PAPER['pubmed'][2][0],-.03)

if __name__=='__main__': unittest.main()
