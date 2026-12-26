import unittest
import pandas as pd
from run import make_sales,clean_sales,segment
class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=make_sales();cls.df=clean_sales(cls.raw)
    def test_segments(self):
       metrics,summary,scores=segment(self.df)
       self.assertEqual(summary.customers.sum(),metrics["customers"])
       self.assertAlmostEqual(summary.total_revenue.sum(),self.df.revenue.sum(),places=2)
       self.assertEqual(metrics["clusters"],int(scores.sort_values("silhouette",ascending=False).iloc[0].clusters))
