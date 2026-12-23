import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from demandlab.data import TRAIN_END,VAL_START,TEST_START,TEST_END
from demandlab.forecast import feature_row,training_matrix,seasonal_naive,metrics
from demandlab.inventory import Costs, simulate, optimize_by_sku, summarize

ROOT=Path(__file__).resolve().parents[1]

class TestForecast(unittest.TestCase):
    def test_naive_repeats_week(self):
        np.testing.assert_array_equal(seasonal_naive([1,2,3,4,5,6,7],9),[1,2,3,4,5,6,7,1,2])

    def test_causal_lags(self):
        x=feature_row(pd.Timestamp("2020-02-01"),np.arange(1,29),np.arange(1,29),"a",["a","b"])
        self.assertEqual(x[5:9],[28,22,15,1])
        self.assertEqual(x[-4:], [28,25.,1,0])

    def test_training_target_not_in_features(self):
        dates=pd.date_range("2021-01-01",periods=30)
        panel=pd.DataFrame(dict(date=dates,sku="a",units=np.arange(30),last_price=2.))
        x,y=training_matrix(panel,["a"])
        self.assertEqual(y[0],28)
        self.assertEqual(x[0][5],27)

    def test_wape(self):
        m=metrics(pd.DataFrame(dict(actual=[10,20],forecast=[12,15])))
        self.assertAlmostEqual(m["wape"],7/30)

class TestInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel=pd.read_csv(ROOT/"data/processed/daily_panel.csv",parse_dates=["date"],dtype={"sku":str})
        cls.f=pd.read_csv(ROOT/"results/forecasts.csv",parse_dates=["date","origin"],dtype={"sku":str})

    def test_panel_integrity(self):
        g=self.panel
        self.assertEqual(len(g),2214)
        self.assertEqual(g.duplicated(["sku","date"]).sum(),0)
        self.assertTrue((g.units>=0).all())
        self.assertTrue((g[g.split=="train"].date<=TRAIN_END).all())
        self.assertTrue((g[g.split=="test"].date>=TEST_START).all())

    def test_forecast_window(self):
        f=self.f
        self.assertEqual(len(f[f.horizon<=7].dropna(subset=["actual"])),1512)
        self.assertTrue(f.loc[f.horizon>7,"actual"].isna().all())
        self.assertTrue((f.date>=f.origin).all())
        self.assertTrue((f.forecast>=0).all())

    def test_conservation(self):
        t=simulate(self.panel,self.f,"sarima",2.,Costs(),"test")
        np.testing.assert_array_equal(t.begin_stock+t.received-t.fulfilled,t.ending_stock)
        np.testing.assert_array_equal(t.fulfilled+t.lost,t.demand)
        self.assertTrue((t.ending_stock>=0).all())
        self.assertAlmostEqual(t.total_cost.sum(),t.holding_cost.sum()+t.shortage_cost.sum()+t.ordering_cost.sum())
        # Every order occurs at a weekly review; receipts cannot occur before positive lead.
        for sku,g in t.groupby("sku"):
            orders=g.set_index("date").order_qty
            received=g.set_index("date").received
            np.testing.assert_array_equal(received,orders.shift(2,fill_value=0))

    def test_milp_small_grid(self):
        chosen,candidates,status=optimize_by_sku(self.panel,self.f,Costs(),grid=(0,2.,4.))
        self.assertEqual(chosen.sku.nunique(),6)
        self.assertEqual(status,"optimal")
        self.assertGreaterEqual(chosen.fulfilled.sum()/chosen.demand.sum(),.95)

if __name__=="__main__":unittest.main()
