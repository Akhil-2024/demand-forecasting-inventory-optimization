import argparse
from pathlib import Path
import pandas as pd
from .data import VAL_START,TEST_START,TEST_END
from .forecast import backtest,score

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--panel",type=Path,default=Path("data/processed/daily_panel.csv"))
    p.add_argument("--output",type=Path,default=Path("results"))
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    panel=pd.read_csv(a.panel,parse_dates=["date"],dtype={"sku":str})
    panel=panel.sort_values(["sku","date"])
    val,d1,i1=backtest(panel,VAL_START,TEST_START-pd.Timedelta(days=1),"validation")
    test,d2,i2=backtest(panel,TEST_START,TEST_END,"test")
    forecasts=pd.concat([val,test],ignore_index=True)
    forecasts.to_csv(a.output/"forecasts.csv",index=False,float_format="%.6f")
    pd.concat([d1,d2]).to_csv(a.output/"sarima_diagnostics.csv",index=False)
    pd.concat([i1,i2]).to_csv(a.output/"feature_importance.csv",index=False,float_format="%.8f")
    scores=score(forecasts); scores.to_csv(a.output/"forecast_metrics.csv",index=False,float_format="%.8f")
    print(scores[scores.sku=="ALL"].to_string(index=False),flush=True)
if __name__=="__main__":main()
