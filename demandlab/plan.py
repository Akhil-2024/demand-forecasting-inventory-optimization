"""Build an as-of-date replenishment plan using the validation-optimized method per SKU."""
import argparse
import math
import json
from pathlib import Path
import pandas as pd
from .forecast import fit_xgb,forecast_xgb,forecast_sarima,seasonal_naive
from .inventory import parameters, Costs

def build_plan(panel, selected, costs=Costs()):
    # Treat the latest panel date as the historical as-of date; no future measurements.
    origin=panel.date.max()+pd.Timedelta(days=1)
    dates=pd.date_range(origin,periods=costs.review+costs.lead_time,freq="D")
    skus=sorted(panel.sku.unique()); model=fit_xgb(panel,skus); scales=parameters(panel,origin,costs)
    rows=[]
    for row in selected.itertuples():
        sku=row.sku;hist=panel[panel.sku==sku].sort_values("date")
        if row.method=="xgboost": pred=forecast_xgb(model,panel,sku,skus,dates)
        elif row.method=="sarima": pred,_,_=forecast_sarima(hist.units.to_numpy(float),len(dates))
        elif row.method=="seasonal_naive":pred=seasonal_naive(hist.units.to_numpy(float),len(dates))
        else:raise ValueError("Unknown forecast method")
        safety=float(row.z)*scales[sku]["sigma"]
        rows.append(dict(as_of=str((origin-pd.Timedelta(days=1)).date()),order_date=str(origin.date()),sku=sku,
                         method=row.method,z=row.z,predicted_7day_units=sum(pred[:7]),
                         predicted_protection_units=sum(pred),safety_stock=safety,
                         order_up_to=math.ceil(max(0,sum(pred)+safety))))
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,default=Path("data/processed/daily_panel.csv"))
    p.add_argument("--policies",type=Path,default=Path("results/sku_selected_policies.csv"))
    p.add_argument("--output",type=Path,default=Path("results/next_review_plan.csv"))
    p.add_argument("--config",type=Path,default=Path("results/inventory_config.json"))
    p.add_argument("--sku",help="Supply a product code to calculate an order from actual current stock")
    p.add_argument("--on-hand",type=int);p.add_argument("--on-order",type=int)
    a=p.parse_args()
    panel=pd.read_csv(a.panel,parse_dates=["date"],dtype={"sku":str})
    policies=pd.read_csv(a.policies,dtype={"sku":str})
    costs=Costs(**json.loads(a.config.read_text())["costs"])
    plan=build_plan(panel,policies,costs)
    plan.to_csv(a.output,index=False,float_format="%.6f")
    print(plan.to_string(index=False))
    if a.sku is not None:
        if a.on_hand is None or a.on_order is None or min(a.on_hand,a.on_order)<0:
            p.error("Specify nonnegative --on-hand and --on-order with --sku")
        matching=plan[plan.sku==a.sku]
        if matching.empty: p.error("Unknown SKU")
        order=max(0,int(matching.iloc[0].order_up_to)-a.on_hand-a.on_order)
        print(f"Example order quantity for {a.sku}: {order} units (at historical as-of date)")
if __name__=="__main__":main()
