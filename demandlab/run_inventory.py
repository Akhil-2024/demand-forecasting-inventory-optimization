import argparse,json
from pathlib import Path
from dataclasses import asdict
import pandas as pd
from .inventory import Costs,run_all_policies

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--panel",type=Path,default=Path("data/processed/daily_panel.csv"))
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--holding",type=float,default=.04);p.add_argument("--shortage",type=float,default=3.)
    p.add_argument("--order",type=float,default=8.);p.add_argument("--service",type=float,default=.95)
    p.add_argument("--lead-time",type=int,default=2)
    a=p.parse_args()
    panel=pd.read_csv(a.panel,parse_dates=["date"],dtype={"sku":str})
    forecasts=pd.read_csv(a.results/"forecasts.csv",parse_dates=["origin","date"],dtype={"sku":str})
    costs=Costs(holding=a.holding,shortage=a.shortage,order=a.order,service_target=a.service,lead_time=a.lead_time)
    scores,trace,chosen,grid,selected,candidates,status=run_all_policies(panel,forecasts,costs)
    scores.to_csv(a.results/"inventory_metrics.csv",index=False,float_format="%.6f")
    trace.to_csv(a.results/"inventory_trace.csv",index=False,float_format="%.6f")
    grid.to_csv(a.results/"validation_policy_grid.csv",index=False,float_format="%.6f")
    selected.to_csv(a.results/"sku_selected_policies.csv",index=False,float_format="%.6f")
    candidates.to_csv(a.results/"sku_policy_candidates.csv",index=False,float_format="%.6f")
    config={"sku_solver_status":status,"costs":asdict(costs),"chosen_on_validation":chosen,
            "validation_target_met":bool(chosen["fill_rate"]>=costs.service_target),
            "simulation":"Observed purchases replayed as demand proxy; hypothetical order, holding and shortage costs"}
    (a.results/"inventory_config.json").write_text(json.dumps(config,indent=2)+"\n")
    print(scores[scores.sku=="ALL"].to_string(index=False))
    print(json.dumps(config,indent=2))
if __name__=="__main__":main()
