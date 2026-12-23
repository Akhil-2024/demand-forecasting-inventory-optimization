"""Weekly periodic-review order-up-to simulation and validation-only optimization.

No observed stock/lead-time/cost data: observed sales are replayed as a demand
proxy, with explicit hypothetical operating parameters. Lost sales, no backorders.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class Costs:
    holding: float = .04       # GBP per ending unit per day
    shortage: float = 3.00     # GBP per unmet unit
    order: float = 8.00        # GBP per nonzero PO
    lead_time: int = 2         # deterministic days; max 2 for 9-day forecasts
    review: int = 7
    service_target: float = .95
    def __post_init__(self):
        if min(self.holding,self.shortage,self.order)<0: raise ValueError("Costs cannot be negative")
        if self.lead_time not in (0,1,2) or self.review!=7: raise ValueError("Require 7-day review, 0-2 day lead")
        if not 0<self.service_target<=1: raise ValueError("Invalid service target")

def parameters(panel,start,costs: Costs):
    """Calibrate error scales and common initial stocks on pre-period history."""
    protection=costs.review+costs.lead_time
    out={}
    for sku,g in panel[panel.date<start].groupby("sku"):
        y=g.sort_values("date").units.astype(float)
        e=y-y.shift(7)
        residual=e.rolling(protection,min_periods=protection).sum().dropna()
        sigma=float(residual.std(ddof=1))
        if not np.isfinite(sigma): raise ValueError("Too little history for safety stock")
        initial=math.ceil(max(0,y.tail(28).mean()*protection+1.645*sigma))
        out[str(sku)]={"sigma":sigma,"initial":initial}
    return out

def simulate(panel,forecasts,method,z,costs: Costs,split):
    """Replay each day in order: arrivals, periodic orders, observed-demand sales, holding."""
    if z<0 or not np.isfinite(z): raise ValueError("z must be finite and nonnegative")
    actual=panel[panel.split==split].copy().sort_values(["sku","date"])
    if actual.empty: raise ValueError("Empty split")
    start=actual.date.min();params=parameters(panel,start,costs)
    f=forecasts[(forecasts.split==split)&(forecasts.method==method)&
                (forecasts.horizon<=costs.review+costs.lead_time)]
    sums=f.groupby(["sku","origin"]).forecast.agg(["sum","count"])
    if not (sums["count"]==costs.review+costs.lead_time).all():
        raise ValueError("Incomplete protection-horizon forecasts")
    records=[]
    for sku,g in actual.groupby("sku"):
        onhand=params[str(sku)]["initial"]; sigma=params[str(sku)]["sigma"]
        pipeline={}
        for row in g.itertuples():
            day=row.date;begin=onhand;received=pipeline.pop(day,0);onhand+=received
            qty=0;target=np.nan
            if (day-start).days%costs.review==0:
                future=float(sums.loc[(sku,day),"sum"])
                target=math.ceil(max(0.,future+z*sigma))
                position=onhand+sum(pipeline.values())
                qty=max(0,target-position)
                if qty:
                    if costs.lead_time==0: received+=qty;onhand+=qty
                    else:
                        arrival=day+pd.Timedelta(days=costs.lead_time)
                        pipeline[arrival]=pipeline.get(arrival,0)+qty
            demand=int(row.units);fulfilled=min(onhand,demand);lost=demand-fulfilled;onhand-=fulfilled
            hc=onhand*costs.holding;sc=lost*costs.shortage;oc=int(qty>0)*costs.order
            # Mass conservation (including immediate receipts).
            assert onhand==begin+received-fulfilled and onhand>=0
            records.append(dict(split=split,method=method,z=z,sku=sku,date=day,demand=demand,
                fulfilled=fulfilled,lost=lost,begin_stock=begin,received=received,order_qty=qty,
                ending_stock=onhand,in_transit=sum(pipeline.values()),order_up_to=target,
                holding_cost=hc,shortage_cost=sc,ordering_cost=oc,total_cost=hc+sc+oc))
    return pd.DataFrame(records)

def summarize(trace):
    d=int(trace.demand.sum());filled=int(trace.fulfilled.sum())
    return dict(demand=d,fulfilled=filled,lost_units=int(trace.lost.sum()),fill_rate=filled/d if d else 1.,
                stockout_sku_days=int((trace.lost>0).sum()),avg_ending_stock=float(trace.ending_stock.mean()),
                orders=int((trace.order_qty>0).sum()),units_ordered=int(trace.order_qty.sum()),
                holding_cost=float(trace.holding_cost.sum()),shortage_cost=float(trace.shortage_cost.sum()),
                ordering_cost=float(trace.ordering_cost.sum()),total_cost=float(trace.total_cost.sum()))

def optimize(panel, forecasts, costs: Costs, grid=(0,.5,1.,1.5,1.645,2.,2.5,3.,4.,5.,6.)):
    rows=[]
    for method in sorted(forecasts.method.unique()):
        for z in grid:
            t=simulate(panel,forecasts,method,float(z),costs,"validation")
            rows.append(dict(method=method,z=float(z),**summarize(t)))
    candidates=pd.DataFrame(rows)
    feasible=candidates[candidates.fill_rate>=costs.service_target]
    if len(feasible):
        chosen=feasible.sort_values(["total_cost","fill_rate","method","z"],ascending=[True,False,True,True]).iloc[0]
    else:
        chosen=candidates.sort_values(["fill_rate","total_cost","method","z"],ascending=[False,True,True,True]).iloc[0]
    return chosen.to_dict(),candidates

def compare_policies(panel,forecasts,costs):
    choice,grid=optimize(panel,forecasts,costs)
    rows=[];traces=[]
    for split in ["validation","test"]:
        for policy,method,z in [("baseline","seasonal_naive",1.645),
                                ("optimized",str(choice["method"]),float(choice["z"]))]:
            trace=simulate(panel,forecasts,method,z,costs,split)
            trace["policy"]=policy
            traces.append(trace)
            rows.append(dict(split=split,policy=policy,method=method,z=z,sku="ALL",**summarize(trace)))
            for sku,t in trace.groupby("sku"):
                rows.append(dict(split=split,policy=policy,method=method,z=z,sku=sku,**summarize(t)))
    return pd.DataFrame(rows),pd.concat(traces,ignore_index=True),choice,grid

def optimize_by_sku(panel, forecasts, costs, grid=(0,.5,1.,1.5,1.645,2.,2.5,3.,4.,5.,6.)):
    """Multiple-choice MILP: select one forecasting method/buffer per SKU.

    Minimize sum of validation simulated costs subject to aggregate fill rate.
    Each SKU's independent simulation makes precomputed candidate outcomes additive.
    """
    from scipy.optimize import milp, Bounds, LinearConstraint
    sku_rows=[]
    for method in sorted(forecasts.method.unique()):
        for z in grid:
            trace=simulate(panel,forecasts,method,float(z),costs,"validation")
            for sku,g in trace.groupby("sku"):
                sku_rows.append(dict(sku=sku,method=method,z=float(z),**summarize(g)))
    choices=pd.DataFrame(sku_rows)
    skus=sorted(choices.sku.unique())
    n=len(choices)
    a=np.vstack([(choices.sku==sku).astype(float) for sku in skus]+[choices.fulfilled.to_numpy(float)])
    demand=sum(int(choices[choices.sku==sku].demand.iloc[0]) for sku in skus)
    target=int(math.ceil(costs.service_target*demand-1e-9))
    lower=np.array([1.]*len(skus)+[target]);upper=np.array([1.]*len(skus)+[np.inf])
    result=milp(c=choices.total_cost.to_numpy(float),integrality=np.ones(n),
                bounds=Bounds(np.zeros(n),np.ones(n)),
                constraints=LinearConstraint(a,lower,upper),options={"time_limit":30.})
    if result.status==2:
        # Infeasible service target: use max-fill, min-cost per individual SKU.
        selected=(choices.sort_values(["sku","fulfilled","total_cost","method","z"],
                   ascending=[True,False,True,True,True]).groupby("sku",sort=False).head(1))
        status="infeasible_target_max_fill_fallback"
    elif result.success:
        selected=choices.loc[result.x>.5].copy()
        if len(selected)!=len(skus) or selected.fulfilled.sum()<target or selected.sku.nunique()!=len(skus):
            raise RuntimeError("MILP candidate feasibility check failed")
        status="optimal"
    else:
        raise RuntimeError(f"MILP did not solve: {result.message}")
    return selected.sort_values("sku").reset_index(drop=True),choices,status

def replay_sku_choices(panel, forecasts, costs, selected,split):
    traces=[]
    for method,z in selected[["method","z"]].drop_duplicates().itertuples(index=False,name=None):
        sku_set=set(selected.loc[(selected.method==method)&(selected.z==z),"sku"])
        trace=simulate(panel,forecasts,method,float(z),costs,split)
        traces.append(trace[trace.sku.isin(sku_set)])
    return pd.concat(traces,ignore_index=True).sort_values(["sku","date"])

def run_all_policies(panel,forecasts,costs):
    scores,trace,pooled,grid=compare_policies(panel,forecasts,costs)
    scores.loc[scores.policy=="optimized","policy"]="pooled_optimized"
    trace.loc[trace.policy=="optimized","policy"]="pooled_optimized"
    selected,candidates,status=optimize_by_sku(panel,forecasts,costs)
    additional=[];traces=[]
    for split in ["validation","test"]:
        t=replay_sku_choices(panel,forecasts,costs,selected,split)
        t["policy"]="sku_optimized";traces.append(t)
        additional.append(dict(split=split,policy="sku_optimized",method="mixed_by_sku",z=np.nan,sku="ALL",**summarize(t)))
        for sku,g in t.groupby("sku"):
            additional.append(dict(split=split,policy="sku_optimized",method=g.method.iloc[0],z=g.z.iloc[0],sku=sku,**summarize(g)))
    return (pd.concat([scores,pd.DataFrame(additional)],ignore_index=True),
            pd.concat([trace,*traces],ignore_index=True),pooled,grid,selected,candidates,status)
