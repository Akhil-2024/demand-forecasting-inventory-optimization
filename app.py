"""Streamlit dashboard for reproducible forecasts and simulated inventory policies."""
from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from demandlab.inventory import Costs, run_all_policies

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="Retail Demand Planner",layout="wide")
NAMES={"seasonal_naive":"Seasonal naive","sarima":"SARIMA","xgboost":"XGBoost",
       "baseline":"Fixed baseline","pooled_optimized":"Pooled optimization","sku_optimized":"SKU optimization"}

@st.cache_data
def load():
    panel=pd.read_csv(ROOT/"data/processed/daily_panel.csv",parse_dates=["date"],dtype={"sku":str})
    f=pd.read_csv(ROOT/"results/forecasts.csv",parse_dates=["date","origin"],dtype={"sku":str})
    s=pd.read_csv(ROOT/"results/forecast_metrics.csv",dtype={"sku":str})
    meta=json.loads((ROOT/"data/processed/data_summary.json").read_text())
    return panel,f,s,meta

@st.cache_data(show_spinner="Optimizing inventory on validation period...")
def scenario(h,s,o,lead,service):
    panel,f,_,_=load()
    return run_all_policies(panel,f,Costs(h,s,o,lead,7,service))

@st.cache_data
def shipped_inventory():
    base=ROOT/"results"
    scores=pd.read_csv(base/"inventory_metrics.csv",dtype={"sku":str})
    trace=pd.read_csv(base/"inventory_trace.csv",parse_dates=["date"],dtype={"sku":str})
    pooled=pd.read_csv(base/"validation_policy_grid.csv")
    selected=pd.read_csv(base/"sku_selected_policies.csv",dtype={"sku":str})
    candidates=pd.read_csv(base/"sku_policy_candidates.csv",dtype={"sku":str})
    config=json.loads((base/"inventory_config.json").read_text())
    return scores,trace,config["chosen_on_validation"],pooled,selected,candidates,config["sku_solver_status"]

panel,f,score,meta=load()
saved_costs=json.loads((ROOT/"results/inventory_config.json").read_text())["costs"]
saved_args=(saved_costs["holding"],saved_costs["shortage"],saved_costs["order"],saved_costs["lead_time"],saved_costs["service_target"])
st.title("Retail Demand Planner")
st.caption("Forecast product demand and compare replenishment policies with a time-ordered experiment.")
with st.sidebar:
    st.header("Filters")
    sku=st.selectbox("Product",["ALL"]+sorted(meta["products"]),format_func=lambda x:"All six products" if x=="ALL" else x+" · "+meta["products"][x].strip())
    split=st.radio("Evaluation period",["test","validation"],format_func=str.title)
    st.markdown("**Dataset**")
    st.write("UCI Online Retail • UK purchases")
    st.caption("Sales are a proxy for demand. Inventory and cost results are simulated, not recorded business savings.")
forecast_tab,inv_tab,data_tab=st.tabs(["Demand forecasts","Inventory optimization","Data and methodology"])
with forecast_tab:
    valid=score[(score.split==split)&(score.sku==sku)].copy()
    if valid.empty: st.stop()
    for c,method in zip(st.columns(3),["seasonal_naive","sarima","xgboost"]):
        row=valid[valid.method==method].iloc[0]
        c.metric(NAMES[method]+" WAPE",f"{row.wape:.1%}",help="Weighted absolute percentage error; lower is better.")
    d=f[(f.split==split)&(f.horizon<=7)&f.actual.notna()].copy()
    if sku!="ALL":d=d[d.sku==sku]
    d=d.groupby(["date","method"],as_index=False)[["actual","forecast"]].sum()
    actual=d[d.method=="seasonal_naive"][["date","actual"]].rename(columns={"actual":"units"}).assign(series="Observed sales")
    forecast=d.rename(columns={"forecast":"units","method":"series"})[["date","units","series"]]
    forecast["series"]=forecast.series.map(NAMES)
    st.plotly_chart(px.line(pd.concat([actual,forecast]),x="date",y="units",color="series",
                            labels={"units":"Units","date":"Date","series":"Series"},
                            color_discrete_sequence=["#202b3e","#e1983f","#3274a1","#33966f"]),width="stretch")
    st.caption("Every Monday, all three methods use earlier history only; predictions cover the next seven scoring days. Price is known only up to the forecast origin.")
    view=valid[["method","mae","rmse","wape","bias"]].copy()
    view.method=view.method.map(NAMES)
    st.dataframe(view,hide_index=True,column_config={"wape":st.column_config.NumberColumn("WAPE",format="%.3f"),
                 "mae":st.column_config.NumberColumn("MAE",format="%.2f"),"rmse":st.column_config.NumberColumn("RMSE",format="%.2f"),
                 "bias":st.column_config.NumberColumn("Relative bias",format="%.3f")},width="stretch")
    st.download_button("Download forecast comparison",valid.to_csv(index=False),file_name="forecast_comparison.csv",mime="text/csv")
with inv_tab:
    st.subheader("Replenishment scenario")
    st.caption("Cost assumptions (£), not observed accounting data. The optimizer selects policies on the validation period; displayed test outcomes replay them unchanged.")
    with st.form("scenario"):
        a,b,c,d,e=st.columns(5)
        hc=a.number_input("Holding / unit / day",min_value=0.,value=float(saved_args[0]),step=.01,format="%.2f")
        sc=b.number_input("Lost sale / unit",min_value=0.,value=float(saved_args[1]),step=.5)
        oc=c.number_input("Fixed order cost",min_value=0.,value=float(saved_args[2]),step=1.)
        lead=d.selectbox("Lead time (days)",[0,1,2],index=int(saved_args[3]))
        target=e.slider("Fill target (%)",1,100,int(round(saved_args[4]*100)))
        submitted=st.form_submit_button("Optimize scenario")
    if submitted:
        st.session_state["scenario_args"]=(hc,sc,oc,lead,target/100)
    args=st.session_state.get("scenario_args",saved_args)
    st.caption(f"Active scenario: holding £{args[0]:.2f}/unit/day · shortage £{args[1]:.2f}/unit · order £{args[2]:.2f} · lead {args[3]} days · target {args[4]:.0%}")
    if args==saved_args:
        scores,trace,pooled,grid,selected,candidates,status=shipped_inventory()
    else:
        scores,trace,pooled,grid,selected,candidates,status=scenario(*args)
    s=scores[(scores.split==split)&(scores.sku==sku)].copy()
    baseline=s[s.policy=="baseline"].iloc[0];opt=s[s.policy=="sku_optimized"].iloc[0]
    a,b,c=st.columns(3)
    a.metric("Optimized fill rate",f"{opt.fill_rate:.1%}",f"{(opt.fill_rate-baseline.fill_rate)*100:+.1f} pp")
    b.metric("Lost units",f"{int(opt.lost_units):,}",f"{int(opt.lost_units-baseline.lost_units):+,}",delta_color="inverse")
    c.metric("Simulated total cost",f"£{opt.total_cost:,.2f}",f"£{opt.total_cost-baseline.total_cost:+,.2f}",delta_color="inverse")
    st.info("The target applies to total validation demand, not each SKU or the later test period. A higher fill rate can require additional holding costs.")
    costs=s[["policy","holding_cost","shortage_cost","ordering_cost"]].melt(id_vars="policy",var_name="cost_type",value_name="GBP")
    costs.policy=costs.policy.map(NAMES)
    st.plotly_chart(px.bar(costs,x="policy",y="GBP",color="cost_type",barmode="stack",
                            labels={"policy":"Policy","cost_type":"Cost component"}),width="stretch")
    tr=trace[trace.split==split].copy()
    if sku!="ALL":tr=tr[tr.sku==sku]
    tr=tr.groupby(["date","policy"],as_index=False)[["ending_stock","lost","order_qty","received"]].sum()
    tr.policy=tr.policy.map(NAMES)
    st.plotly_chart(px.line(tr,x="date",y="ending_stock",color="policy",
                             labels={"ending_stock":"Ending units","date":"Date","policy":"Policy"}),width="stretch")
    st.subheader("Validation-selected SKU policies")
    st.caption(f"MILP solver status: {status}. One method and safety-buffer multiplier per product.")
    selection=selected[["sku","method","z","fill_rate","total_cost"]].copy()
    if sku!="ALL":selection=selection[selection.sku==sku]
    selection["product"]=selection.sku.map(meta["products"])
    selection.method=selection.method.map(NAMES)
    st.dataframe(selection[["sku","product","method","z","fill_rate","total_cost"]],hide_index=True,width="stretch")
    st.subheader("Pooled validation trade-off")
    gp=grid.copy();gp.method=gp.method.map(NAMES)
    fig=px.scatter(gp,x="fill_rate",y="total_cost",color="method",hover_data=["z"],labels={"fill_rate":"Validation fill rate","total_cost":"Simulated cost (£)"})
    fig.update_xaxes(tickformat=".0%");fig.add_vline(x=args[4],line_dash="dash")
    st.plotly_chart(fig,width="stretch")
    st.download_button("Download inventory scenario",s.to_csv(index=False),file_name="inventory_scenario.csv",mime="text/csv")
    st.subheader("Next historical replenishment review")
    st.caption("Example plan as of 4 Dec 2011 using saved validation policies; this is not a forecast for today's date.")
    future=pd.read_csv(ROOT/"results/next_review_plan.csv",dtype={"sku":str})
    if sku!="ALL":future=future[future.sku==sku]
    st.dataframe(future[["sku","method","predicted_7day_units","safety_stock","order_up_to"]],hide_index=True,width="stretch")
with data_tab:
    a,b,c=st.columns(3)
    a.metric("Original invoice lines",f"{meta['raw_rows']:,}");b.metric("Selected SKUs",len(meta["skus"]));c.metric("Daily panel rows",f"{meta['panel_rows']:,}")
    st.write(f"Train: {meta['start']} to {meta['train_end']} • Validation: {meta['validation_start']} to 2011-10-23 • Test: {meta['test_start']} to {meta['test_end']}")
    st.markdown("**Protocol.** Select SKUs using the training period only. Use expanding weekly origins, a SARIMA seasonal model and a pooled XGBoost model with lagged prices, demand lags and rolling statistics. Compare forecasts against last-week seasonal naive. Optimize a periodic-review order-up-to policy using only validation outcomes, then replay it on test dates.")
    st.markdown("**Limitations.** Demand may be censored by unavailable stock; zero recorded purchases need not mean zero true demand. Costs and lead times are assumed. The six-product retrospective result is not proof of production savings. The model does not know future promotional prices.")
    st.link_button("Original UCI dataset and license","https://archive.ics.uci.edu/dataset/352/online+retail")
    st.dataframe(panel[panel.sku==sku].tail(30) if sku!="ALL" else panel.tail(30),hide_index=True,width="stretch")
