"""Expanding-window seven-day backtests plus lead-time coverage forecasts."""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

LAGS = (1,7,14,28)
WINDOWS = (7,14,28)
FEATURES = ["weekday","month","day_of_year_sin","day_of_year_cos","is_weekend",
            *[f"lag_{i}" for i in LAGS], *[f"mean_{i}" for i in WINDOWS],
            "price_lag1","price_mean7"]

def feature_row(day, history, prices, sku, skus):
    """All inputs except the calendar are known before the forecast date."""
    if len(history)<28 or len(prices)<7: raise ValueError("Insufficient history")
    return [day.dayofweek,day.month,np.sin(2*np.pi*day.dayofyear/365.25),
            np.cos(2*np.pi*day.dayofyear/365.25),int(day.dayofweek>=5),
            *[history[-l] for l in LAGS],*[np.mean(history[-w:]) for w in WINDOWS],
            prices[-1],np.mean(prices[-7:]),*[int(sku==s) for s in skus]]

def training_matrix(history, skus):
    xs=[];ys=[]
    for sku in skus:
        g=history[history.sku==sku].sort_values("date")
        y=g.units.to_numpy(float); p=g.last_price.to_numpy(float); dates=g.date
        for i in range(28,len(g)):
            xs.append(feature_row(dates.iloc[i],y[:i],p[:i],sku,skus));ys.append(y[i])
    return np.asarray(xs),np.asarray(ys)

def fit_xgb(history, skus):
    x,y=training_matrix(history,skus)
    model=XGBRegressor(n_estimators=240,max_depth=4,learning_rate=.035,subsample=.85,
                       colsample_bytree=.9,min_child_weight=5,reg_lambda=8,
                       objective="reg:squarederror",random_state=42,n_jobs=2)
    model.fit(x,y)
    return model

def forecast_xgb(model, hist, sku, skus, dates):
    g=hist[hist.sku==sku].sort_values("date")
    sales=g.units.astype(float).tolist(); prices=g.last_price.astype(float).tolist()
    out=[]
    for date in dates:
        x=np.array([feature_row(date,sales,prices,sku,skus)])
        prediction=max(0.,float(model.predict(x)[0]))
        out.append(prediction)
        sales.append(prediction)
        # No price schedule supplied: carry forward last observed price at forecast origin.
        prices.append(prices[-1])
    return out

def seasonal_naive(history,horizon):
    if len(history)<7: raise ValueError("Need seven days of observations")
    return np.resize(np.asarray(history[-7:],dtype=float),horizon)

def forecast_sarima(history,horizon):
    """Daily SARIMA(1,0,1)(1,0,0,7) with intercept; no future price or sales."""
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        fit=SARIMAX(np.asarray(history,dtype=float),order=(1,0,1),
                    seasonal_order=(1,0,0,7),trend="c",
                    enforce_stationarity=True,enforce_invertibility=True).fit(disp=False,maxiter=80)
    pred=np.maximum(np.asarray(fit.forecast(horizon),dtype=float),0)
    if not np.isfinite(pred).all(): raise RuntimeError("Nonfinite SARIMA forecast")
    return pred, bool(fit.mle_retvals.get("converged",False)), [str(w.message) for w in messages]

def backtest(panel, start, end, split, horizon=9):
    """Fit every Monday using only history strictly before that Monday."""
    skus=sorted(panel.sku.unique())
    predictions=[];diagnostics=[];importance=[]
    for origin in pd.date_range(start,end,freq="7D"):
        hist=panel[panel.date<origin].copy()
        dates=pd.date_range(origin,periods=horizon,freq="D")
        model=fit_xgb(hist,skus)
        importance.extend({"split":split,"origin":origin,"feature":name,"importance":float(val)}
                         for name,val in zip(FEATURES + [f"sku_{s}" for s in skus],model.feature_importances_))
        for sku in skus:
            y=hist[hist.sku==sku].sort_values("date").units.to_numpy(float)
            sar,converged,notes=forecast_sarima(y,horizon)
            diagnostics.append({"split":split,"origin":origin,"sku":sku,"converged":converged,"warnings":" | ".join(notes)})
            methods={"seasonal_naive":seasonal_naive(y,horizon),"sarima":sar,
                     "xgboost":forecast_xgb(model,hist,sku,skus,dates)}
            # Actuals are joined after forecasts; horizons 8 and 9 support inventory protection only.
            for method,values in methods.items():
                for step,(day,pred) in enumerate(zip(dates,values),1):
                    predictions.append({"split":split,"origin":origin,"sku":sku,"method":method,
                                        "date":day,"horizon":step,"forecast":float(pred)})
        print(f"{split}: origin {origin.date()} completed",flush=True)
    f=pd.DataFrame(predictions)
    scoring=panel[["sku","date","units"]].rename(columns={"units":"actual"})
    f=f.merge(scoring,on=["sku","date"],how="left",validate="many_to_one")
    # Do not persist validation residuals/actuals on dates belonging to the test interval,
    # and do not score overlapping extended horizons.
    f.loc[(f.date>end)|(f.horizon>7),"actual"]=np.nan
    return f,pd.DataFrame(diagnostics),pd.DataFrame(importance)

def metrics(f):
    y=f.actual.to_numpy(float);p=f.forecast.to_numpy(float);err=p-y
    return dict(n=int(len(y)),mae=float(np.abs(err).mean()),rmse=float(np.sqrt(np.mean(err**2))),
                wape=float(np.abs(err).sum()/np.abs(y).sum()) if np.abs(y).sum() else None,
                bias=float(err.sum()/y.sum()) if y.sum() else None)

def score(f):
    rows=[]
    evaluation=f[f.horizon<=7].dropna(subset=["actual"])
    for (split,method),g in evaluation.groupby(["split","method"]):
        rows.append({"split":split,"method":method,"sku":"ALL",**metrics(g)})
        for sku,h in g.groupby("sku"):
            rows.append({"split":split,"method":method,"sku":sku,**metrics(h)})
    return pd.DataFrame(rows)
