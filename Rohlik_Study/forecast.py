"""Budapest_1 | 周日收盘后一次生成未来 14 天预测。"""
from pathlib import Path
import os, sys, sqlite3, hashlib, warnings, json
import numpy as np
import pandas as pd
P = Path(__file__).resolve().parent
import lightgbm as lgb
from statistics import pstdev

RAW = Path(os.getenv("ROHLIK_ROOT", P.parent)) / "data/raw/rohlik"
OUT = P / "results"
OUT.mkdir(exist_ok=True)
T = pd.Timestamp("2023-05-21")
W = [1,4,8,16,52]
def save(d, name):
    d.to_csv(OUT / (name+".csv"), index=False, encoding="utf-8-sig", float_format="%.9g")

class Std:
    def __init__(self): self.x = []
    def step(self, x): self.x.append(x)
    def finalize(self): return pstdev(self.x)

def prepare():
    parts = []
    for block in pd.read_csv(RAW/"sales_train.csv", chunksize=180000):
        parts.append(block.loc[block.warehouse.eq("Budapest_1")].copy())
    s = pd.concat(parts, ignore_index=True)
    inv = pd.read_csv(RAW/"inventory.csv").query("warehouse=='Budapest_1'")
    cal = pd.read_csv(RAW/"calendar.csv").query("warehouse=='Budapest_1'")
    assert not s.duplicated(["unique_id","date"]).any() and inv.unique_id.is_unique and cal.date.is_unique
    assert s.sales.notna().all() and s.sales.min()>=0 and s.unique_id.isin(inv.unique_id).all()
    assert s.sell_price_main.notna().all() and s.date.isin(cal.date).all()
    db = sqlite3.connect(":memory:")
    db.create_aggregate("STDDEV_POP",1,Std)
    db.create_function("CONCAT",2,lambda a,b:a+b if a and b else None)
    for name, frame in [("sales_train",s),("inventory",inv),("calendar",cal)]:
        frame.to_sql(name,db,index=False)
    all_items = pd.read_sql_query((P/"classify.sql").read_text(encoding="utf-8-sig"),db)
    assert all_items.unique_id.is_unique
    save(all_items,"classification")
    audit = pd.read_sql_query("""SELECT substr(s.date,1,7) AS month,count(*) AS rows_n,
        count(distinct s.unique_id) AS items,sum(s.sales) AS units,
        sum(case when s.sales=0 then 1 else 0 end) AS zeros,
        sum(case when s.availability<0.9 then 1 else 0 end) AS low_availability
        FROM sales_train s JOIN calendar c ON s.date=c.date AND s.warehouse=c.warehouse
        JOIN inventory i ON i.unique_id=s.unique_id AND i.warehouse=s.warehouse
        GROUP BY substr(s.date,1,7) ORDER BY month""",db)
    db.close()
    assert audit.rows_n.sum()==len(s) and np.isclose(audit.units.sum(),s.sales.sum())
    save(audit,"quality")
    items = all_items[all_items.segment.isin(["AX","AY"])].sort_values("unique_id").reset_index(drop=True)
    assert len(items)==113
    ids = items.unique_id.to_numpy()
    save(items,"products")
    s = s[s.unique_id.isin(ids)].copy()
    s["discount"] = s.filter(regex="^type_.*discount$").max(axis=1)
    s.date = pd.to_datetime(s.date)
    dates = pd.date_range("2021-05-24","2024-06-02")
    def matrix(key):
        return s.pivot(index="date",columns="unique_id",values=key).reindex(index=dates,columns=ids).to_numpy(float)
    cal.index = pd.to_datetime(cal.date)
    c = cal.reindex(pd.date_range(dates[0],"2024-06-16"))[["holiday","shops_closed","school_holidays","winter_school_holidays"]]
    assert not c.isna().any().any()
    weights = pd.read_csv(RAW/"test_weights.csv").set_index("unique_id").weight.reindex(ids)
    save(pd.DataFrame({"date":c.index,"weekday":c.index.dayofweek+1,"holiday":c.holiday.values}),"dates")
    return items,dates,matrix("sales"),[matrix(k) for k in ("availability","discount","sell_price_main")],c.to_numpy(float),weights.to_numpy()

def score(y,p,w):
    ok = np.isfinite(y) & np.isfinite(p)
    v = y[ok]
    e = p[ok]-v
    wt = np.broadcast_to(w,y.shape)[ok]
    mask = np.isfinite(wt) & (wt>0)
    def pct(x): return 100*x/v.sum() if v.sum()>0 else np.nan
    return dict(n=len(v),MAE=np.abs(e).mean() if len(v) else np.nan,
                WAPE=pct(np.abs(e).sum()),Bias=pct(e.sum()),
                WMAE=np.average(abs(e[mask]),weights=wt[mask]) if mask.any() else np.nan,
                weighted_n=mask.sum(),coverage=100*np.isfinite(p).mean())

def run():
    items,dates,y,aux,cal,w = prepare()
    ids = items.unique_id.to_numpy()
    n = len(ids)
    start = dates.get_loc(T)+1
    # 每个块只从起点之前取历史。未来只用日期和假设预先公布的节假日。
    def block(t):
        hist = y[:t]
        mean = lambda d: np.nanmean(hist[-d:],axis=0)
        def rep(a): return np.broadcast_to(a,(14,n)).copy()
        def weekday(k):
            return np.tile(np.nanmean(hist[-7*k:].reshape(k,7,n),axis=0),(2,1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            raw = np.array([weekday(k) for k in W])
            base = np.nan_to_num(mean(364),nan=0.)
            scale = np.maximum(np.nan_to_num(mean(56),nan=0.),np.maximum(.1*base,1.))
            # 缺值按同星期52周、全年日均兜底
            fill = lambda a: np.where(np.isfinite(a),a,np.where(np.isfinite(raw[-1]),raw[-1],base))
            f = {f"W{k}":fill(a) for k,a in zip(W,raw)}
            f["MA7"] = fill(rep(mean(7)))
            f["MA28"] = fill(rep(mean(28)))
            smooth = base.copy()
            for row in hist[-364:]:
                smooth = np.where(np.isfinite(row),.2*row+.8*smooth,smooth)
            f["SES"] = rep(smooth)
            f["Segment"] = np.where(items.segment.to_numpy()=="AY",f["W4"],f["W8"])
            day = np.arange(14)[:,None]
            basic = [rep(scale),day%7,day//7,raw[0]/scale,raw[1]/scale,raw[2]/scale,
                     rep(mean(7)/scale),rep(mean(28)/scale),rep(np.nanstd(hist[-56:],axis=0)/scale),
                     rep(np.isfinite(hist[-56:]).mean(axis=0))]
            calendar = [cal[t:t+14,j,None] for j in range(4)]
            extra = [rep(np.nanmean(a[t-28:t],axis=0)) for a in aux]
            extra += [rep(np.nanmean(aux[2][t-7:t],axis=0)/np.maximum(np.nanmean(aux[2][t-56:t],axis=0),.01))]
        x = np.stack([np.broadcast_to(a,(14,n)).ravel() for a in basic+calendar+extra],axis=1)
        return x,scale,f,raw

    history, out, metrics, choices, ranks = [],[],[],[],[]
    labels = ["scale","weekday","week2","lag1","lag4","lag8","ma7","ma28","cv56","observed",
              "holiday","closed","school","winter","avail28","discount28","price28","price_ratio"]
    for t in range(start-26*14,start,14):
        x,scale,_,_ = block(t)
        history.append((x,(y[t:t+14]/scale).ravel()))
    selected = None
    for j in range(53):
        t = start+7*j
        if j==52:
            board = pd.DataFrame(metrics).sort_values(["WAPE","model"])
            selected = board.iloc[0].model
            save(board,"validation")
            (OUT/"locked_choice.json").write_text(json.dumps({"metric":"WAPE","end":"2024-05-19","model":selected}),encoding="utf8")
            print("Locked",selected,flush=True)
        x,scale,f,raw = block(t)
        if j%2==0:
            if j:
                old = out[j-2]
                history.append((old["x"],(y[t-14:t]/old["scale"]).ravel()))
            X = np.concatenate([a for a,b in history[-26:]])
            Y = np.concatenate([b for a,b in history[-26:]])
            good = np.isfinite(Y)
            models = {}
            for name,k in [("LGB_sales",10),("LGB_calendar",14),("LGB_full",18)]:
                model = lgb.LGBMRegressor(n_estimators=80,learning_rate=.06,num_leaves=20,
                    min_child_samples=80,random_state=42,n_jobs=3,verbosity=-1,
                    deterministic=True,force_col_wise=True)
                model.fit(X[good,:k],Y[good])
                models[name] = (model,k)
                if j==52:
                    ranks.extend(dict(model=name,feature=a,gain=b) for a,b in zip(labels,model.booster_.feature_importance("gain")))
        for name,(model,k) in models.items():
            f[name] = model.booster_.predict(x[:,:k],num_threads=3).reshape(14,n).clip(0)*scale
        # 动态选窗只使用已结束的过去六轮，至少28个真实记录，否则保留8周。
        past = out[j%2:max(0,j-1):2][-6:]
        best = np.full(n,2)
        if len(past)==6:
            truth = np.vstack([b["y"] for b in past])
            errs = np.array([np.nansum(abs(np.vstack([b["f"]["W"+str(k)] for b in past])-truth),axis=0) for k in W])
            best = np.where(np.isfinite(truth).sum(0)>=28,errs.argmin(0),2)
        f["Dynamic"] = np.column_stack([f["W"+str(W[k])][:,i] for i,k in enumerate(best)])
        if j%2==0:
            choices.append(pd.DataFrame({"round":j//2+1,"unique_id":ids,"weeks":np.array(W)[best]}))
        assert all(np.isfinite(p).all() and (p>=0).all() for p in f.values())
        out.append(dict(x=x,scale=scale,f=f,y=y[t:t+14],raw=raw))
        if j==50:
            actual = np.vstack([b["y"] for b in out[::2]])
            metrics = [dict(model=m,**score(actual,np.vstack([b["f"][m] for b in out[::2]]),w)) for m in f]
        if j%10==0: print("week",j,flush=True)
    save(pd.concat(choices),"choices")
    save(pd.DataFrame(ranks),"importance")
    # 测试结果已固定；演示 6 月 2 日收盘后重训，绝不回填前面的评分。
    x,scale,f,_ = block(len(y))
    history.append((out[-1]["x"],(y[-14:]/out[-1]["scale"]).ravel()))
    X = np.concatenate([a for a,b in history[-26:]])
    Y = np.concatenate([b for a,b in history[-26:]])
    good = np.isfinite(Y)
    final = models["LGB_full"][0].fit(X[good],Y[good])
    pred = final.booster_.predict(x,num_threads=3).reshape(14,n).clip(0)*scale
    (OUT/"refit_model.txt").write_text(final.booster_.model_to_string(),encoding="utf8")
    save(pd.DataFrame(dict(date=np.repeat(pd.date_range("2024-06-03",periods=14),n),
        unique_id=np.tile(ids,14),forecast=pred.ravel(),W8=f["W8"].ravel())),"next_forecast")
    recent=pd.DataFrame(y[-56:])
    mu=recent.mean().fillna(pd.Series(np.nanmean(y[-364:],axis=0))).fillna(0).to_numpy()
    sd=recent.std(ddof=0).fillna(pd.Series(mu)).to_numpy()
    qty=f["W8"].sum(0)
    buffer=1.65*sd*np.sqrt(14)
    plan=pd.DataFrame(dict(unique_id=ids,name=items.name,as_of="2024-06-02",arrival="2024-06-10",
        W8_14d=qty,ML_14d=pred.sum(0),assumed_onhand=7*mu,assumed_inbound=3*mu,safety=buffer,
        proposed=(qty+buffer-10*mu).clip(0),observed28=np.isfinite(y[-28:]).sum(0)))
    plan["review"]=np.where(plan.observed28<21,"核实在售状态后再下单",np.where(
        abs(plan.ML_14d-qty)>.2*qty,"预测分歧超过20%","常规复核"))
    save(plan,"next_plan")
    return items, dates, y, w, out, selected, start

