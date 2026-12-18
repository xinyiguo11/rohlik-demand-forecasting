"""Budapest_1 全仓扩展。先完成重点商品流程。"""
import sys, os, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
root = Path(os.getenv("ROHLIK_ROOT", P.parents[1]))
import lightgbm as lgb
raw = root/"data/raw/rohlik"
dest = P/"results"
dest.mkdir(exist_ok=True)
WH = "Budapest_1"
first = pd.Timestamp("2023-05-22")
calendar = pd.date_range("2020-08-01","2024-06-16")
keys = ["unique_id","date"]
models = ["W8","recent","tier_rule","tree","blend"]
limits = dict(long_history=328,short=56,stale=28,zero_rate=.20,min_obs=14,cv=.5)

def save(df,name):
    df.to_csv(dest/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.10g")

def load():
    inv = pd.read_csv(raw/"inventory.csv").query("warehouse==@WH").sort_values("unique_id").set_index("unique_id",verify_integrity=True)
    cols=["unique_id","date","warehouse","sales","sell_price_main","availability"]+["type_%d_discount"%k for k in range(7)]
    s=pd.concat([d[d.warehouse==WH].copy() for d in pd.read_csv(raw/"sales_train.csv",usecols=cols,chunksize=180000)],ignore_index=True)
    s.date=pd.to_datetime(s.date)
    assert not s.duplicated(keys).any() and s.sales.ge(0).all() and s.unique_id.isin(inv.index).all()
    assert s.date.min()==calendar[0] and s.date.max()==pd.Timestamp("2024-06-02")
    s["discount"]=s.filter(regex="^type_").max(axis=1)
    def matrix(k):
        return s.pivot(index="date",columns="unique_id",values=k).reindex(index=calendar,columns=inv.index).to_numpy(float)
    cal=pd.read_csv(raw/"calendar.csv",parse_dates=["date"]).query("warehouse==@WH").set_index("date",verify_integrity=True).reindex(calendar)
    flags=cal[["holiday","shops_closed","school_holidays","winter_school_holidays"]].to_numpy(float)
    assert np.isfinite(flags).all()
    return inv,matrix("sales"),[matrix(k) for k in ("sell_price_main","discount","availability")],flags

def sba(a):
    # Croston-SBA on observed days only. Gaps never advance the observed-day clock.
    size=np.zeros(a.shape[1]); interval=size.copy(); elapsed=size.copy()
    for r in a:
        elapsed+=np.isfinite(r)
        pos=r>0
        alpha=np.where(interval==0,1.,.1)
        size=np.where(pos,(1-alpha)*size+alpha*r,size)
        interval=np.where(pos,(1-alpha)*interval+alpha*elapsed,interval)
        elapsed[pos]=0
    return .95*size/np.maximum(1,interval)

def build(t,inv,y,aux,flags):
    # Only timestamps strictly before the first day t enter sales features.
    hist=y[:t]; h=hist[-364:]; n=h.shape[1]
    count=np.isfinite(h).sum(0)
    has=np.isfinite(hist)
    gap=np.where(has.any(0),has[::-1].argmax(0),-1)
    recent=np.isfinite(h[-56:]).sum(0)
    zero=(h[-56:]==0).sum(0)/np.maximum(recent,1)
    zero[recent==0]=np.nan
    def rep(a): return np.broadcast_to(a,(14,n))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        avg=lambda d:np.nanmean(h[-d:],axis=0)
        def weekday(k): return np.tile(np.nanmean(h[-7*k:].reshape(k,7,n),axis=0),(2,1))
        annual=avg(364); mu=avg(56); short=avg(28)
        cv=np.nanstd(h,axis=0)/np.where(annual>0,annual,np.nan)
        # Peer medians include only items with at least 14 recent sales records and activity within 14 days.
        peer=pd.Series(np.where((recent>=14)&(gap<14),mu,np.nan),index=inv.index)
        level="L2_category_name_en"
        peers=peer.groupby(inv[level]).transform("count")
        median=peer.groupby(inv[level]).transform("median").where(peers>=3)
        parent=peer.groupby(inv.L1_category_name_en).transform("median")
        reference=median.fillna(parent).fillna(peer.median()).to_numpy()
        ref_type=np.select([median.notna(),parent.notna()],["L2","L1"],default="warehouse")
        anchor=np.where(np.isfinite(short),short,np.where(np.isfinite(mu),mu,reference))
        w1,w4,w8,w52=[weekday(k) for k in (1,4,8,52)]
        base=np.where(np.isfinite(w8),w8,np.where(np.isfinite(w52),w52,np.where(np.isfinite(annual),annual,reference)))
        tier=np.select([gap<0,gap>=28,(recent>=14)&(zero>=.2),count<56,count<328,cv<=.5],
            ["cold","inactive","intermittent","short","partial","stable"],default="variable")
        # Shrink to peer demand only where own history is weak.
        k=np.isfinite(h[-28:]).sum(0)
        pooled=(k*anchor+7*reference)/(k+7)
        rule=np.select([tier=="cold",tier=="inactive",tier=="intermittent",tier=="short",tier=="partial",tier=="variable"],
            [reference,.5*base+.5*reference,sba(h),pooled,.5*base+.5*anchor,np.where(np.isfinite(w4),w4,anchor)],default=base)
        scale=np.maximum(1,np.where(recent>=7,mu,pooled))
        d=np.arange(14)[:,None]
        price,disc,avail=[a[:t] for a in aux]
        features=[d%7,d//7,scale,reference/scale,count,recent,gap,cv,zero,
            w1/scale,w4/scale,w8/scale,w52/scale,avg(7)/scale,short/scale,annual/scale,
            np.nanmean(price[-28:],axis=0),np.nanmean(disc[-28:],axis=0),np.nanmean(avail[-28:],axis=0),
            np.nanmean(price[-7:],axis=0)/np.maximum(.01,np.nanmean(price[-56:],axis=0))]
        features.extend(flags[t:t+14,i,None] for i in range(4))
        x=np.column_stack([rep(v).ravel() for v in features]).astype("float32")
    info=pd.DataFrame(dict(unique_id=inv.index,tier=tier,observed364=count,observed56=recent,observed28=k,
          gap_days=gap,zero56=zero,cv364=cv,peer_reference=reference,peer_level=ref_type))
    return x,scale,info,{"W8":base,"recent":rep(anchor),"tier_rule":rule}

def summarize(df,by,candidates):
    records=[]
    for fields,part in df.groupby(by,sort=False):
        if not isinstance(fields,tuple): fields=(fields,)
        for m in candidates:
            e=part[m]-part.actual
            den=part.actual.sum()
            records.append({**dict(zip(by,fields)),"model":m,"rows":len(part),"items":part.unique_id.nunique(),
                "MAE":e.abs().mean(),"WAPE":100*e.abs().sum()/den if den else np.nan,
                "Bias":100*e.sum()/den if den else np.nan})
    return pd.DataFrame(records)

def train():
    inv,y,aux,flags=load()
    start=calendar.get_loc(first)
    blocks=[]; rows=[]; policy=None
    for j in range(-26,28):
        t=start+14*j
        x,scale,info,f=build(t,inv,y,aux,flags)
        if j>=0:
            X=np.concatenate([a for a,b in blocks[-26:]])
            Y=np.concatenate([b for a,b in blocks[-26:]])
            reg=lgb.LGBMRegressor(n_estimators=75,num_leaves=24,min_child_samples=100,learning_rate=.06,
                random_state=42,deterministic=True,force_col_wise=True,n_jobs=4,verbosity=-1)
            reg.fit(X,Y)
            f["tree"]=reg.booster_.predict(x,num_threads=4).reshape(14,-1).clip(0)*scale
            f["blend"]=.5*f["tree"]+.5*f["tier_rule"]
            assert all(np.isfinite(v).all() and (v>=0).all() for v in f.values())
            if j==26:
                # Use validation data only; require 500 observed item-days to make a local decision.
                val=pd.concat(rows,ignore_index=True)
                board=summarize(val,["tier"],models)
                policy={}
                default=summarize(val,["phase"],models).sort_values("WAPE").iloc[0].model
                for tier,part in board.groupby("tier"):
                    winner=part.sort_values("WAPE").iloc[0]
                    policy[tier]=winner.model if winner.rows>=500 and pd.notna(winner.WAPE) else default
                (dest/"policy.json").write_text(json.dumps(dict(thresholds=limits,default=default,policy=policy,
                    validation_end="2024-05-19"),indent=2),encoding="utf8")
                for part in rows:
                    part["chosen"]=part.tier.map(policy).fillna(default)
                    part["forecast"]=np.select([part.chosen.eq(m) for m in models],[part[m] for m in models],default=np.nan)
            if j>=26:
                info["chosen"]=info.tier.map(policy).fillna(default)
                f["forecast"]=np.select([info.chosen.to_numpy()==m for m in models],[f[m] for m in models],default=np.nan)
            if j==27:
                publish(inv,info,f,pd.concat(rows,ignore_index=True),calendar[t:t+14])
                break
            actual=y[t:t+14]
            day,col=np.where(np.isfinite(actual))
            frame=info.iloc[col][["unique_id","tier"]+(["chosen"] if j>=26 else [])].reset_index(drop=True)
            frame["phase"]="validation" if j<26 else "test"
            frame["fold"]=j+1
            frame["date"]=calendar[t+day]
            frame["actual"]=actual[day,col]
            for m,v in f.items(): frame[m]=v[day,col]
            rows.append(frame)
            if j%5==0: print("fold",j+1,len(frame),flush=True)
        target=(y[t:t+14]/scale).ravel()
        ok=np.isfinite(target)
        blocks.append((x[ok],target[ok]))
        if len(blocks)>26: blocks.pop(0)

def publish(inv,info,f,daily,dates):
    # Test roster enters the pipeline here only, after all training and policy selection.
    requested=pd.read_csv(raw/"sales_test.csv",usecols=["warehouse","date","unique_id"],parse_dates=["date"]).query("warehouse==@WH")
    assert not requested.duplicated(keys).any()
    roster=set(requested.unique_id)
    assert roster<=set(inv.index)
    lookup=info.merge(inv.reset_index(),on="unique_id",validate="1:1")
    old=set(pd.read_csv(Path(__file__).resolve().parents[1]/"results/products.csv").unique_id)
    lookup["original113"]=lookup.unique_id.isin(old).astype(int)
    lookup["requested_days"]=lookup.unique_id.map(requested.unique_id.value_counts()).fillna(0).astype(int)
    lookup["review"]=np.select([lookup.tier=="cold",lookup.tier=="inactive",lookup.tier=="short",
        lookup.tier=="intermittent",lookup.observed28<14,lookup.requested_days<14],
        ["无历史，核对同类参考","长期缺行，核实在售","短历史，核实上架","零销量较多，复核订货频率","近期记录稀少","核实可售日期"],default="常规复核")
    dim=lookup[lookup.unique_id.isin(roster)].copy()
    save(dim,"items")
    grid=pd.DataFrame(dict(date=np.repeat(dates,len(inv)),unique_id=np.tile(inv.index,14),
             **{m:v.ravel() for m,v in f.items()}))
    grid=grid[grid.unique_id.isin(roster)].merge(requested[keys].assign(requested=1),on=keys,how="left",validate="1:1")
    grid.requested=grid.requested.fillna(0).astype(int)
    save(grid,"calendar_forecast")
    exact=requested[keys].merge(grid,on=keys,validate="1:1")
    exact["id"]=exact.unique_id.astype(str)+"_"+exact.date.dt.strftime("%Y-%m-%d")
    save(exact[["id","forecast"]].rename(columns={"forecast":"sales_hat"}),"requested")
    save(dim.merge(exact.groupby("unique_id").forecast.sum().rename("requested_units"),on="unique_id")
         .merge(grid.groupby("unique_id").forecast.sum().rename("calendar_units"),on="unique_id"),"review")
    save(pd.DataFrame({"date":calendar[calendar>=first],"weekday":calendar[calendar>=first].dayofweek+1}),"dates")
    save(lookup[["unique_id","name","product_unique_id","warehouse","L1_category_name_en","L2_category_name_en","original113","requested_days"]],"all_items")
    daily["abs_error"]=(daily.forecast-daily.actual).abs()
    daily["error"]=daily.forecast-daily.actual
    daily["in522"]=daily.unique_id.isin(roster).astype(int)
    save(daily,"observed_backtest")
    for scope,data in [("warehouse",daily),("roster",daily[daily.in522==1])]:
        for name,by in [("scores",["phase"]),("segments",["phase","tier"]),("rounds",["phase","fold"])]:
            save(summarize(data,by,models+["forecast"]),scope+"_"+name)
    print(dim.groupby(["tier","chosen"]).size(),flush=True)
    print(pd.read_csv(dest/"warehouse_scores.csv").to_string(index=False))
    print(pd.read_csv(dest/"roster_scores.csv").to_string(index=False))
    print(dim.review.value_counts())

if __name__=="__main__": train()

