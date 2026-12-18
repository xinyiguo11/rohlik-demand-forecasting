"""对导出的表独立复算误差、库存平衡和服务指标，生成数据指纹。"""
from pathlib import Path
import hashlib, os, json
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
D=P/"results"
def get(name): return pd.read_csv(D/(name+".csv"))
def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def verify():
    import sys
    import lightgbm as lgb
    model=lgb.Booster(model_str=(D/"refit_model.txt").read_text(encoding="utf8"))
    assert model.num_trees()==80
    products=get("products")
    assert products.segment.value_counts().to_dict()=={"AX":84,"AY":29}
    ids=set(products.unique_id)
    d=get("predictions")
    assert len(d)==113*378 and not d.duplicated(["unique_id","date"]).any()
    assert set(d.unique_id)==ids
    assert ((pd.to_datetime(d.date)-pd.to_datetime(d.cutoff)).dt.days==d.horizon).all()
    assert d.horizon.between(1,14).all() and d.query("phase=='test'").date.min()=="2024-05-20"
    assert d.query("phase=='validation'").date.max()=="2024-05-19"
    assert d.actual.notna().eq(d.observed).all()
    for phase,file in [("validation","validation"),("test","holdout")]:
        a=d[d.phase==phase]
        for row in get(file).itertuples():
            p=a[row.model]
            assert p.notna().all() and (p>=0).all()
            e=p-a.actual
            assert row.n==e.count() and np.isclose(e.abs().mean(),row.MAE)
            assert np.isclose(100*e.abs().sum()/a.actual.sum(),row.WAPE)
            assert np.isclose(100*e.sum()/a.actual.sum(),row.Bias,atol=1e-5)
    lock=json.loads((D/"locked_choice.json").read_text())
    assert lock["model"]==get("validation").sort_values("WAPE").iloc[0].model
    assert len(get("choices"))==27*113
    sc=get("scenarios").query("scenario=='base'").set_index("policy")
    sensitivity=[]
    for m in sc.index:
        a=get("inventory_"+m)
        assert len(a)==41132 and not a.duplicated(["date","unique_id"]).any()
        assert set(a.unique_id)==ids and a.observed.sum()==36277
        assert np.allclose(a.opening+a.received,a.served+a.expired+a.closing,atol=1e-4)
        assert np.allclose(a.served+a.lost,a.demand,atol=1e-4)
        assert np.allclose(a.groupby("unique_id").order_qty.shift(7).fillna(0).iloc[113:],a.received.iloc[113:],atol=1e-4)
        assert np.isclose(a.cost.sum(),sc.loc[m,"cost"])
        assert np.isclose(a.served.sum()/a.demand.sum()*100,sc.loc[m,"fill_pct"])
        assert np.isclose(a.closing.sum()/364,sc.loc[m,"avg_stock"])
        daily=a.groupby("unique_id")["observed"].transform("sum")
        for lim in [0,328,350]:
            sub=a[daily>=lim]
            sensitivity.append(dict(policy=m,min_days=lim,items=sub.unique_id.nunique(),
                fill=100*sub.served.sum()/sub.demand.sum(),avg_stock=sub.closing.sum()/364,cost=sub.cost.sum()))
    pd.DataFrame(sensitivity).to_csv(D/"coverage_stress.csv",index=False)
    plan=get("next_plan")
    assert len(plan)==113 and plan.unique_id.is_unique and set(plan.unique_id)==ids
    assert np.allclose(plan.proposed,(plan.W8_14d+plan.safety-plan.assumed_onhand-plan.assumed_inbound).clip(lower=0),atol=1e-4)
    nxt=get("next_forecast")
    assert len(nxt)==1582 and not nxt.duplicated(["date","unique_id"]).any()
    assert set(nxt.unique_id)==ids and nxt[["forecast","W8"]].ge(0).all().all()
    raw=Path(os.getenv("ROHLIK_ROOT",P.parent))/"data/raw/rohlik"
    files = [raw/f for f in ["sales_train.csv","inventory.csv","calendar.csv","test_weights.csv"]]
    meta={p.name:fingerprint(p) for p in files}
    (D/"checks.json").write_text(json.dumps(dict(status="PASS",source_sha256=meta,
        scored=int(d.actual.count()),models=len(get("validation")),selected=lock["model"],
        inventory_rows=len(sc)*41132),indent=2),encoding="utf8")
    print("PASS",len(d),len(sc)*41132)
if __name__=="__main__": verify()

