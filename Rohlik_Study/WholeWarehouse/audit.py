from pathlib import Path
"""Reconcile segmentation, historical outcomes and every requested key with local CSVs."""
from warehouse import dest,raw,root,keys,models,WH,save
import json
import pandas as pd
import numpy as np

def audit():
    read=lambda n:pd.read_csv(dest/(n+".csv"))
    items=read("items")
    grid=read("calendar_forecast")
    roster=read("requested")
    back=read("observed_backtest")
    targets=pd.read_csv(raw/"sales_test.csv",usecols=["warehouse","unique_id","date"]).query("warehouse==@WH")
    assert len(items)==522 and items.unique_id.is_unique and items.original113.sum()==101
    assert len(grid)==7308 and not grid.duplicated(keys).any() and grid.groupby("unique_id").size().eq(14).all()
    assert grid.date.min()=="2024-06-03" and grid.date.max()=="2024-06-16"
    assert len(roster)==len(targets)==6576 and roster.id.is_unique
    check=targets.merge(grid,on=keys,validate="1:1")
    assert len(check)==len(targets)==grid.requested.sum() and check.requested.eq(1).all()
    check["id"]=check.unique_id.astype(str)+"_"+check.date
    assert set(check.id)==set(roster.id)
    assert np.allclose(check.forecast,check.id.map(roster.set_index("id").sales_hat))
    assert not back.duplicated(keys).any()
    cfg=json.loads((dest/"policy.json").read_text(encoding="utf8"))
    for df in [grid.merge(items[["unique_id","chosen","tier"]],on="unique_id",validate="m:1"),back]:
        assert np.isfinite(df[models+["forecast"]]).all().all() and df[models+["forecast"]].ge(0).all().all()
        assert df.tier.map(cfg["policy"]).fillna(cfg["default"]).eq(df.chosen).all()
        for m in models:
            v=df.loc[df.chosen==m]
            assert np.allclose(v.forecast,v[m])
    assert back.query("phase=='validation'").date.max()==cfg["validation_end"]
    assert back.query("phase=='test'").date.min()=="2024-05-20" and back.date.max()=="2024-06-02"
    assert set(back.fold)==set(range(1,28))
    for scope,d in [("warehouse",back),("roster",back[back.in522==1])]:
        for r in read(scope+"_scores").itertuples():
            a=d[d.phase==r.phase]
            e=a[r.model]-a.actual
            assert r.rows==len(a) and np.isclose(r.WAPE,100*e.abs().sum()/a.actual.sum())
            assert np.isclose(r.Bias,100*e.sum()/a.actual.sum())
    # Show exactly how the former 113-product filter affected this roster.
    legacy=pd.read_csv(Path(__file__).resolve().parents[1]/"results/classification.csv")
    dim=read("review").merge(legacy[["unique_id","observed_days","segment"]].rename(columns={"observed_days":"old_days","segment":"old_segment"}),on="unique_id",how="left",validate="1:1")
    dim["previous_group"]=np.select([dim.original113==1,dim.old_days.isna(),dim.old_days<328],
        ["原样本内","旧窗口未出现","旧窗口记录不足"],default="旧窗口达标但未选中")
    obs=back.query("phase=='test' and in522==1")
    item_test=obs.groupby("unique_id").agg(test_days=("actual","size"),test_actual=("actual","sum"),test_abs_error=("abs_error","sum"))
    dim=dim.join(item_test,on="unique_id")
    dim.test_days=dim.test_days.fillna(0).astype(int)
    dim["test_wape_pct"]=100*dim.test_abs_error/dim.test_actual.replace(0,np.nan)
    assert len(dim)==522 and dim.test_days.sum()==6528
    save(dim.sort_values(["gap_days","unique_id"],ascending=[False,True]),"planning_list")
    t=dim.groupby("previous_group").agg(items=("unique_id","size"),days=("requested_days","sum"),
       scored_items=("test_days",lambda x:(x>0).sum()),actual=("test_actual","sum"),abs_error=("test_abs_error","sum"))
    t["test_wape_pct"]=100*t.abs_error/t.actual
    save(t.reset_index(),"scope_bridge")
    print(t.to_string())
    print(dim[dim.tier=="inactive"][["unique_id","name","gap_days","observed364","requested_days"]].to_string(index=False))
    print(dim.groupby("tier").requested_days.sum())
    print(pd.crosstab(dim.previous_group,dim.tier))
    (dest/"checks.json").write_text(json.dumps(dict(status="PASS",requested=len(roster),calendar=len(grid),items=len(dim),
        historical=len(back),extra=len(grid)-len(roster),scored_test_items=int((dim.test_days>0).sum())),indent=2),encoding="utf8")
if __name__=="__main__": audit()

