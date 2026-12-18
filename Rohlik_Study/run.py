"""运行入口，重算 SQL、模型、独立测试、库存模拟及报告。"""
from forecast import *
from inventory import evaluate

def publish(items,dates,y,w,start,chosen,forecasts,raw):
    ids = items.unique_id.to_numpy()
    truth = y[start:start+378].reshape(27,14,-1)
    test = pd.DataFrame([dict(model=m,**score(truth[-1],p[52],w)) for m,p in forecasts.items()])
    save(test,"holdout")
    print(test.to_string(index=False))
    details=[]; rounds=[]; split=[]; product=[]
    for j in range(27):
        t = start+14*j
        phase = "test" if j==26 else "validation"
        d = pd.DataFrame(dict(date=np.repeat(dates[t:t+14],len(ids)),unique_id=np.tile(ids,14),
            cutoff=dates[t-1],phase=phase,fold=j+1,horizon=np.repeat(np.arange(1,15),len(ids)),
            actual=truth[j].ravel(),observed=np.isfinite(truth[j]).ravel().astype(int)))
        for m,p in forecasts.items():
            d[m] = p[2*j].ravel()
            rounds.append(dict(phase=phase,fold=j+1,model=m,**score(truth[j],p[2*j],w)))
        d["error"] = d[chosen]-d.actual
        d["abs_error"] = d.error.abs()
        d["fallback8"] = (~np.isfinite(raw[2*j,2])).ravel().astype(int)
        details.append(d)
    daily = pd.concat(details)
    assert not daily.duplicated(["unique_id","date"]).any()
    save(daily,"predictions")
    save(pd.DataFrame(rounds),"rounds")
    for phase,idx in [("validation",slice(0,26)),("test",slice(26,27))]:
        for m,p in forecasts.items():
            a,b=truth[idx],p[::2][idx]
            for g in ["AX","AY"]:
                mask = items.segment.eq(g).values
                split.append(dict(phase=phase,segment=g,model=m,**score(a[:,:,mask],b[:,:,mask],w[mask])))
            if m in [chosen,"W8","SES"]:
                for i,key in enumerate(ids):
                    product.append(dict(phase=phase,unique_id=key,model=m,**score(a[:,:,i],b[:,:,i],w[i])))
    save(pd.DataFrame(split),"segments")
    save(pd.DataFrame(product),"product_scores")
    save(pd.DataFrame([dict(weeks=k,raw_coverage=np.isfinite(raw[:52:2,i]).mean()*100,
        fallback_count=(~np.isfinite(raw[:52:2,i])).sum()) for i,k in enumerate(W)]),"fallback")
    # 例外清单在测试期结束后生成，不反向进入预测。
    diag = pd.DataFrame(product).query("phase=='test' and model==@chosen").merge(items[["unique_id","name","segment"]],validate="1:1")
    diag["reason"] = np.select([diag.n<10,diag.WAPE>35,diag.Bias.abs()>15],
        ["核对缺行及商品状态","复查大误差","复查系统偏差"],default="正常")
    save(diag.sort_values(["n","WAPE"],ascending=[True,False]),"review")
    save(pd.DataFrame(columns=["cutoff","unique_id","target_date","original","override","reason","owner","approved_at"]),"override_template")
    return evaluate(items,dates,y,start,forecasts,chosen)

if __name__=="__main__":
    items,dates,y,w,out,chosen,start=run()
    forecasts={m:np.array([b["f"][m] for b in out]) for m in out[0]["f"]}
    publish(items,dates,y,w,start,chosen,forecasts,np.array([b["raw"] for b in out]))
    from check import verify
    verify()
    print("Finished",OUT)

