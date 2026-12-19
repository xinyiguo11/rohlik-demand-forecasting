from direct import P,pd,np,read
get=lambda k:pd.read_csv(P/(k+'.csv'),low_memory=False)
w=get('weights').set_index('h')
hist=get('backtest')
future=get('all_14d')
scores=get('scores').set_index('scope')
methods=list('ABCDEF')
for df in [hist,future]:
    assert not df.duplicated(['unique_id','date']).any()
    assert np.isfinite(df[methods]).all().all() and df[methods].min().min()>=0
    assert np.allclose(df.A,(df.direct_lgb+df.direct_xgb)/2)
    assert np.allclose(df.B,df.direct_xgb+df.h.map(w.B_lightgbm)*(df.direct_lgb-df.direct_xgb))
    r=(df.C+df.D)/2
    assert np.allclose(df.E,(df.A+r)/2)
    assert np.allclose(df.F,r+df.h.map(w.F_direct)*(df.A-r))
    assert ((pd.to_datetime(df.date)-pd.to_datetime(df.origin)).dt.days==df.h-1).all()
assert hist.origin.nunique()==9 and future.origin.unique().tolist()==['2024-06-03']
assert future.warehouse.nunique()==7 and future.unique_id.nunique()==5432
assert future.groupby('unique_id').size().eq(14).all()
cal=hist.loc[hist.date<'2024-04-22']
test=hist.loc[hist.date>='2024-04-22']
assert cal.date.nunique()==84 and test.date.nunique()==42
for h,g in cal.groupby('h'):
    R=(g.C+g.D)/2
    for pred,left,right in [(g.F,g.A,R),(g.B,g.direct_lgb,g.direct_xgb)]:
        loss=(pred-g.actual).abs().sum()
        assert all(loss<=(right+(left-right)*k/100-g.actual).abs().sum()+1e-4 for k in range(101))
key=future.unique_id.astype(str)+'_'+future.date
tmpl=read('solution').id
assert set(key[future.official==1])==set(tmpl)
for m in methods:
    s=get('submission_'+m)
    assert s.id.equals(tmpl) and np.allclose(s.sales_hat,future.set_index(key).loc[tmpl,m])
    for name,g in [('test',test),('calibration',cal),*test.groupby('origin')]:
        assert np.isclose(100*(g.actual-g[m]).abs().sum()/g.actual.sum(),scores.loc[name,m])
for m in ['A','B','E']:
    z=(test[m]-test.actual).abs()-(test.F-test.actual).abs()
    print('F vs',m,'error saved',round(z.sum(),2),'days won',(z.groupby(test.date).sum()>1e-6).sum())
print('PASS',len(future),len(tmpl),len(test))
