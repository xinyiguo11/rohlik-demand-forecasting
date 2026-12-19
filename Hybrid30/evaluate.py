from direct import P,np,pd,inv,n,req,end,dates,read
folds=list(range(end-126,end+1,14))
def stack(mode):
    return np.stack([np.load(P/f'{mode}{h:02}.npz')['v'] for h in range(1,15)]).astype(float)
a,b=stack('A'),stack('B')
assert np.allclose(a[:,:,1],b[:,:,1],equal_nan=True)
y=a[:,:,1]
assert np.isnan(y[:,9]).all()
l,x=a[:,:,0],b[:,:,0]
c,d=np.stack([np.load(P/f'rec{t}.npz')['v'] for t in folds],axis=2)
assert np.isfinite(l+x+c+d).all() and min(i.min() for i in (l,x,c,d))>=0
def fit(left,right):
    grid=sorted(range(101),key=lambda v:abs(v-50))
    def learn(j):
        z=y[j,:6]
        r=right[j,:6]
        delta=left[j,:6]-r
        return min(grid,key=lambda k:np.nansum(abs(z-(r+delta*k/100))))/100
    return np.array([learn(j) for j in range(14)])[:,None,None]
A=(l+x)/2
R=(c+d)/2
wb=fit(l,x)
wf=fit(A,R)
models=dict(A=A,B=x+wb*(l-x),C=c,D=d,E=(A+R)/2,F=R+wf*(A-R))
def save(df,name):
    df.to_csv(P/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.12g')
save(pd.DataFrame(dict(h=range(1,15),B_lightgbm=wb.ravel(),F_direct=wf.ravel(),F_recursive=1-wf.ravel())),'weights')
segments=pd.read_csv(P/'segments.csv')
frames=[]
for i,t in enumerate(folds):
    f=pd.DataFrame(dict(unique_id=np.tile(inv.index,14),warehouse=np.tile(inv.warehouse,14),
       date=np.repeat(dates[t:t+14].strftime('%Y-%m-%d'),n),h=np.repeat(np.arange(1,15),n),
       actual=y[:,i].ravel(),direct_lgb=l[:,i].ravel(),direct_xgb=x[:,i].ravel(),origin=str(dates[t].date()),
       **{k:v[:,i].ravel() for k,v in models.items()}))
    if i>=6:f=f.merge(segments.loc[segments.t==t,['unique_id','segment','gap']],on='unique_id',validate='m:1')
    if i<9:frames.append(f.dropna(subset=['actual']).copy())
def score(g,name):
    den=g.actual.sum()
    z={m:100*(g[m]-g.actual).abs().sum()/den if den else np.nan for m in models}
    return dict(scope=name,rows=len(g),sales=den,**z,F_minus_B=z['F']-z['B'],F_minus_E=z['F']-z['E'],
        **{'bias_'+m:100*(g[m]-g.actual).sum()/den if den else np.nan for m in models})
v=pd.concat(frames[:6])
test=pd.concat(frames[6:])
scores=pd.DataFrame([score(v,'calibration'),score(test,'test')]+[score(g,g.origin.iloc[0]) for g in frames[6:]])
print(scores.round(5).to_string(index=False))
save(scores,'scores')
test['period']=pd.cut(test.h,[0,3,7,14],labels=['01-03','04-07','08-14'])
for key in ['warehouse','segment','period','h','date']:
    df=pd.DataFrame([score(g,k) for k,g in test.groupby(key,observed=True)])
    save(df,'by_'+key)
    if key not in ['h','date']:print(df.iloc[:,:11].round(4).to_string(index=False))
save(pd.concat(frames),'backtest')
keys=['unique_id','warehouse','date']
f=f.merge(req[keys].assign(official=1),how='left',validate='1:1')
f.official=f.official.fillna(0).astype(int)
f=f.drop(columns='actual').merge(inv.reset_index()[['unique_id','product_unique_id','name']],validate='m:1')
assert len(f)==76048 and f.groupby('unique_id').date.nunique().eq(14).all()
assert f.official.sum()==len(req)==47021 and f.warehouse.nunique()==7
save(f,'all_14d')
f['id']=f.unique_id.astype(str)+'_'+f.date
sub=read('solution',usecols=['id']).merge(f[f.official==1][['id']+list(models)],how='left',validate='1:1')
assert len(sub)==47021 and not sub.isna().any().any()
for m in models:save(sub[['id',m]].rename(columns={m:'sales_hat'}),'submission_'+m)
print('PASS',wf.ravel())
