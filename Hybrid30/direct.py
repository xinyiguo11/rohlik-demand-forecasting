import os, sys, time, warnings
from pathlib import Path
P=Path(__file__).resolve().parent
os.environ['OMP_NUM_THREADS']='4'
import numpy as np,pandas as pd
warnings.filterwarnings('ignore',category=RuntimeWarning)
data=Path(os.getenv('ROHLIK_DATA',P.parent/'data'/'raw'/'rohlik'))
read=lambda k,**kw:pd.read_csv(data/(k+'.csv'),**kw)
inv=read('inventory').sort_values('unique_id').set_index('unique_id',verify_integrity=True)
n=len(inv)
dates=pd.date_range('2022-01-01','2024-06-16')
end=len(dates)-14
wh,g1,g2,g3=[pd.factorize(inv[c])[0] for c in ['warehouse','L1_category_name_en','L2_category_name_en','L3_category_name_en']]
grp=pd.factorize(pd.MultiIndex.from_arrays([wh,g2]))[0]
y,p,d,a,o=np.full((5,len(dates),n),np.nan,'f')
req=read('sales_test')
def load(b,test=False):
    i=inv.index.get_indexer(b.unique_id)
    t=dates.get_indexer(pd.to_datetime(b.date))
    assert i.min()>=0 and (inv.warehouse.values[i]==b.warehouse.values).all()
    assert (t>=end).all() if test else (t<end).all()
    m=t>=0
    k=t[m],i[m]
    if not test:
        y[k]=b.sales.values[m]
        a[k]=b.availability.values[m]
    p[k]=b.sell_price_main.values[m]
    d[k]=b.filter(regex='_discount$').max(axis=1).values[m]
    o[k]=b.total_orders.values[m]
cal=read('calendar').set_index(['warehouse','date'])
def group(x,key=grp,med=False):
    s=pd.Series(x).groupby(key)
    return s.transform('median' if med else 'mean').values
mean=np.nanmean
def prepare(t):
    h=y[t-364:t]
    m=mean(h[-56:],0)
    ref=group(m,med=True)
    scale=np.maximum(1,np.where(np.isfinite(m),m,np.where(np.isfinite(ref),ref,group(m,wh,True))))
    def wk(x,k):return mean(x[t-k*7:t].reshape(k,7,n),0)
    price,disc,av=[mean(x[t-28:t],0) for x in [p,d,a]]
    cnt=np.bincount(grp,np.isfinite(av))[grp]-np.isfinite(av)
    peer=(np.bincount(grp,np.nan_to_num(av))[grp]-np.nan_to_num(av))/np.where(cnt>0,cnt,np.nan)
    base=[wh,g1,g2,g3,scale,price,disc,av,peer,price/group(price),disc-group(disc),
          np.isfinite(h).sum(0),np.where(np.isfinite(h).any(0),np.isfinite(h[::-1]).argmax(0),365),
          np.nanstd(h[-56:],0)/scale,*[mean(h[-k:],0)/scale for k in (7,14,28,91,364)]]
    return scale,base,[wk(y,k)/scale for k in (1,2,4,8,26,52)],wk(o,12),wk(p,4),mean(o[t-56:t],0)
def features(t,j,pack):
    s,b,w,ordwk,prwk,avg=pack
    u=t+j
    r=j%7
    order=np.where(np.isfinite(o[u]),o[u],ordwk[r])
    price=np.where(np.isfinite(p[u]),p[u],prwk[r])
    disc=np.nan_to_num(d[u])
    # historical mean encoding for order level, and matching promotion status
    hist=y[t-84:t]
    ratio=order/np.maximum(avg,1)
    bins=[.8,.95,1.05,1.2]
    match=np.digitize(o[t-84:t]/np.maximum(avg,1),bins)==np.digitize(ratio,bins)
    enc=mean(np.where(match & np.isfinite(o[t-84:t]),hist,np.nan),0)/s
    promo=mean(np.where((d[t-84:t]>0)==(disc>0),hist,np.nan),0)/s
    dt=dates[u]
    c=cal.reindex([(z,str(dt.date())) for z in pd.unique(inv.warehouse)])
    cols=[c[f].values[wh] for f in ['holiday','shops_closed','winter_school_holidays','school_holidays']]
    x=np.column_stack(b+[z[r] for z in w]+[order,ratio,order/ordwk[r],enc,promo,price,disc,
       price/np.maximum(.01,b[5]),price/group(price),disc-group(disc),y[u-364]/s,
       np.full(n,dt.dayofweek),np.full(n,dt.month),*cols]).astype('f')
    x[~np.isfinite(x)]=np.nan
    return x,s
def run():
    mode=sys.argv[1]
    if mode=="A":import lightgbm as l
    else:import xgboost as x
    print(l.__version__ if mode=="A" else x.__version__,np.__version__,pd.__version__)
    for b in read('sales_train',chunksize=150000):load(b)
    load(req,True)
    folds=list(range(end-126,end+1,14))
    train=list(range(folds[0]-14,folds[0]-14-32*8,-8))
    packs={t:prepare(t) for t in train+folds}
    print('data ready')
    for j in range(14):
        path=P/f'{mode}{j+1:02}.npz'
        if path.exists():continue
        xs,ys=[],[]
        pred=[]
        for t in train+folds:
            X,s=features(t,j,packs[t])
            if t in folds:
                A=np.concatenate(xs)
                Y=np.concatenate(ys)
                assert np.isfinite(Y).all()
                if mode=="A":
                    lm=l.train(dict(objective='regression',learning_rate=.08,num_leaves=24,min_data_in_leaf=60,
                    num_threads=3,verbosity=-1,force_col_wise=True,seed=42,max_bin=127),l.Dataset(A,label=Y),80)
                    pa=lm.predict(X,num_threads=3).clip(0)*s
                else:
                    xm=x.train(dict(objective='reg:squarederror',tree_method='hist',max_bin=128,max_depth=5,
                   eta=.08,nthread=3,seed=42),x.DMatrix(A,label=Y,nthread=3),80)
                    pa=xm.inplace_predict(X).clip(0)*s
                pred.append(np.stack([pa,y[t+j]]))
                print(time.strftime('%T'),j+1,t,len(Y))
            target=y[t+j]/s
            mask=np.isfinite(target)
            xs.append(X[mask])
            ys.append(target[mask])
        np.savez(path,v=np.array(pred))
if __name__=='__main__':run()
