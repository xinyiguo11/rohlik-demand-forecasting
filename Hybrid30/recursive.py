"""One-step residual learners. Never read target-period sales in the recursion."""
from direct import *
import lightgbm as l
import xgboost as x
folds=list(range(end-126,end+1,14))
train=list(range(folds[0]-14,folds[0]-14-32*8,-8))
lags=np.array([1,2,3,4,5,6,7,14,21,28])
def one(t,j,pack,history,net,orders):
    X,s=features(t,j,pack)
    u=t+j
    op=np.where(np.isfinite(o[u]),o[u],pack[3][j%7])
    pr=np.where(np.isfinite(p[u]),p[u],pack[4][j%7])
    eff=pr*(1-np.nan_to_num(d[u]))
    eff=np.where(eff>0,eff,np.nan)
    sales=history[-14:]
    # Price estimators, in original units, then a square-root residual.
    est=sales*net[-14:]/eff
    base=mean(est,0)
    base=np.where(np.isfinite(base),base,mean(sales,0))
    base=np.where(np.isfinite(base),base,s)
    recent=history[-lags]
    ratio=recent*op/np.where(orders[-lags]>0,orders[-lags],np.nan)
    block=np.vstack([recent/s,recent*net[-lags]/eff/s,ratio/s,
        base/s,mean(history[-7:],0)/s,np.nanstd(history[-7:],0)/s]).T
    X=np.column_stack([X,block]).astype('f')
    X[~np.isfinite(X)]=np.nan
    return X,np.sqrt(np.maximum(0,base)),eff,op
def init(t):
    return (y[t-28:t].copy(),p[t-28:t]*(1-d[t-28:t]),o[t-28:t].copy())
def run():
    for batch in read('sales_train',chunksize=150000):load(batch)
    load(req,True)
    xs,ys=[],[]
    for t in train+folds:
        pack=prepare(t)
        X,z,_,_=one(t,0,pack,*init(t))
        if t in folds:
            U,V=np.concatenate(xs),np.concatenate(ys)
            assert np.isfinite(V).all()
            lm=l.train(dict(objective='regression',learning_rate=.08,num_leaves=24,min_data_in_leaf=60,
                num_threads=3,verbosity=-1,force_col_wise=True,seed=42,max_bin=127),l.Dataset(U,label=V),80)
            xm=x.train(dict(objective='reg:squarederror',tree_method='hist',max_bin=128,max_depth=5,
                eta=.08,nthread=3,seed=42),x.DMatrix(U,label=V,nthread=3),80)
            out=[]
            for fn in [lambda f:lm.predict(f,num_threads=3),xm.inplace_predict]:
                h,net,orders=init(t)
                steps=[]
                for j in range(14):
                    f,b,pr,op=one(t,j,pack,h,net,orders)
                    pred=np.maximum(0,b+fn(f))**2
                    assert np.isfinite(pred).all()
                    steps.append(pred)
                    h=np.vstack([h[1:],pred])
                    net=np.vstack([net[1:],pr])
                    orders=np.vstack([orders[1:],op])
                out.append(steps)
            np.savez(P/f'rec{t}.npz',v=np.array(out))
            print(time.strftime('%T'),dates[t],len(V),np.max(out))
        mask=np.isfinite(y[t])
        xs.append(X[mask])
        ys.append((np.sqrt(y[t])-z)[mask])
if __name__=='__main__':run()
