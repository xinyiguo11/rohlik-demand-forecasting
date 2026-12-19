"""Pre-origin demand descriptors, independent of test sales."""
from direct import *
for batch in read('sales_train',chunksize=150000):load(batch)
rows=[]
for t in range(end-42,end+1,14):
    hist=y[t-84:t]
    valid=np.isfinite(hist).sum(0)
    positive=(hist>0).sum(0)
    pos=np.where(hist>0,hist,np.nan)
    adi=valid/np.maximum(positive,1)
    cv2=(np.nanstd(pos,0)/mean(pos,0))**2
    groupname=np.select([valid<42,positive<2,(adi<1.32)&(cv2<.49),adi<1.32,cv2<.49],
        ['limited','rare','smooth','erratic','intermittent'],'lumpy')
    rows.append(pd.DataFrame(dict(t=t,unique_id=inv.index,segment=groupname,observed=valid,positive=positive,cv2=cv2,
        gap=np.where(np.isfinite(y[:t]).any(0),np.isfinite(y[:t][::-1]).argmax(0),-1))))
pd.concat(rows).to_csv(P/'segments.csv',index=False)
