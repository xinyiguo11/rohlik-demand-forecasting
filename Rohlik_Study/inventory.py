"""周日下单，提前 L 个完整销售日，下一日开仓到货；需求未满足即流失。"""
from forecast import *

def evaluate(items,dates,y,start,forecasts,chosen):
    ids = items.unique_id.to_numpy()
    n = len(ids)
    days = 364
    base = np.nanmean(y[start-56:start],axis=0)
    base = np.where(np.isfinite(base),base,np.nanmean(y[start-364:start],axis=0))
    sigma = np.nanstd(y[start-56:start],axis=0)
    sigma = np.where(np.isfinite(sigma),sigma,base)
    truth = y[start:start+days]
    planned = forecasts["W8"][:52].reshape(52,14,n)[:,:7].reshape(days,n)
    # 中性参考只用事前最近 28 个自然日的已记录销量，与参评三种预测分开。
    independent = pd.DataFrame(y[:start+days]).shift().rolling(28,min_periods=1).mean().to_numpy()[start:]
    proxy = np.where(np.isfinite(truth),truth,np.where(np.isfinite(independent),independent,base))
    methods = {"Fixed":np.broadcast_to(base,(52,14,n)), "W8":forecasts["W8"][:52],
               "Selected":forecasts[chosen][:52]}
    def simulate(method, scenario="base", lead=7, life=21, factor=1., z=1.65, lost_cost=3., trace=False):
        demand = proxy.copy()
        if scenario=="missing_w8":
            demand = np.where(np.isfinite(truth),truth,planned)
        elif scenario=="missing_zero":
            demand = np.nan_to_num(truth)
        elif scenario=="missing_fixed":
            demand = np.where(np.isfinite(truth),truth,base)
        elif factor!=1:
            # 按每个商品围绕均值放大波动，非负截断后保持总量。仅作用于事后压力场景。
            center = demand.mean(axis=0)
            d = (center+(demand-center)*factor).clip(0)
            demand = d*(demand.sum(0)/np.maximum(d.sum(0),1e-8))
        stock = np.zeros((life,n))
        stock[-1] = 7*base
        receipts = np.zeros((days+lead+1,n))
        receipts[0] = 3*base
        totals = np.zeros((8,n))
        records = []
        for t in range(days):
            opening = stock.sum(0)
            incoming = receipts[t]
            stock[-1] += incoming
            pipeline = receipts[t+1:t+lead+1].sum(0)
            order = np.zeros(n)
            if t%7==0:
                target = methods[method][t//7,:lead+7].sum(0)+z*sigma*np.sqrt(lead+7)
                order = (target-stock.sum(0)-pipeline).clip(0)
                receipts[t+lead] += order
            # FIFO：按剩余寿命从短到长满足需求。
            before = stock.cumsum(axis=0)-stock
            take = np.minimum(stock,(demand[t]-before).clip(0))
            stock -= take
            served = take.sum(0)
            lost = (demand[t]-served).clip(0)
            waste = stock[0].copy()
            stock[:-1] = stock[1:].copy()
            stock[-1] = 0
            closing = stock.sum(0)
            assert np.allclose(opening+incoming,served+waste+closing,atol=1e-6)
            assert np.allclose(served+lost,demand[t])
            cost = closing*.02+lost*lost_cost+waste+2*(order>1e-8)
            totals += np.array([served,lost,waste,closing,order,lost>1e-7,cost,demand[t]])
            if trace:
                records.append(pd.DataFrame(dict(date=dates[start+t],unique_id=ids,policy=method,
                    observed=np.isfinite(truth[t]).astype(int),demand=demand[t],opening=opening,
                    received=incoming,in_transit=pipeline,order_qty=order,served=served,
                    lost=lost,expired=waste,closing=closing,cost=cost)))
        if trace: save(pd.concat(records),"inventory_"+method)
        served,lost,waste,stock_sum,orders,short,cost,total = totals.sum(axis=1)
        return dict(scenario=scenario,policy=method,lead=lead,life=life,z=z,lost_cost=lost_cost,
            volatility=factor,fill_pct=100*served/total,short_item_days=int(short),short_pct=100*short/(days*n),
            avg_stock=stock_sum/days,lost=lost,expired=waste,ordered=orders,cost=cost,
            end_stock=closing.sum(),end_pipeline=receipts[days:].sum())
    scenarios = dict(base={},lead3=dict(lead=3),life10=dict(life=10),volatile=dict(factor=1.4),
        missing_w8={},missing_zero={},missing_fixed={},low_penalty=dict(lost_cost=1.),high_penalty=dict(lost_cost=6.))
    table = pd.DataFrame([simulate(m,s,trace=s=="base",**kw) for s,kw in scenarios.items() for m in methods])
    save(table,"scenarios")
    grid = pd.DataFrame([simulate(m,z=z) for m in methods for z in [0,.5,1,1.65,2,2.5,3,4]])
    save(grid,"service_grid")
    return table

