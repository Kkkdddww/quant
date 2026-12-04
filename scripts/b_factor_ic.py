"""B-US 팩터 진단: 월별 IC(순위 상관)와 상·하위 20% 초과수익. python3 scripts/b_factor_ic.py"""
import sys, logging; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))); logging.disable(logging.CRITICAL)
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from quant.config import load_config, trend_universe
from quant.data.prices import load_prices, load_stock_panel
from quant.data.universe import all_tickers, load_membership_changes, membership_matrix
from quant.portfolio.stock_select import eligible_mask
from quant.signals import factors_price as F
cfg=load_config(); ch=load_membership_changes(); tk=all_tickers(ch,"2000-01-01")
close,vol=load_stock_panel(tk,"1999-01-01","data/cache"); keep=close.columns[close.notna().any()]; close,vol=close[keep],vol[keep]
spy=load_prices(["SPY"],"2000-01-01","data/cache")["SPY"]; idx=close.index.intersection(spy.index); close,vol,spy=close.loc[idx],vol.loc[idx],spy.loc[idx]
member=membership_matrix(idx,ch).reindex(columns=close.columns,fill_value=False)
me=F.month_ends(idx); me=me[me>="2004-01-01"]; mask=eligible_mask(close,vol,member,me)
rets=close.pct_change(fill_method=None); beta,ivol=F.rolling_beta_ivol(rets,spy.pct_change())
facs={"mom":F.momentum_12_1(close,me),"rmom":F.residual_momentum(close,spy,me),"-beta":-beta.reindex(me),"-ivol":-ivol.reindex(me)}
# next-month return: from next trading day after me (execution lag) to next me+1day
px=close
nxt_start=[idx[idx.searchsorted(d)+1] if idx.searchsorted(d)+1<len(idx) else d for d in me]
fwd=pd.DataFrame(index=me,columns=close.columns,dtype=float)
for i in range(len(me)-1):
    a=nxt_start[i]; b=nxt_start[i+1]
    fwd.iloc[i]=(px.loc[b]/px.loc[a]-1).values
fwd=fwd.where(mask)
for name,f in facs.items():
    f=f.where(mask)
    ic=f.rank(axis=1).corrwith(fwd.rank(axis=1),axis=1)
    q=f.rank(axis=1,pct=True)
    top=fwd.where(q>0.8).mean(1); bot=fwd.where(q<=0.2).mean(1); allm=fwd.mean(1)
    for per,sl in [("2005-15",slice("2005","2015")),("2016-26",slice("2016","2026"))]:
        print(f"{name:6s} {per} IC {ic[sl].mean():+.3f} t {ic[sl].mean()/ic[sl].std()*np.sqrt(ic[sl].count()):+.2f} | top-ew {((top-allm)[sl].mean()*12):+.3f}/yr  bot-ew {((bot-allm)[sl].mean()*12):+.3f}/yr")
