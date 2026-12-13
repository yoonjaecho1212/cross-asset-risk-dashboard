"""Regression tests for calculation blocks in the actual dashboard source.

Runs without importing Streamlit or plotting libraries. SciPy is used when
available; otherwise exact df=1/2 chi-square survival formulas are used and
reported. This is not a full Streamlit runtime or dependency-install test.
"""
import ast
import math
import os
from pathlib import Path
from statistics import NormalDist
import tempfile
import unittest
import numpy as np
import pandas as pd
import exchange_calendars as xcals

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('AUDIT_DASHBOARD', ROOT / 'dashboard.py'))
TREE = ast.parse(SOURCE.read_text())
try:
    from scipy.special import xlogy
    from scipy.stats import chi2, norm
    BACKEND = 'SciPy'
except ImportError:
    def xlogy(x, y):
        return 0.0 if x == 0 else x * math.log(y)
    class chi2:
        @staticmethod
        def sf(x, df):
            if math.isnan(x): return math.nan
            return math.erfc(math.sqrt(max(0,x)/2)) if df == 1 else math.exp(-max(0,x)/2)
    class norm:
        @staticmethod
        def ppf(p): return NormalDist().inv_cdf(p)
    BACKEND = 'closed-form chi-square df=1/2; statistics.NormalDist'

class Stopped(Exception): pass
class UI:
    def error(self, *args): pass
    def stop(self): raise Stopped()

def env():
    return dict(pd=pd,np=np,xlogy=xlogy,chi2=chi2,norm=norm,st=UI(),xcals=xcals)

def execute(nodes, ns):
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),ns)
    return ns

def assign_name(node):
    if isinstance(node, ast.Assign):
        return node.targets[0].id if isinstance(node.targets[0],ast.Name) else None

def block(start, end):
    nodes=TREE.body
    a=next(i for i,n in enumerate(nodes) if assign_name(n)==start)
    b=next(i for i,n in enumerate(nodes[a+1:],a+1) if assign_name(n)==end)
    return nodes[a:b]

def function(name):
    node=next(n for n in ast.walk(TREE) if isinstance(n,ast.FunctionDef) and n.name==name)
    return execute([node],env())[name]

def forecast(r):
    withnode=next(n for n in TREE.body if isinstance(n,ast.With) and ast.unparse(n.items[0].context_expr)=='tab_validation')
    nodes=withnode.body
    hist=next(n for n in nodes if assign_name(n)=='rolling_var_95')
    a=next(i for i,n in enumerate(nodes) if assign_name(n)=='ewma_lambda')
    b=next(i for i,n in enumerate(nodes) if assign_name(n)=='ewma_comparison')
    return execute([hist]+nodes[a:b],dict(env(),portfolio_returns=r))

def price_validation(prices, r):
    start=next(i for i,n in enumerate(TREE.body) if isinstance(n,ast.Try) and 'etf_prices.csv' in ast.unparse(n))
    end=next(i for i,n in enumerate(TREE.body[start:],start) if isinstance(n,ast.With))
    with tempfile.TemporaryDirectory() as d:
        prices.to_csv(Path(d)/'etf_prices.csv')
        old=os.getcwd()
        try:
            os.chdir(d)
            return execute(TREE.body[start:end],dict(env(),returns=r,required_etfs=list(r.columns)))
        finally: os.chdir(old)

class RiskAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=pd.read_csv(ROOT/'etf_returns.csv',index_col=0,parse_dates=True)
        cls.p=pd.read_csv(ROOT/'etf_prices.csv',index_col=0,parse_dates=True)
        cls.w=pd.Series(dict(SPY=.3,QQQ=.2,TLT=.2,GLD=.15,USO=.1,UUP=.05))
        cls.ret=cls.r@cls.w.reindex(cls.r.columns)

    def test_standalone_calculations(self):
        import contextlib, io
        tree=ast.parse((ROOT/'risk_analysis.py').read_text())
        nodes=[n for n in tree.body if isinstance(n,(ast.Assign,ast.FunctionDef))]
        main=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name=='main')
        end=next(i for i,n in enumerate(main.body) if isinstance(n,ast.Expr) and ast.unparse(n).startswith('plt.figure('))
        main.body=main.body[:end]
        main.body.append(ast.parse("return portfolio_vol, portfolio_mdd, kupiec_p, ind_p").body[0])
        ast.fix_missing_locations(main)
        ns=execute(nodes,dict(env(),Path=Path))
        with tempfile.TemporaryDirectory() as d:
            self.p.to_csv(Path(d)/'etf_prices.csv');self.r.to_csv(Path(d)/'etf_returns.csv')
            old=os.getcwd()
            try:
                os.chdir(d)
                with contextlib.redirect_stdout(io.StringIO()): values=ns['main']()
            finally:os.chdir(old)
        self.assertAlmostEqual(values[0],.11924138056159916)
        self.assertAlmostEqual(values[1],-.19118706386892748)
        self.assertAlmostEqual(values[2],.976879,places=5)
        self.assertAlmostEqual(values[3],.135989,places=4)

    def test_return_generator_rejects_invalid_dates(self):
        import runpy, contextlib, io
        p=self.p.copy();p.index=p.index.astype(str);p.index=['not-a-date']+list(p.index[1:])
        with tempfile.TemporaryDirectory() as d:
            p.to_csv(Path(d)/'etf_prices.csv');old=os.getcwd()
            try:
                os.chdir(d)
                with self.assertRaises(ValueError),contextlib.redirect_stdout(io.StringIO()):
                    runpy.run_path(str(ROOT/'calculate_returns.py'))
                self.assertFalse((Path(d)/'etf_returns.csv').exists())
            finally:os.chdir(old)

    def test_snapshot_consistency(self):
        self.assertEqual(len(self.p),1255);self.assertEqual(len(self.r),1254)
        self.assertTrue(self.r.index.equals(self.p.index[1:]))
        self.assertTrue(np.isfinite(self.p).all().all())
        self.assertTrue((self.p>0).all().all())
        np.testing.assert_allclose(self.r,self.p.pct_change(fill_method=None).iloc[1:],atol=1e-12,rtol=0)
        c=pd.read_csv(ROOT/'etf_correlation.csv',index_col=0)
        np.testing.assert_allclose(
    c,
    self.r.corr().loc[c.index, c.columns],
    atol=1e-12,
    rtol=0
)
        price_validation(self.p,self.r)

    def test_price_mismatch_rejected(self):
        r=self.r.copy();r.iloc[10,0]+=.001
        with self.assertRaises(Stopped):price_validation(self.p,r)

    def test_date_coverage_rejected(self):
        with self.assertRaises(Stopped):price_validation(self.p.iloc[1:],self.r)

    def test_missing_nyse_session_rejected_even_when_csvs_agree(self):
        missing_day = pd.Timestamp("2024-01-03")
        self.assertIn(missing_day, self.p.index)
        self.assertIn(missing_day, self.r.index)
        p = self.p.drop(missing_day)
        r = p.pct_change(fill_method=None).iloc[1:]
        self.assertTrue(r.index.equals(p.index[1:]))
        with self.assertRaises(Stopped):
            price_validation(p, r)

    def test_nyse_holiday_is_not_treated_as_missing_session(self):
        self.assertNotIn(pd.Timestamp("2024-01-01"), self.p.index)
        price_validation(self.p, self.r)

    def test_slider_defaults_have_single_state_source(self):
        source = SOURCE.read_text()
        self.assertIn('st.session_state.setdefault(f"weight_{etf}"', source)
        self.assertIn('on_click=reset_portfolio_weights', source)
        self.assertNotIn('value=int(default_weight * 100)', source)

    def test_quality_table_result_values_are_strings(self):
        source = SOURCE.read_text()
        self.assertIn('str(extreme_returns)', source)

    def test_negative_prices_rejected_even_if_returns_match(self):
        with self.assertRaises(Stopped):price_validation(-self.p,self.r)

    def test_drawdown_includes_initial_capital(self):
        ns=execute(block('portfolio_wealth','var_95'),dict(env(),portfolio_returns=pd.Series([-.1,-.1])))
        self.assertAlmostEqual(ns['portfolio_mdd'],-.19)

    def test_base_tail_and_risk_contribution(self):
        ns=execute(block('portfolio_returns','risk_free_rate'),dict(env(),returns=self.r,weights=self.w.to_dict(),required_etfs=list(self.r.columns)))
        self.assertAlmostEqual(ns['portfolio_vol'],.11924138056159916)
        self.assertAlmostEqual(ns['risk_contribution'].sum(),ns['portfolio_vol'])
        self.assertAlmostEqual(ns['risk_contribution_pct'].sum(),100)
        # Independent finite difference of portfolio volatility validates Euler derivatives.
        cov=self.r.cov()*252;w=self.w.reindex(cov.columns).to_numpy();c=cov.to_numpy()
        for i in range(6):
            delta=np.zeros(6);delta[i]=1e-6
            derivative=(math.sqrt((w+delta)@c@(w+delta))-math.sqrt((w-delta)@c@(w-delta)))/2e-6
            self.assertAlmostEqual(derivative,ns['marginal_risk'].iloc[i],places=8)
        nodes=[n for n in TREE.body if assign_name(n) in ['var_95','var_threshold_95','es_95','var_99','var_threshold_99','es_99']]
        execute(nodes,dict_ns:=dict(env(),portfolio_returns=self.ret))
        self.assertAlmostEqual(dict_ns['var_95'],.011608636379434652)
        self.assertAlmostEqual(dict_ns['es_95'],.016913508004908397)
        self.assertGreaterEqual(dict_ns['es_99'],dict_ns['var_99'])

    def test_forecast_no_lookahead(self):
        a=forecast(self.ret);changed=self.ret.copy();changed.iloc[600:]=.5
        b=forecast(changed)
        for key in ['rolling_var_95','ewma_var_95']:
            pd.testing.assert_series_equal(a[key].iloc[:601],b[key].iloc[:601])
        self.assertEqual(a['ewma_var_95'].first_valid_index(),self.ret.index[250])
        self.assertAlmostEqual(a['rolling_var_95'].iloc[250],self.ret.iloc[:250].quantile(.05))
        self.assertAlmostEqual(a['ewma_variance'].iloc[251],.94*self.ret.iloc[:250].var()+.06*self.ret.iloc[250]**2)

    def test_backtest_counts_and_pvalues(self):
        f=forecast(self.ret);kupiec=function('kupiec_test');ind=function('christoffersen_independence')
        for threshold,expected_p in [(-f['rolling_var_95'],.135989), (f['ewma_var_95'],.742337)]:
            e=self.ret.iloc[250:] < -threshold.iloc[250:]
            self.assertEqual(len(e),1004);self.assertEqual(e.sum(),50)
            lr,p=kupiec(int(e.sum()),len(e));self.assertAlmostEqual(p,.976879,places=5)
            ilr,ip=ind(e);self.assertAlmostEqual(ip,expected_p,places=4)
            self.assertTrue(0<=chi2.sf(lr+ilr,2)<=1)

    def test_independence_absent_states_is_unavailable(self):
        fn=function('christoffersen_independence')
        for e in [[],[0],[0]*20,[1]*20,[0]*19+[1]]:
            self.assertTrue(math.isnan(fn(pd.Series(e,dtype=int))[1]))

    def test_kupiec_boundary_counts_finite(self):
        fn=function('kupiec_test')
        for k in [0,100]:
            lr,p=fn(k,100);self.assertTrue(math.isfinite(lr));self.assertTrue(0<=p<=1)

    def test_unavailable_decisions(self):
        fn=function('test_decision');self.assertIn('N/A',fn(float('nan')))
        fn=function('combined_decision');self.assertIn('N/A',fn([.5,float('nan'),float('nan')]))
        self.assertIn('Rejected',fn([.001,float('nan'),float('nan')]))

    def test_stress_contribution_and_adjusted_metrics(self):
        w=pd.Series(dict(SPY=.2,QQQ=.1,TLT=.3,GLD=.25,USO=.1,UUP=.05));ret=self.r@w.reindex(self.r.columns)
        self.assertAlmostEqual(ret.std()*np.sqrt(252),.10482649337250874)
        cr=ret.loc['2025-04-03':'2025-04-08'];wealth=(1+cr).cumprod().shift(1,fill_value=1)
        contribution=self.r.loc[cr.index].mul(w).mul(wealth,axis=0).sum()
        self.assertAlmostEqual(contribution.sum(),(1+cr).prod()-1)
        self.assertAlmostEqual(contribution.sum(),-.07755114416256237)
        # Execute actual dashboard contribution block on the same observations.
        node=next(n for n in ast.walk(TREE) if assign_name(n)=='exact_contribution')
        ns=execute([node],dict(env(),crash_daily_returns=self.r.loc[cr.index],weights=w,wealth_before_day=wealth))
        self.assertAlmostEqual(ns['exact_contribution'].sum()/100,contribution.sum())

    def test_stress_missing_date_guard(self):
        nodes=[n for n in TREE.body if assign_name(n) in ['stress_required_dates','stress_available']]
        self.assertEqual(len(nodes),2)
        f=pd.DataFrame(index=self.r.index[250:]);ns=execute(nodes,dict(env(),model_backtest_df=f))
        self.assertTrue(ns['stress_available'])
        f=f.drop(pd.Timestamp('2025-04-09'));ns=execute(nodes,dict(env(),model_backtest_df=f))
        self.assertFalse(ns['stress_available'])

if __name__=='__main__':
    print('Numerical test backend:',BACKEND,flush=True)
    unittest.main(verbosity=2)
