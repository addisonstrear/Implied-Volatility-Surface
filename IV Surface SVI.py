import yfinance as yf
import pandas as pd
import numpy as np
import datetime as dt
from scipy.stats import norm
from scipy.optimize import brentq, minimize
import plotly.graph_objects as go




def get_chain(ticker = "SPY"): # get today's price, build dataframe with option expiry, strike price type, bid, ask
    tk = yf.Ticker(ticker)
    S0 = float(tk.history(period = "1d")["Close"].iloc[-1])
    today = dt.date.today()
    df = []
    expiries = tk.options

    for exp in expiries:
        exp_date = dt.date.fromisoformat(exp)
        T = (exp_date - today).days / 365.0
        chain = tk.option_chain(exp)
        for option, table in [("call", chain.calls), ("put", chain.puts)]:
            for num, row in table.iterrows():
                bid = float(row["bid"])
                ask = float(row["ask"])
                if bid <= 0 or ask <= bid:
                    continue

                fair_price = 0.5 * (bid + ask)
            
                df.append({
                    "T" : T,
                    "expiry" : exp,
                    "strike" : row["strike"],
                    "kind" : option,
                    "fair price": fair_price
                })

    df = pd.DataFrame(df)
    df = df[df["fair price"] > 0]

    return df, S0

def black_scholes(S0, K, T, sigma, kind, r = 0.04):
    d1 = (np.log(S0/K) + T * (r + (1/2 * sigma ** 2))) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if kind == "call":
        bs = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    if kind == "put": 
        bs = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)

    return bs

def vega(S0, K, T, sigma, r = 0.04):
    d1 = (np.log(S0/K) + T * (r + (1/2 * sigma ** 2))) / (sigma * np.sqrt(T))
    return S0 * np.sqrt(T) * norm.pdf(d1)

def brent_iv(S0, K, T, kind, fair_p, r = 0.04):
    f = lambda sigma: black_scholes(S0, K, T, sigma, kind, r) - fair_p
    lo, hi = f(1e-4), f(5.0)
    if lo * hi > 0:          # same sign means brent fallback won't work 
        return np.nan
    return brentq(f, 1e-4, 5.0, xtol = 0.00001)

# no arb validity for BS price:
#     call:  max(S0 - K*e^{-rT}, 0) < C < S0
#     put :  max(K*e^{-rT} - S0, 0) < P < K*e^{-rT}
# price outside bounds doesn't have a sigma that can reproduce it making Newton step
# diverge to a negative sigma. Gating these out removes negatives at the source.
def price_bounds(S0, K, T, kind, r = 0.04):
    disc_K = K * np.exp(-r * T)                      # discounted strike, K*e^{-rT}
    if kind == "call":
        return max(S0 - disc_K, 0.0), S0
    else:                                            # put
        return max(disc_K - S0, 0.0), disc_K

def is_invertible(S0, K, T, kind, price, r = 0.04):
    lo, hi = price_bounds(S0, K, T, kind, r)
    return lo < price < hi                          
    
def implied_vol(df, S0, r = 0.04): # call df and S0, goal is to input S0, K, T, r, and the fair price and find the IV for every option
    df["implied vol"] = np.sqrt(2 * np.pi/df["T"]) * (df["fair price"] / S0) # start IV guess with Brenner-Subrahmanyam approx

    for i in range(len(df)):
        sigma = df["implied vol"].iloc[i]
        K = df["strike"].iloc[i]
        T = df["T"].iloc[i]
        kind = df["kind"].iloc[i]
        fair_p = df["fair price"].iloc[i]

        sigma = np.clip(sigma, 0.001, 3.0) # keeps Brenner approximations in reasonable bounds (anything above max/min gets set to the max/min)

        for n in range(50): 
            bs = black_scholes(S0, K, T, sigma, kind)
            diff = bs - fair_p
            if abs(diff) <= 0.000001: #found IV
                break
            v = vega(S0, K, T, sigma)
            if v <= 0.00001: # Newton Raphson breaks down, use Brent fallback
                sigma = brent_iv(S0, K, T, kind, fair_p, r)
                break 
            sigma = sigma - diff / v 
            if sigma <= 0:                                    # another check for Newton going into negative vol
                sigma = brent_iv(S0, K, T, kind, fair_p, r)  
                break                                         
        df.iloc[i, df.columns.get_loc("implied vol")] = sigma

    return df

df, S0 = get_chain() 
df = df[df["T"] > 0].copy()

# by put-call parity an ITM call and an OTM put at same strike carry the same
# info, so OTM-only gives full strike coverage with no double-counting and avoids
# the noisier/wider-spread ITM side. K < S0  <=>  x < 0 ; K >= S0  <=>  x >= 0.
otm = (((df["kind"] == "put")  & (df["strike"] <  S0)) |    # OTM puts: strike below spot
       ((df["kind"] == "call") & (df["strike"] >= S0)))     # OTM calls: strike at/above spot
df = df[otm].copy()

gate = df.apply(lambda r_: is_invertible(S0, r_["strike"], r_["T"],
                                         r_["kind"], r_["fair price"]), axis=1)
df = df[gate].copy()

result = implied_vol(df, S0)
result = result.dropna(subset=["implied vol"]) 

result["x"] = np.log(result["strike"] / S0) # log moneyness
result["w"] = (result["implied vol"] ** 2) * result["T"] # total var

def svi(x, a, b, rho, m, uppersigma):
    return a + b * (rho * (x - m) + np.sqrt((x - m)**2 + uppersigma**2))

def fit_svi(x, w): 
    x = np.asarray(x) 
    w = np.asarray(w)

    def loss(p):
        a, b, rho, m, uppersigma = p
        predicted = svi(x, a, b, rho, m, uppersigma)
        return np.sum((predicted - w) ** 2) # SSE
    
    p0 = [np.min(w), 0.1, -0.5, 0.0, 0.1] # starting guess to minimize function 
    bounds = [(None,None), (1e-6,None), (-.999,.999),(None,None), (1e-6,None)] 
    positive_var = [{"type" : "ineq", "fun" : lambda p: p[0] + p[1] * p[4] * np.sqrt(1 - p[2]**2)}] # constraint to maintain positive var
    result = minimize(loss, p0, method = "SLSQP", bounds = bounds, constraints = positive_var)

    return result.x, result

def fit_all_expiries(df):
    results = {}
    for T in sorted(df["T"].unique()):
        sub = df[df["T"] == T]
        if len(sub) < 5: # deg. freedom
            print(f"T = {T:.4f} : skipped {len(sub)} points")
            continue 
        params, result = fit_svi(sub["x"].values, sub["w"].values)
        results[T] = {
            "params" : params,
            "success" : result.success,
            "number points" : len(sub)
        }
    return results

results = fit_all_expiries(result)

x_min = result["x"].min()
x_max = result["x"].max()
x_grid = np.linspace(x_min, x_max, 100)
T_list = sorted(results.keys())


sigma_grid = []
for T in T_list:
    sub  = result[result["T"] == T]            # this expiry's own rows only
    x_lo = sub["x"].min()                       # real left edge
    x_hi = sub["x"].max()                       # real right edge

    params = results[T]["params"]
    w_row = svi(x_grid, *params)
    sigma_row = np.sqrt(w_row / T)
    sigma_row[(x_grid < x_lo) | (x_grid > x_hi)] = np.nan   # blank out extrapolated cells for the time being to keep surface representative
    sigma_grid.append(sigma_row)
sigma_grid = np.array(sigma_grid)

fig = go.Figure(data=[go.Surface(
    z=sigma_grid,
    x=x_grid,
    y=T_list,
    colorscale='turbo',
    opacity=0.9,
    name='SVI fit'
)])

fig.add_trace(go.Scatter3d(
    x=result['x'],
    y=result['T'],
    z=result['implied vol'],
    mode='markers',
    marker=dict(size=3, color='white'),
    name='raw data'
))

fig.update_layout(
    title='SPY Implied Volatility Surface',
    scene=dict(
        xaxis_title='log-moneyness  x = ln(K/S0)',
        yaxis_title='T  (years to expiry)',
        zaxis_title='implied vol',
        aspectmode='manual',
        aspectratio=dict(x=1, y=1, z=0.4)
    )
)

fig.show()
