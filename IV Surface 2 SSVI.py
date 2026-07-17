import yfinance as yf
import pandas as pd
import numpy as np
import datetime as dt
from scipy.stats import norm
from scipy.optimize import brentq, minimize
import plotly.graph_objects as go

Q = 0.012  # dividend yield 

def get_chain(ticker = "SPY"): # get today's price, build dataframe with option expiry, strike price type, bid, ask
    tk = yf.Ticker(ticker)
    S0 = float(tk.history(period = "1d")["Close"].iloc[-1])
    today = dt.date.today()
    df = []
    expiries = tk.options

    for exp in expiries:
        exp_date = dt.date.fromisoformat(exp)
        T = (exp_date - today).days / 365.0
        if T <= 0:
            continue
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

def black_scholes(S0, K, T, sigma, kind, r = 0.04, q = Q): 
    d1 = (np.log(S0/K) + T * (r - q + (1/2 * sigma ** 2))) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if kind == "call":
        bs = S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    if kind == "put": 
        bs = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)

    return bs

def vega(S0, K, T, sigma, r = 0.04, q = Q):  
    d1 = (np.log(S0/K) + T * (r - q + (1/2 * sigma ** 2))) / (sigma * np.sqrt(T))
    return S0 * np.exp(-q * T) * np.sqrt(T) * norm.pdf(d1)  

def brent_iv(S0, K, T, kind, fair_p, r = 0.04, q = Q):  
    f = lambda sigma: black_scholes(S0, K, T, sigma, kind, r, q) - fair_p
    lo, hi = f(1e-4), f(5.0)
    if lo * hi > 0:          # same sign means brent fallback won't work 
        return np.nan
    return brentq(f, 1e-4, 5.0, xtol = 0.00001)

# no arb validity for BS price:
#     call:  max(S0*e^{-qT} - K*e^{-rT}, 0) < C < S0*e^{-qT}    
#     put :  max(K*e^{-rT} - S0*e^{-qT}, 0) < P < K*e^{-rT}
# price outside bounds doesn't have a sigma that can reproduce it making Newton step
# diverge to a negative sigma. Gating these out removes negatives.
def price_bounds(S0, K, T, kind, r = 0.04, q = Q):   
    disc_K = K * np.exp(-r * T)                      # discounted strike, K*e^{-rT}
    disc_S = S0 * np.exp(-q * T)                     # dividend-discounted spot, S0*e^{-qT}.
                                                     
    if kind == "call":
        return max(disc_S - disc_K, 0.0), disc_S
    else:                                            # put
        return max(disc_K - disc_S, 0.0), disc_K

def is_invertible(S0, K, T, kind, price, r = 0.04, q = Q):  
    lo, hi = price_bounds(S0, K, T, kind, r, q)
    return lo < price < hi                          
    
def implied_vol(df, S0, r = 0.04, q = Q): # call df and S0, goal is to input S0, K, T, r, and the fair price and find the IV for every option
    df = df.copy()
    df["implied vol"] = np.nan

    for i in range(len(df)):
        K = df["strike"].iloc[i]
        T = df["T"].iloc[i]
        kind = df["kind"].iloc[i]
        fair_p = df["fair price"].iloc[i]

        sigma = 0.30

        converged = False                                     
        for n in range(50): 
            bs = black_scholes(S0, K, T, sigma, kind, r, q)  
            diff = bs - fair_p
            if abs(diff) <= 0.000001: #found IV
                converged = True                            
                break
            v = vega(S0, K, T, sigma, r, q)                  
            if v <= 0.00001: # Newton Raphson breaks down, use Brent fallback
                break                                         
            sigma = sigma - diff / v 
            if sigma <= 0:    # another check for Newton going into negative vol                               
                break                                        
        if not converged:
            sigma = brent_iv(S0, K, T, kind, fair_p, r, q)
        df.iloc[i, df.columns.get_loc("implied vol")] = sigma

    return df

df, S0 = get_chain() 
df = df[df["T"] > 0].copy()

# by put-call parity an ITM call and an OTM put at same strike carry the same
# info, so OTM-only gives full strike coverage with no double-counting and avoids
# the noisier/wider-spread ITM side. K < F  <=>  k < 0 ; K >= F  <=>  k >= 0.
F_otm = S0 * np.exp((0.04 - Q) * df["T"])              
otm = (((df["kind"] == "put")  & (df["strike"] <  F_otm)) |    # OTM puts: strike below forward
       ((df["kind"] == "call") & (df["strike"] >= F_otm)))     # OTM calls: strike at/above forward
df = df[otm].copy()

gate = df.apply(lambda r_: is_invertible(S0, r_["strike"], r_["T"],
                                         r_["kind"], r_["fair price"]), axis=1)
df = df[gate].copy()

result = implied_vol(df, S0)
result = result.dropna(subset=["implied vol"]) 

def power_law(theta, eta, gamma):
    return eta * theta ** (-gamma)

def ssvi_w(k, theta, rho, eta, gamma): 
    phi = power_law(theta, eta, gamma)
    return 0.5 * theta * (1 + rho * phi * k + np.sqrt((phi * k + rho)**2 + (1 - rho**2)))

def ssvi_iv(k, T, theta, rho, eta, gamma):
    return np.sqrt(ssvi_w(k, theta, rho, eta, gamma) / T)

def add_ssvi_cols(result, S0, r = 0.04, q = Q):   
    result = result.copy()
    F = S0 * np.exp((r - q) * result["T"]) # using forward price rather than strike   ;'
    result["k"] = np.log(result["strike"] / F) # log moneyness
    result["w"] = (result["implied vol"] ** 2) * result["T"]
    
    theta_t = {}
    for T in result["T"].unique():
        sub = result[result["T"] == T].sort_values("k")
        if sub["k"].min() > 0 or sub["k"].max() < 0: # ensure that 0 is bracketed to be able to interpolate
            continue
        atm_vol = np.interp(0.0, sub["k"], sub["implied vol"]) # don't always have an option where strike = forward (k = 0), so use interp to estimate what implied vol
                                                               # would be at this point based on strikes we have around k = 0
        theta_t[T] = atm_vol ** 2 * T
    result["theta"] = result["T"].map(theta_t)
    return result.dropna(subset=["theta"])   

def fit_ssvi(df, arb_penalty=1e4): 
    k, theta, w = df["k"].values, df["theta"].values, df["w"].values
    theta_curve = df["theta"].unique()    
    def loss(p):
        rho, eta, gamma = p
        sse = np.sum((ssvi_w(k, theta, rho, eta, gamma) - w) ** 2)   # your original fit error
        pen = 0.0                                     # conditions 3 & 4
        for th in theta_curve:
            phi = power_law(th, eta, gamma)
            c3 = th * phi * (1 + abs(rho))            # must be < 4
            c4 = th * phi**2 * (1 + abs(rho))         # must be <= 4
            pen += max(0.0, c3 - 4)**2 + max(0.0, c4 - 4)**2
        return sse + arb_penalty * pen 
    p0 = [-0.3, 1.0, 0.5] # starting guess
    bounds = [(-0.999, 0.999), (1e-6, 10.0), (1e-6, 0.999)] # -1 < rho < 1, eta > 0, 0 < gamma < 1
    res = minimize(loss, p0, method="SLSQP", bounds=bounds)
    return res.x, res

 
def build_surface(df, rho, eta, gamma, n_k=600, n_T=400):
    theta_by_T = df.groupby("T")["theta"].first()          
    Ts, thetas = theta_by_T.index.values, theta_by_T.values
    theta_of_T = lambda Tq: np.interp(Tq, Ts, thetas)      # theta at any maturity
 
    k_grid = np.linspace(df["k"].min(), df["k"].max(), n_k)
    T_grid = np.linspace(Ts.min(), Ts.max(), n_T)
    KK, TT = np.meshgrid(k_grid, T_grid)
    IV = ssvi_iv(KK, TT, theta_of_T(TT), rho, eta, gamma) 
    return k_grid, T_grid, IV
 
def plot_surface(df, rho, eta, gamma):
    k_grid, T_grid, IV = build_surface(df, rho, eta, gamma)
 
    fig = go.Figure(data=[go.Surface(
        z=IV, x=k_grid, y=T_grid, colorscale="turbo", opacity=0.9, name="SSVI fit")])
    fig.add_trace(go.Scatter3d(
        x=df["k"], y=df["T"], z=df["implied vol"],
        mode="markers", marker=dict(size=3, color="orange"), name="raw data"))
    fig.update_layout(
        title="SPY Implied Volatility Surface (SSVI)",
        scene=dict(xaxis_title="log-moneyness k = ln(K/F)",
                   yaxis_title="T (years)", zaxis_title="implied vol",
                   aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.4)))
    return fig

df = add_ssvi_cols(result, S0, r=0.04)     
df = df[(df["k"].abs() / np.sqrt(df["theta"])) <= 4].copy() # drop strikes past 4 sigma (sqrt(theta) = 1 sigma), no real market out there

# check bounds for no arb:

# ∂t​θt ≥ 0, var is strictly increasing or constant
theta_by_T = df.groupby("T")["theta"].first()
if not theta_by_T.is_monotonic_increasing:
    print("WARNING: theta not increasing with maturity, condition 1 violated")
    print(theta_by_T)

# 0 ≤ ∂θ​(θφ) ≤ (1/ρ**2) * ​(1+sqrt(1−ρ**2​)) * φ, smiles don't cross, eg a smile with longer time to expiry's total var  >= shorter maturity at every point on the smile
# Condition 2 is automatically satisfied for phi = eta*theta^(-gamma) with 0 < gamma < 1,

# Condition 3: θφ(1+∣ρ∣) < 4 if the wings get too steep (big slope), the graph implies a negative probability at the tails

# Condition 4: θφ ** 2 * (1+∣ρ∣) ≤ 4 if the bend/curvature of the wings becomes too sharp (round vs straight wings), graph implies a negative probability


(rho, eta, gamma), res = fit_ssvi(df)         

# summary 

print("SSVI Calibration Results:")
print(f"Observations: {len(df)}")
print(f"Expirations: {df['T'].nunique()}")
print(f"rho:   {rho:.6f}")
print(f"eta:   {eta:.6f}")
print(f"gamma: {gamma:.6f}")
print(f"Optimizer success: {res.success}") # -1 < rho < 1, eta > 0, 0 < gamma < 1
print(f"Optimizer message: {res.message}")
rmse = np.sqrt(np.mean((ssvi_iv(df["k"].values, df["T"].values, df["theta"].values,
rho, eta, gamma) - df["implied vol"].values) ** 2))
print(f"vol RMSE: {rmse:.4f}")

plot_surface(df, rho, eta, gamma).show()    



