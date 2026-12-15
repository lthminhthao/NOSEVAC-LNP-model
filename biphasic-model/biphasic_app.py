from io import BytesIO
from scipy.special import gammaln
import hashlib
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import odeint, ODEintWarning
from scipy.optimize import least_squares


def observations(raw, names, n_doses):
    frame = pd.read_csv(BytesIO(raw))
    cols = ["dose", "time_days", *names, "viability"]
    if set(frame.columns) != set(cols):
        raise ValueError("CSV headers must match the template: " + ", ".join(cols))
    frame = frame[cols].apply(pd.to_numeric, errors="raise")
    for col in ["dose", "time_days"]:
        if not np.isfinite(frame[col]).all() or (frame[col] < 0).any():
            raise ValueError(f"{col} must contain finite, nonnegative numbers.")
    if frame.duplicated(["dose", "time_days"]).any():
        raise ValueError("Use one row per dose and sampling time.")
    doses = np.unique(frame.dose)
    if len(doses) != n_doses:
        raise ValueError(f"Expected {n_doses} distinct doses, found {len(doses)}.")
    values = frame[[*names, "viability"]]
    if ((values < 0) | (values > 1)).any().any():
        raise ValueError("Enter fractions between 0 and 1.")
    if values.isna().all(axis=1).any():
        raise ValueError("Each row needs at least one observation.")
    informative = frame.loc[frame.time_days > 0]
    if informative[[*names, "viability"]].isna().all().any():
        raise ValueError("Each cell type and global viability need a positive-time observation.")
    if len(np.unique(informative.dose)) != n_doses:
        raise ValueError("Each dose needs a positive-time observation.")
    return frame, doses



DEFAULT_NAMES = ["Monocytes", "mDC", "Macrophages", "B cells", "T cells"]
LINEAR_START = {'q': [11.951329770352336, 2.7885583917723467, 0.48413206370321066, 0.4056704043352055, 0.1523800222514366, 18.45059020386105, 3.87454310148763, 2.9794447955973054, 2.298023040837552, 0.06617936258559583, 3.810394696161127, 2.8419767089079087, 3.8071648779706915, 3.86603434345291, 2.719363133393723, 1.1650690578642302, 3.729084854321508, 5.187704914991671e-07, 0.24533538172760583, 0.00010644399941155499, 1.3956540830761084e-05, 0.00034065080507373935], 'a': [15.299508915813197, 3.547361504994326, 0.5985829659916255, 0.5060888734266443, 0.17772375374875943, 24.456763010352407, 4.894293565539211, 3.812918192569846, 2.938191908244482, 0.10735243755097092, 3.8179489707025946, 2.8760011081537593, 3.849243299939584, 3.9145794010537833, 2.4464028740021075, 1.2042661148421945, 4.576381992778247, 0.022043376374642158, 2.5380865732171012e-08, 0.00010010597991675038, 1.6689589412955197e-07, 1.0484175698361727e-07]}
SQUARE_START = [23.3675823885995, 5.368529457729487, 0.905915918010687, 0.7641221078899391, 0.2632608444881023, 22.78286025751826, 5.03370689040693, 3.64982671601718, 2.803326409965514, 0.17507474457628078, 3.803684336173872, 2.8033792781292917, 3.778569700281, 3.837043994046596, 4.589752539284431, 1.3198126200604887, 3.8300456783279646, 1.000000000000009e-09, 0.24419175425231152, 0.0028937246474127084, 1.0931500427707237, 0.03894568109333803, 0.5079630842161136]

def predict(z, times, doses, p, square, target, rtol=2e-9):
    z=np.asarray(z);times=np.asarray(times);doses=np.asarray(doses)
    n=len(p)
    A,B,tau=np.split(z[:3*n],3)
    re,rho,d1,d2,K=z[3*n:3*n+5]
    eta,clearance=z[-2:]
    H=z[-3] if square else np.inf
    m=16
    rate=m/tau;logc=m*np.log(rate)-gammaln(m)
    def rhs(flat,t):
        y=flat.reshape(-1,(2*n+1));u=y[:,:n];a=y[:,n:2*n];L=y[:,2*n:]
        g=np.exp(logc+(m-1)*np.log(t)-rate*t) if t>0 else np.zeros(n)
        f=(A*np.exp(-re*t)+B*g)*(L/(K+L+L*L/H))*u
        dy=np.empty_like(y)
        dy[:,:n]=-f-d1*u+rho*a
        dy[:,n:2*n]=f-(rho+d2)*a
        dy[:,2*n]=-clearance*y[:,2*n]-eta*(f@p)
        return dy.ravel()
    y0=np.zeros((len(doses),(2*n+1)));y0[:,:n]=1.;y0[:,2*n]=doses
    ts=np.unique(np.r_[0.,times])
    with warnings.catch_warnings():
        warnings.simplefilter('error',ODEintWarning)
        sol=odeint(rhs,y0.ravel(),ts,rtol=rtol,atol=rtol*.01,mxstep=30000)
    y=sol[np.searchsorted(ts,times)].reshape(len(times),len(doses),(2*n+1))
    viable=y[:,:,:n]+y[:,:,n:2*n]
    if not np.isfinite(y).all() or np.any(viable<=0) or np.min(y)<-1e-7:
        raise FloatingPointError('Invalid numerical state')
    gfp = y[:,:,n:2*n] / viable if target == "q_i" else y[:,:,n:2*n]
    return gfp.transpose(1,2,0),(viable@p).T,y


def fit(frame, names, p, doses, square, target, weight, starts, progress):
    n = len(p)
    times, ti = np.unique(frame.time_days, return_inverse=True)
    di = np.searchsorted(doses, frame.dose)
    obs = frame[[*names, "viability"]].to_numpy(dtype=float)
    mask = np.isfinite(obs)
    shared = ["early_decay", "rho", "d1", "d2", "K"] + (["H"] if square else []) + ["eta", "clearance"]
    lo = np.r_[np.zeros(2*n), np.full(n,.1), .01,.01,0,0,.0001, ([.001] if square else []),0,0]
    hi = np.r_[np.full(2*n,100.), np.full(n,8.), 10,10,1,1,10, ([100.] if square else []),10,10]
    base = np.r_[np.ones(2*n),np.full(n,3.),1.,1.,.02,.15,.25, ([1.] if square else []),.05,.1]
    if set(names) == set(DEFAULT_NAMES):
        seed = np.array(SQUARE_START if square else LINEAR_START[target[0]])
        order = [DEFAULT_NAMES.index(name) for name in names]
        base = np.r_[seed[:15].reshape(3,5)[:,order].ravel(),seed[15:]]

    def difference(z):
        gfp, v, _ = predict(z,times,doses,p,square,target)
        return np.column_stack((gfp.transpose(0,2,1)[di,ti],v[di,ti])) - obs

    eps = 1e-7
    bounds = (np.log(lo+eps),np.log(hi+eps))
    def residual(x):
        try:
            return (difference(np.maximum(np.exp(x)-eps,0))*np.r_[np.ones(n),np.sqrt(weight)])[mask]
        except (FloatingPointError, ODEintWarning):
            return np.full(mask.sum(),1000.)

    rng = np.random.default_rng(42)
    best = None
    failed = 0
    for j in range(starts):
        seed = base if j == 0 else np.maximum(base,.001)*np.exp(rng.normal(0,.7,len(base)))
        result = least_squares(residual,np.log(np.clip(seed,lo+1e-10,hi-1e-9)+eps),
                               bounds=bounds,diff_step=1e-4,max_nfev=300,
                               ftol=1e-8,xtol=1e-8,gtol=1e-7)
        z = np.maximum(np.exp(result.x)-eps,0)
        try:
            delta = difference(z)
            if best is None or result.cost < best[0].cost:
                best = result,z,delta
        except (FloatingPointError,ODEintWarning):
            failed += 1
        progress((j+1)/starts)
    if best is None:
        raise ValueError("No start produced a valid model trajectory.")
    result,z,delta = best
    labels = [(param,name) for param in ("alpha","beta","tau") for name in names]
    labels.extend((param,None) for param in shared)
    table = pd.DataFrame(labels,columns=["Parameter","Cell type"])
    table["Estimate"] = z
    table["near_bound"] = np.minimum(result.x-bounds[0],bounds[1]-result.x)<.01
    errors = pd.DataFrame({"Outcome":[*names,"Global viability"],"Observable":[target]*n+["V"],
                           "RMSE (fraction)":np.sqrt(np.nanmean(delta**2,axis=0))})
    return table,2*result.cost,result.success,failed,errors

def main():
    import streamlit as st
    st.set_page_config(page_title="Biphasic LNP parameter fitting")
    st.title("Biphasic LNP parameter fitting")
    with st.expander("Model equations and parameter definitions"):
        st.markdown(r"""Each dose $D$ defines one culture with an extracellular pool $L$ shared by all cell types.
For type $i$, $u_i$ and $a_i$ are the viable GFP-negative and GFP-positive cell counts divided by the initial count of that type. Initially $u_i=1$, $a_i=0$, and $L=D$.""")
        st.latex(r"""\begin{aligned}
        f_i &= [\alpha_i e^{-r_E t}+\beta_i G_m(t;\tau_i)]h(L)u_i,\\
        \dot u_i&=-f_i-d_1u_i+\rho a_i,\qquad \dot a_i=f_i-(\rho+d_2)a_i,\\
        \dot L&=-\kappa L-\eta\sum_i p_i f_i.
        \end{aligned}""")
        st.latex(r"G_m(t;\tau_i)=\frac{(m/\tau_i)^m}{\Gamma(m)}t^{m-1}e^{-mt/\tau_i},\qquad m=16.")
        st.markdown(r"""
| Parameters | Interpretation |
|---|---|
| $\alpha_i,r_E$ | Initial GFP-acquisition rate and decay rate of the early response |
| $\beta_i,\tau_i$ | Integrated amplitude and mean delay (days) of the late response |
| $\rho,d_1,d_2$ | Loss of detectable GFP in living cells, and death rates of GFP-negative and GFP-positive cells |
| $\kappa,\eta$ | Independent LNP clearance rate and pool consumption per unit of activation |
| $K,H$ | Concentration scales in the selected response function. $H$ controls high-concentration inhibition. |
| $p_i$ | Fixed initial proportion of type $i$ among all cells |

Linear saturation uses $h(L)=L/(K+L)$. Square saturation uses $h(L)=L/(K+L+L^2/H)$ and allows the response to fall at high concentrations.
The selected GFP observable is $q_i=a_i/(u_i+a_i)$ or $a_i$. Global viability is $V=\sum_i p_i(u_i+a_i)$.
Parameters are fitted jointly across doses by minimizing squared GFP residuals plus $\lambda$ times squared viability residuals.
RMSE is unweighted and pools available measurements across doses and sampling times for each outcome.
""")
    target = st.radio("GFP observation", ["q_i", "a_i"], format_func=lambda x:
                      "qᵢ — fraction of viable cells of this type" if x == "q_i" else
                      "aᵢ — viable GFP-positive cells / initial cells of this type")
    col1, col2 = st.columns(2)
    n = col1.number_input("Number of cell types", min_value=1, value=5)
    nd = col2.number_input("Number of doses", min_value=1, value=3)
    square = st.radio("Concentration response", ["Linear saturation", "Square saturation"]) == "Square saturation"
    default_names = (["Monocytes", "mDC", "Macrophages", "B cells", "T cells"]
                     if n == 5 else [f"Cell {i+1}" for i in range(n)])
    proportions = [.1251, .0461, .1205, .0484, .6599] if n == 5 else [1/n]*n
    config = st.data_editor(pd.DataFrame({"Cell type": default_names, "Initial proportion": proportions}),
                            key=f"cells_{n}", hide_index=True)
    names = config["Cell type"].fillna("").str.strip().tolist()
    p = pd.to_numeric(config["Initial proportion"], errors="coerce").to_numpy(float)
    if "" in names or len(set(names)) != n or set(names) & {"dose", "time_days", "viability"}:
        st.error("Give each cell type a unique name distinct from the measurement headers.")
        return
    if not np.isfinite(p).all() or (p <= 0).any() or abs(p.sum()-1) > 1e-6:
        st.error("Initial proportions must be positive and sum to 1.")
        return
    st.subheader("Observations")
    st.write("Use one CSV row per dose (µg/mL) and time (days). In each cell-type column, "
             "enter the selected GFP fraction. Global viability is the total viable count "
             "divided by the total initial count. Leave individual missing measurements blank.")
    template = pd.DataFrame({"dose": [.5, 1., 2.] if nd == 3 else np.arange(1, nd+1),
                             "time_days": 1., **{name: "" for name in names}, "viability": ""})
    st.download_button("Download blank CSV template", template.to_csv(index=False),
                       "observations_template.csv", "text/csv")
    upload = st.file_uploader("Upload observations and global viability", type="csv")
    weight = st.number_input("Global viability weight (λ)", min_value=.000001, value=1., format="%g")
    starts = st.number_input("Optimization starts", min_value=1, value=1)
    if upload is None:
        return
    raw = upload.getvalue()
    try:
        frame, doses = observations(raw, names, nd)
    except (ValueError, UnicodeError) as err:
        st.error(str(err))
        return
    key = (hashlib.sha256(raw).hexdigest(), tuple(names), tuple(p), square, target, weight, starts)
    if st.button("Fit parameters", type="primary"):
        st.session_state.pop("fit", None)
        bar = st.progress(0., text="Fitting parameters")
        try:
            result = fit(frame, names, p, doses, square, target, weight, starts, bar.progress)
            st.session_state["fit"] = (key, result)
        except (ValueError, RuntimeError) as err:
            st.error(str(err))
        finally:
            bar.empty()
    saved = st.session_state.get("fit")
    if saved and saved[0] == key:
        table, cost, converged, failed, errors = saved[1]
        st.subheader("Fitted parameters")
        st.write(f"Weighted sum of squared residuals: {cost:.6g}")
        if not converged:
            st.warning("The best start reached the evaluation limit. Treat these estimates as provisional.")
        if failed:
            st.warning(f"{failed} of {starts} starts failed numerically.")
        if table.near_bound.any():
            st.caption("A near-bound estimate is within about 1% of its numerical search limit.")
        st.dataframe(table, hide_index=True)
        st.download_button("Download fitted parameters", table.to_csv(index=False),
                           "fitted_parameters.csv", "text/csv")


        st.subheader("RSME")
        st.dataframe(errors, hide_index=True)
        st.download_button("Download RMSE", errors.to_csv(index=False),"rmse.csv","text/csv")


if __name__ == "__main__":
    main()
