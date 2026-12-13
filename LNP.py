"""Run with: streamlit run lnp_app.py"""
from io import BytesIO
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


def predict(log_rates, p, doses, times, specific, target):
    """Return dose x time x (cell types followed by global viability)."""
    n = len(p)
    split = n * (len(doses) if specific else 1)
    rates = np.exp(log_rates)
    k1 = rates[:split].reshape(-1, n)
    k2 = rates[split:-2]
    d1, d2 = rates[-2:]
    initial = np.zeros((len(doses), 2*n + 1))
    initial[:, :n] = 1
    initial[:, -1] = doses

    def rhs(flat, t):
        state = flat.reshape(initial.shape)
        u, a, pool = state[:, :n], state[:, n:-1], state[:, -1:]
        flux = k1 * u * pool
        return np.column_stack((-flux - d1*u, flux - d2*a,
                                -pool[:, 0] * (u @ (p*k2)))).ravel()

    grid = np.union1d(0., times)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ODEintWarning)
        sol = odeint(rhs, initial.ravel(), grid, atol=1e-12, rtol=1e-9, mxstep=5000)
    state = sol[np.searchsorted(grid, times)].reshape(len(times), *initial.shape)
    u, a = state[:, :, :n], state[:, :, n:-1]
    viable = u + a
    if not np.isfinite(state).all() or (target == "q_i" and (viable <= 0).any()):
        raise FloatingPointError("ODE integration produced an invalid state.")
    gfp = a / viable if target == "q_i" else a
    return np.dstack((gfp, viable @ p)).transpose(1, 0, 2)

def fit(frame, names, p, doses, specific, target, weight, starts, progress):
    times, ti = np.unique(frame.time_days, return_inverse=True)
    di = np.searchsorted(doses, frame.dose)
    obs = frame[[*names, "viability"]].to_numpy(dtype=float)
    mask = np.isfinite(obs)
    multipliers = np.r_[np.ones(len(p)), np.sqrt(weight)]
    n_blocks = len(doses) if specific else 1
    seed_k1 = [.6, .3, .12, .1, .005] if len(p) == 5 else np.full(len(p), .2)
    base = np.log(np.r_[np.tile(seed_k1, n_blocks), .08/p, .015, .8])
    scale = np.log(np.r_[np.ones(len(p)*n_blocks), 1/p, 1, 1])
    lo, hi = (-20., 7.) if target == "q_i" else np.log([1e-9, 100.])
    lower, upper = scale + lo, scale + hi

    def residual(x):
        predicted = predict(x, p, doses, times, specific, target)[di, ti]
        return ((predicted - obs)*multipliers)[mask]

    def jac(x):
        # Absolute log-space differences also work when a log rate is zero.
        step = 1e-3
        columns = []
        for j in range(len(x)):
            delta = np.zeros_like(x)
            delta[j] = step
            columns.append((residual(x + delta) - residual(x - delta))/(2*step))
        return np.column_stack(columns)

    rng = np.random.default_rng(329)
    best = None
    failed = 0
    for i in range(starts):
        x0 = base if i == 0 else base + rng.normal(0, 1.5, len(base))
        try:
            candidate = least_squares(residual, np.clip(x0, lower, upper),
                                      bounds=(lower, upper), jac=jac, max_nfev=450,
                                      ftol=1e-9, xtol=1e-9, gtol=1e-9)
            if best is None or candidate.cost < best.cost:
                best = candidate
        except (FloatingPointError, ODEintWarning, np.linalg.LinAlgError):
            failed += 1
        progress((i+1)/starts)
    if best is None:
        raise ValueError("All starts failed numerically. Check dose and time units.")
    labels = [("k1", name, dose) for dose in (doses if specific else [None])
              for name in names]
    labels += [("k2", name, None) for name in names] + [("d1", None, None), ("d2", None, None)]
    table = pd.DataFrame(labels, columns=["parameter", "cell_type", "dose"])
    table["estimate"] = np.exp(best.x)
    table["near_bound"] = np.minimum(best.x-lower, upper-best.x) < .01
    predicted = predict(best.x, p, doses, times, specific, target)[di, ti]
    rmse = np.sqrt(np.nanmean((predicted - obs)**2, axis=0))
    errors = pd.DataFrame({
        "Outcome": [*names, "Global viability"],
        "Observable": [target]*len(names) + ["V"],
        "RMSE (fraction)": rmse,
    })
    return table, 2*best.cost, best.success, failed, errors

def main():
    import streamlit as st
    st.set_page_config(page_title="LNP parameter fitting")
    st.title("LNP-shared-pool model parameter fitting")
    
    
    with st.expander("Shared-pool model"):
        st.markdown(r"""
        Each dose $D$ represents a separate culture. Within a culture, all cell types
        share one extracellular pool of available LNP-associated cargo. Viable
        GFP-negative cells consume cargo and can become GFP-positive. Death in either
        viable compartment contributes to the dead-cell count.

        **Original equations**
        """)
        
        st.latex(r"""
        \begin{aligned}
        \frac{dP_i}{dt} &= -k_{1,i}P_iL-d_1P_i,\\
        \frac{dA_i}{dt} &=  k_{1,i}P_iL-d_2A_i,\\
        \frac{dN_i}{dt} &= d_1P_i+d_2A_i,\\
        \frac{dL}{dt}   &= -L\sum_{j=1}^{n}\tilde{k}_{2,j}P_j.
        \end{aligned}
        """)
        
        st.markdown(r"""
        | Symbol | Interpretation | Unit |
        |---|---|---|
        | $t$ | Time since the dose was added | day |
        | $n$ | Number of cell types in the culture | — |
        | $C_0$ | Initial total cell count across all types | cells |
        | $p_i$ | Initial proportion of cells belonging to type $i$ | fraction |
        | $P_i(t)$ | Viable GFP-negative cell count of type $i$ | cells |
        | $A_i(t)$ | Viable GFP-positive cell count of type $i$ | cells |
        | $N_i(t)$ | Dead cell count of type $i$ | cells |
        | $L(t)$ | Concentration of available extracellular LNP-associated cargo | $\mu\mathrm{g}/\mathrm{mL}$ |
        | $D$ | Initial cargo concentration in this culture | $\mu\mathrm{g}/\mathrm{mL}$ |
        | $k_{1,i}$ | GFP-acquisition coefficient. Each viable GFP-negative cell of type $i$ becomes GFP-positive at rate $k_{1,i}L$. | $\mathrm{mL}\,\mu\mathrm{g}^{-1}\,\mathrm{day}^{-1}$ |
        | $\tilde{k}_{2,i}$ | Contribution of one viable GFP-negative cell of type $i$ to the fractional cargo-depletion rate | $\mathrm{cell}^{-1}\,\mathrm{day}^{-1}$ |
        | $d_1,\ d_2$ | Death rates of viable GFP-negative and GFP-positive cells, respectively | $\mathrm{day}^{-1}$ |

        Initially, $P_i(0)=p_iC_0$, $A_i(0)=N_i(0)=0$, and $L(0)=D$, with $\sum_i p_i=1$.

        **Quantities used for fitting**

        | Symbol | Definition | Interpretation |
        |---|---|---|
        | $u_i(t)$ | $P_i(t)/(p_iC_0)$ | Fraction of the initial type-$i$ population that is alive and GFP-negative |
        | $a_i(t)$ | $A_i(t)/(p_iC_0)$ | Fraction of the initial type-$i$ population that is alive and GFP-positive |
        | $q_i(t)$ | $A_i(t)/(P_i(t)+A_i(t))$ | GFP-positive fraction among the currently viable cells of type $i$ |
        | $V(t)$ | $\sum_i(P_i(t)+A_i(t))/C_0$ | Total viable cell count as a fraction of the initial total cell count |
        | $k_{2,i}$ | $C_0\tilde{k}_{2,i}$ | Cargo-consumption coefficient reported by the app, in $\mathrm{day}^{-1}$ |

        The app fits either $q_i$ or $a_i$ together with global viability $V$.
        The acquisition coefficient $k_{1,i}$ can be shared across doses or fitted
        separately for each dose. The coefficients $k_{2,i}$ and death rates $d_1,d_2$
        are shared across doses.
        """)
    
    
    target = st.radio("GFP observation", ["q_i", "a_i"], format_func=lambda x:
                      "qᵢ — fraction of viable cells of this type" if x == "q_i" else
                      "aᵢ — viable GFP-positive cells / initial cells of this type")
    col1, col2 = st.columns(2)
    n = col1.number_input("Number of cell types", min_value=1, value=5)
    nd = col2.number_input("Number of doses", min_value=1, value=3)
    specific = st.checkbox("Fit a separate k₁ for each dose")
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
    starts = st.number_input("Optimization starts", min_value=1, value=10)
    if upload is None:
        return
    raw = upload.getvalue()
    try:
        frame, doses = observations(raw, names, nd)
    except (ValueError, UnicodeError) as err:
        st.error(str(err))
        return
    if specific and 0 in doses:
        st.warning("At dose zero the acquisition flux is zero. Its dose-specific k₁ estimates are unconstrained by data.")
    key = (hashlib.sha256(raw).hexdigest(), tuple(names), tuple(p), specific, target, weight, starts)
    if st.button("Fit parameters", type="primary"):
        st.session_state.pop("fit", None)
        bar = st.progress(0., text="Fitting parameters")
        try:
            result = fit(frame, names, p, doses, specific, target, weight, starts, bar.progress)
            st.session_state["fit"] = (key, result)
        except (ValueError, RuntimeError) as err:
            st.error(str(err))
        finally:
            bar.empty()
    saved = st.session_state.get("fit")
    if saved and saved[0] == key and len(saved[1]) == 5:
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
        errors = errors[["Outcome", "Observable", "RMSE (fraction)"]]
        st.subheader("RSME")
        st.caption("Each row pools observed dose–time pairs for one outcome. "
                   "Missing values are excluded. All RMSEs are unweighted.")
        st.dataframe(errors, hide_index=True)
        st.download_button("Download RMSE", errors.to_csv(index=False),
                           "rmse_by_outcome.csv", "text/csv")


if __name__ == "__main__":
    main()
