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


DEFAULT_NAMES = ['Monocytes', 'mDC', 'Macrophages', 'B cells', 'T cells']
DEFAULT_SHARES = np.array([[.1342,.0406,.1224,.0490,.6537],
                  [.1247,.0419,.1256,.0483,.6595],
                  [.1164,.0558,.1134,.0479,.6665]])
PUBLISHED = np.array([[27.2936,14.6847,7.9043,4.1e-11,.0537,3.2362],
                      [37.7514,17.386,4.4221,3.8e-12,.12,2.3324],
                      [2.1982,.8952,.4199,.0019,.181,.4639],
                      [4.0811,1.4199,.7567,.0083,.1586,.4158],
                      [.4489,.1023,.0775,.0167,.3585,5.]])

def rhs(state, time, k1, d1, d2, k2):
    P, N, S, L = state
    contact = P * L
    return [-k1*contact - d1*P, d1*P, k1*contact - d2*S, -k2*contact]

def fit_type(frame, name, doses, shares, weight):
    groups = [frame.loc[frame.dose == d].sort_values("time_days") for d in doses]
    observed = np.concatenate([g[[name, "viability"]].to_numpy() for g in groups])
    count = len(doses)
    upper = np.r_[np.full(count, 200.), 5., 5., 25.]

    def differences(theta):
        predictions = []
        for j, g in enumerate(groups):
            grid, idx = np.unique(np.r_[0., g.time_days], return_inverse=True)
            states, info = odeint(rhs, [1., 0., 0., doses[j]*shares[j]], grid,
                                  args=(theta[j], *theta[count:]), full_output=True,
                                  rtol=2e-9, atol=1e-12, mxstep=2000)
            if info['message'] != 'Integration successful.':
                raise RuntimeError(info['message'])
            p, _, a, _ = states[idx[1:]].T
            predictions.append(np.column_stack([a, p+a]))
        return np.concatenate(predictions) - observed

    def residual(theta):
        r = differences(theta) * [1., np.sqrt(weight)]
        return r.T[np.isfinite(observed.T)]

    generic = np.r_[np.geomspace(2., .5, count), .015, .15, 1.]
    alternate = generic * 2
    if name in DEFAULT_NAMES and np.array_equal(doses, [.5, 1., 2.]):
        alternate = PUBLISHED[DEFAULT_NAMES.index(name)]
    best = None
    for start in [alternate, generic]:
        try:
            fit = least_squares(residual, start, bounds=(0, upper), x_scale='jac', max_nfev=350)
        except (RuntimeError, FloatingPointError):
            continue
        if fit.success and (best is None or fit.cost < best.cost):
            best = fit
    if best is None:
        raise ValueError(f"No converged fit for {name}.")
    return best.x, np.sqrt(np.nanmean(differences(best.x)**2, axis=0))


def main():
    import streamlit as st
    st.set_page_config(page_title="LNP separate fitting")
    st.title("LNP separate fitting · Model 1d")
    with st.expander("Model equations and parameters"):
        st.markdown("Each cell type is fitted independently across all doses. Within each fit the equations are")
        st.latex(r"""\begin{aligned}
        \dot P&=-k_1(D)PL-d_1P,&\dot N&=d_1P,\\
        \dot S&=k_1(D)PL-d_2S,&\dot L&=-k_2PL.
        \end{aligned}""")
        st.markdown(r"""
| Symbol | Interpretation |
|---|---|
| $P,S$ | Viable GFP-negative and GFP-positive cells, each divided by the initial cell count of that type. The observation $a_i$ corresponds to $S$. |
| $N$ | Cumulative loss from $P$ through $d_1$. |
| $L$ | Available LNP concentration allocated to this cell type. |
| $k_1(D)$ | Effective GFP acquisition coefficient at dose $D$ (mL/µg/day). |
| $d_1,d_2$ | Loss rates from $P$ and $S$ respectively (per day). |
| $k_2$ | LNP consumption coefficient (per day). |

Initially $P=1$, $N=S=0$, and $L=D\hat p_i(D)$, where the allocation fractions sum to one at each dose.
Only $k_1$ varies across doses within a cell type. Each fit compares $S$ with its own GFP observations and $P+S$ with the same measured global viability series.
""")
    left, right = st.columns(2)
    n = left.number_input("Number of cell types", min_value=1, value=5)
    nd = right.number_input("Number of doses", min_value=1, value=3)
    defaults = DEFAULT_NAMES if n == 5 else [f"Cell {i+1}" for i in range(n)]
    names = [x.strip() for x in st.text_input("Cell types (comma-separated)", ", ".join(defaults), key=f"names{n}").split(",")]
    if len(names)!=n or len(set(names))!=n or "" in names or set(names)&{"dose","time_days","viability"}:
        st.error("Enter one unique name per cell type, distinct from the measurement headers.")
        return
    st.write("Upload one row per dose (µg/mL) and sampling time (days). Enter fractions from 0 to 1. Leave missing observations blank.")
    template = pd.DataFrame(columns=["dose","time_days",*names,"viability"])
    st.download_button("Download CSV template", template.to_csv(index=False), "observations_template.csv")
    upload = st.file_uploader("Observations of aᵢ and global viability",type="csv")
    if upload is None:
        return
    raw = upload.getvalue()
    try:
        frame, doses = observations(raw,names,nd)
    except ValueError as err:
        st.error(str(err))
        return
    shares = np.full((nd,n),1/n)
    if set(names)==set(DEFAULT_NAMES):
        for j, d in enumerate(doses):
            if d in [.5,1.,2.]:
                row = DEFAULT_SHARES[[.5,1.,2.].index(d)]
                shares[j] = row[[DEFAULT_NAMES.index(name) for name in names]] / row.sum()
    allocation = pd.DataFrame(shares,columns=names)
    allocation.insert(0,"dose",doses)
    st.subheader("Initial allocation fractions by dose")
    edited = st.data_editor(allocation,disabled=["dose"],hide_index=True)
    shares = edited[names].to_numpy(dtype=float)
    if not np.isfinite(shares).all() or (shares<0).any() or not np.allclose(shares.sum(axis=1),1,atol=1e-6,rtol=0):
        st.error("Allocation fractions must be nonnegative and sum to one in each row.")
        return
    weight = st.number_input("Global viability weight",min_value=.000001,value=1.,format="%g")
    key = (hashlib.sha256(raw).digest(),tuple(names),shares.tobytes(),weight)
    if st.button("Fit parameters"):
        params, errors = [], []
        try:
            for i, name in enumerate(names):
                rates, rmse = fit_type(frame,name,doses,shares[:,i],weight)
                for label,d,value in zip(["k1"]*nd+["d1","d2","k2"],[*doses,None,None,None],rates):
                    params.append([name,label,d,value])
                errors.extend([[name,"a_i",rmse[0]],[name,"P+S vs global viability",rmse[1]]])
        except (ValueError,RuntimeError) as err:
            st.error(str(err))
            return
        st.session_state["result"] = key, params, errors
    saved = st.session_state.get("result")
    if saved and saved[0]==key:
        for title,rows,cols,filename in [
            ("Fitted parameters",saved[1],["Cell type","Parameter","Dose","Estimate"],"parameters.csv"),
            ("RSME",saved[2],["Outcome","Observable","RMSE (fraction)"],"rmse.csv")]:
            table = pd.DataFrame(rows,columns=cols)
            st.subheader(title)
            st.dataframe(table,hide_index=True)
            st.download_button("Download "+filename,table.to_csv(index=False),filename,"text/csv")


if __name__ == "__main__":
    main()
