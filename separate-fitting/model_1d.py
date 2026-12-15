from io import BytesIO
import hashlib
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import odeint, ODEintWarning
from scipy.optimize import least_squares


DEFAULT_NAMES = ['Monocytes', 'mDC', 'Macrophages', 'B cells', 'T cells']
PUBLISHED = np.array([[27.2936,14.6847,7.9043,4.1e-11,.0537,3.2362],
                      [37.7514,17.386,4.4221,3.8e-12,.12,2.3324],
                      [2.1982,.8952,.4199,.0019,.181,.4639],
                      [4.0811,1.4199,.7567,.0083,.1586,.4158],
                      [.4489,.1023,.0775,.0167,.3585,5.]])

def rhs(state, time, k1, d1, d2, k2):
    P, N, S, L = state
    contact = P * L
    return [-k1*contact - d1*P, d1*P, k1*contact - d2*S, -k2*contact]


LEVELS = ["Low", "Medium", "High"]
REPORTED_RMSE = [[.1565,.1858,.1685],[.1203,.1212,.1017],
                 [.096,.0704,.0957],[.0913,.06,.0519],[.004,.0028,.0068]]


def published_table():
    rows = []
    for i, name in enumerate(DEFAULT_NAMES):
        for j, level in enumerate(LEVELS):
            rows.append([name, level, PUBLISHED[i,j], *PUBLISHED[i,3:], REPORTED_RMSE[i][j]])
    return pd.DataFrame(rows, columns=["Cell type","Dose","k1","d1","d2","k2","GFP RMSE"])


def fit_data(frame, concentrations, shares):
    rows = []
    for i, name in enumerate(DEFAULT_NAMES):
        groups = [frame[frame.dose == level].sort_values("time_days") for level in LEVELS]
        def errors(theta, include_viability=True):
            residuals = []
            for j, group in enumerate(groups):
                times, idx = np.unique(np.r_[0., group.time_days], return_inverse=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ODEintWarning)
                    states = odeint(rhs,[1.,0.,0.,concentrations[j]*shares[j,i]],times,
                                    args=(theta[j],*theta[3:]),rtol=2e-9,atol=1e-12,mxstep=3000)
                p, _, a, _ = states[idx[1:]].T
                delta = a-group[name].to_numpy()
                residuals.append(delta[np.isfinite(group[name])])
                if include_viability and "viability" in group:
                    valid = group.viability.notna()
                    residuals.append((p+a-group.viability.to_numpy())[valid])
            return residuals

        fit = least_squares(lambda x: np.concatenate(errors(x)),PUBLISHED[i],
                            bounds=(0,np.inf),x_scale="jac",max_nfev=500)
        if not fit.success:
            raise ValueError(f"{name}: {fit.message}")
        for j, delta in enumerate(errors(fit.x,False)):
            rows.append([name,LEVELS[j],fit.x[j],*fit.x[3:],np.sqrt(np.mean(delta**2))])
    return pd.DataFrame(rows, columns=published_table().columns)


def main():
    import streamlit as st
    st.title("Model 1d · Separate fits by cell type")
    st.caption("Deliverable 8.3 · Section 2.2.2")
    with st.expander("Model equations and parameter meanings"):
        st.latex(r"""\begin{aligned}
        \dot P&=-k_1(D)PL-d_1P ,&\dot N&=d_1P,\\
        \dot S&=k_1(D)PL-d_2S ,&\dot L&=-k_2PL .
        \end{aligned}""")
        st.markdown(r"""
For each cell type, $P$ and $S$ are the viable GFP-negative and GFP-positive cell counts divided by the initial count of that type. $N$ accumulates deaths from $P$, and $L$ is the available LNP concentration.
Initially $P=1$, $N=S=0$, and $L_i(0;D)=D\hat p_i(D)$, where the allocation fractions sum to one per dose.

Each cell type is fitted independently across all three doses. Its acquisition coefficient $k_1(D)$ varies by dose.
The loss rates $d_1,d_2$ for the two viable states and the extracellular consumption coefficient $k_2$ are shared across its doses.
""")
    st.subheader("Fit uploaded observations")
    st.write("Upload one row per dose and sampling time. The numeric dose is the initial LNP concentration in µg/mL. Cell-type columns contain GFP observations (aᵢ). Enter the five share columns once per dose or repeat the same shares at every time. Add a viability column to include measured viability in the fit.")
    share_cols = ["share_" + name for name in DEFAULT_NAMES]
    cols = ["dose", "time_days", *DEFAULT_NAMES, *share_cols]
    template = pd.DataFrame(columns=cols)
    st.download_button("Download observations template",template.to_csv(index=False),"observations.csv")
    upload = st.file_uploader("Observation CSV",type="csv")
    if upload is None:
        return
    try:
        raw = upload.getvalue()
        frame = pd.read_csv(BytesIO(raw))
        if set(frame.columns) not in (set(cols),set(cols+["viability"])):
            raise ValueError("Use the template headers, with an optional viability column.")
        frame = frame.apply(pd.to_numeric,errors="raise")
        concentrations = np.sort(frame.dose.unique())
        if len(concentrations)!=3 or not np.isfinite(concentrations).all() or concentrations.min()<=0:
            raise ValueError("Enter three distinct positive numeric doses in µg/mL.")
        if frame.duplicated(["dose","time_days"]).any():
            raise ValueError("Use one row per dose and sampling time.")
        groups = frame.groupby("dose")[share_cols]
        if (groups.nunique()!=1).any().any():
            raise ValueError("Supply one consistent value for each allocation fraction at each dose.")
        shares = groups.first().loc[concentrations].to_numpy(float)
        if not np.isfinite(shares).all() or (shares<=0).any() or not np.allclose(shares.sum(axis=1),1,atol=.0002,rtol=0):
            raise ValueError("Enter positive allocation fractions summing to one per dose.")
        shares = shares/shares.sum(axis=1,keepdims=True)
        frame = frame.drop(columns=share_cols)
        frame["dose"] = frame.dose.map(dict(zip(concentrations,LEVELS)))
        if not np.isfinite(frame.time_days).all() or (frame.time_days<0).any():
            raise ValueError("Times must be finite and nonnegative.")
        values = frame.drop(columns=["dose","time_days"])
        if ((values<0)|(values>1)).any().any():
            raise ValueError("Observations must be fractions between zero and one.")
        if (frame[frame.time_days>0].groupby("dose")[DEFAULT_NAMES].count().reindex(LEVELS,fill_value=0)==0).any().any():
            raise ValueError("Each cell type needs positive-time GFP data at each dose.")
        key = (hashlib.sha256(raw).digest(),concentrations.tobytes(),shares.tobytes())
        if st.button("Fit parameters"):
            with st.spinner("Fitting five cell types"):
                st.session_state["section_fit"] = key,fit_data(frame,concentrations,shares)
        saved = st.session_state.get("section_fit")
        if saved and saved[0]==key:
            fitted = saved[1]
            parameters = fitted.drop(columns="GFP RMSE")
            errors = fitted[["Cell type", "Dose", "GFP RMSE"]].rename(
                columns={"GFP RMSE": "RMSE (fraction)"})
            st.subheader("Fitted parameters")
            st.dataframe(parameters, hide_index=True)
            st.download_button("Download parameters", parameters.to_csv(index=False),
                               "fitted_parameters.csv", "text/csv")
            st.subheader("RSME")
            st.dataframe(errors, hide_index=True)
            st.download_button("Download RMSE", errors.to_csv(index=False),
                               "gfp_rmse.csv", "text/csv")
    except (ValueError,RuntimeError,ODEintWarning) as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
