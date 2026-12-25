
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
from scipy.stats import norm, t as t_dist, chi2

st.set_page_config(page_title="Hypothesis Testing Simulator", page_icon="📊", layout="wide")
st.success("Developed By: Zakir Hussain | Government College of Management Sciences, Dir KP")
st.title("Hypothesis Testing Simulator")
st.caption("*An interactive simulator for one-sample and two-sample Z, t and chi-square procedures | Critical-value and p-value approaches")

with st.expander("Welcome! Start here before using the simulator", expanded=False):
    st.markdown("""
    This simulator is a learning tool for practising hypothesis testing. It guides you through
    hypothesis formulation, the test statistic, critical values, rejection regions, p-values,
    statistical decisions, and conclusions.

    **How to use it**
    1. Select the statistical test from the sidebar.
    2. Enter the values from your textbook or practice problem.
    3. Choose the significance level (α) and the correct alternative hypothesis.
    4. Run through the results, including the graph and both decision methods.
    5. Write your own interpretation of the conclusion.

    **Two ways to make a decision**
    - **Critical-value method:** Determine whether the test statistic falls in the rejection region.
    - **P-value method:** Reject H₀ when the p-value is less than or equal to α; otherwise, do not reject H₀.

    **Remember:** Choose the test based on the parameter, study design, and assumptions, not simply
    on the sample size. A failure to reject H₀ does not prove that H₀ is true. Always check the
    assumptions and explain the result in the context of the problem.
    """)

TESTS = {
    "One-sample Z-test for a mean": "z_mean_1",
    "Two-sample Z-test for means": "z_mean_2",
    "One-sample Z-test for a proportion": "z_prop_1",
    "Two-sample Z-test for proportions": "z_prop_2",
    "One-sample t-test": "t_1",
    "Independent two-sample t-test (pooled)": "t_pooled",
    "Independent two-sample t-test (Welch)": "t_welch",
    "Paired-sample t-test": "t_paired",
    "Chi-square goodness-of-fit": "chi_gof",
    "Chi-square test of independence": "chi_ind",
    "Chi-square test of homogeneity": "chi_hom",
    "Chi-square test for one population variance": "chi_var",
}
TAILS = {"Two-tailed": "two", "Left-tailed": "left", "Right-tailed": "right"}

def parse_raw_values(raw, label):
    try:
        values = np.array([float(v.strip()) for v in raw.replace("\n", ",").split(",") if v.strip() != ""], dtype=float)
    except ValueError:
        raise ValueError(f"{label}: enter numeric values separated by commas or new lines.")
    if len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError(f"{label}: enter at least two valid numeric observations.")
    return values

def fmt(x, digits=5):
    return f"{x:.{digits}f}" if np.isfinite(x) else str(x)

def tail_prob(dist, stat, tail, df=None):
    cdf = dist.cdf(stat, df) if df is not None else dist.cdf(stat)
    sf = dist.sf(stat, df) if df is not None else dist.sf(stat)
    if tail == "left": return float(cdf)
    if tail == "right": return float(sf)
    return float(min(1.0, 2 * min(cdf, sf)))

def critical_values(dist, alpha, tail, df=None):
    q = lambda p: dist.ppf(p, df) if df is not None else dist.ppf(p)
    if tail == "left": return [float(q(alpha))]
    if tail == "right": return [float(q(1-alpha))]
    return [float(q(alpha/2)), float(q(1-alpha/2))]

def make_plot(dist_name, stat, alpha, tail, pvalue, df=None, p_mode=False, critical=None):
    if dist_name == "Z":
        dist, lo, hi = norm, -4.5, 4.5
        pdf = lambda x: norm.pdf(x)
    elif dist_name == "t":
        dist = t_dist
        lim = max(4.5, min(10, abs(float(t_dist.ppf(0.0005, df))) if df and df > 0 else 5))
        lo, hi = -lim, lim
        pdf = lambda x: t_dist.pdf(x, df)
    else:
        dist = chi2
        lo = 0
        hi = max(12, float(chi2.ppf(0.9995, df)) if df and df > 0 else 20,
                 float(stat)*1.25)
        pdf = lambda x: chi2.pdf(x, df)
    x = np.linspace(lo, hi, 900)
    y = pdf(x)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=f"{dist_name} density",
                             line=dict(width=3), hovertemplate="x=%{x:.4f}<br>Density=%{y:.5f}<extra></extra>"))
    if p_mode:
        if tail == "left":
            mask = x <= stat
        elif tail == "right":
            mask = x >= stat
        else:
            if dist_name == "Chi-square":
                lower_cut = dist.ppf(pvalue/2, df)
                upper_cut = dist.isf(pvalue/2, df)
                mask = (x <= lower_cut) | (x >= upper_cut)
            else:
                mask = (x <= -abs(stat)) | (x >= abs(stat))
        fig.add_trace(go.Scatter(x=x[mask], y=y[mask], fill="tozeroy", mode="lines",
                                 line=dict(width=0), name=f"P-value area ({pvalue:.5g})",
                                 hoverinfo="skip"))
    else:
        if tail == "left":
            mask = x <= critical[0]
        elif tail == "right":
            mask = x >= critical[0]
        else:
            mask = (x <= critical[0]) | (x >= critical[1])
        fig.add_trace(go.Scatter(x=x[mask], y=y[mask], fill="tozeroy", mode="lines",
                                 line=dict(width=0), name="Rejection region", hoverinfo="skip"))
        if tail == "two":
            fig.add_vline(x=critical[1], line_dash="dash", line_color="firebrick")
        fig.add_vline(x=critical[0], line_dash="dash", line_color="firebrick",
                      annotation_text=f"Critical = {critical[0]:.4g}")
    fig.add_vline(x=stat, line_color="darkorange", line_width=3,
                  annotation_text=f"Observed = {stat:.4g}", annotation_position="top")
    fig.update_layout(height=430, margin=dict(l=20,r=20,t=55,b=20),
                      xaxis_title="Test statistic", yaxis_title="Probability density",
                      legend=dict(orientation="h", y=1.12), hovermode="x")
    return fig

def result_panel(title, formula, substitution, stat, dist_name, df, alpha, tail, pvalue, critical, conclusion):
    st.subheader(title)
    st.markdown("**1. Hypotheses**")
    st.latex("H_0: " + result_h0 + r" \qquad H_1: " + result_h1)
    st.markdown(f"**2. Significance level:** α = {alpha:g}  |  **Alternative:** {tail.title()}-tailed")
    st.markdown("**3. Test statistic**")
    st.latex(formula)
    st.markdown(f"Substitution: `{substitution}`")
    st.markdown(f"**Observed statistic:** {dist_name} = **{stat:.5f}**" +
                (f"  |  **df = {df:.4f}**" if df is not None else ""))
    st.markdown("**4. Critical-value approach**")
    st.write("Critical value(s):", ", ".join(fmt(c) for c in critical))
    if tail == "left":
        critical_reject = stat <= critical[0]
        region_text = f"Reject H₀ when statistic ≤ {critical[0]:.5f}."
    elif tail == "right":
        critical_reject = stat >= critical[0]
        region_text = f"Reject H₀ when statistic ≥ {critical[0]:.5f}."
    else:
        critical_reject = stat <= critical[0] or stat >= critical[1]
        region_text = f"Reject H₀ when statistic ≤ {critical[0]:.5f} or statistic ≥ {critical[1]:.5f}."
    st.write(region_text)
    st.write(f"Observed statistic = {stat:.5f}; critical-value decision: **{'Reject H₀' if critical_reject else 'Do not reject H₀'}**.")
    st.plotly_chart(make_plot(dist_name, stat, alpha, tail, pvalue, df, False, critical),
                    use_container_width=True, key=f"crit_{title}")
    st.markdown("**5. P-value approach**")
    st.write(f"P-value = **{pvalue:.6g}**; α = **{alpha:g}**.")
    st.write(f"Since p-value {'≤' if pvalue <= alpha else '>'} α, the decision is **{'Reject H₀' if pvalue <= alpha else 'Do not reject H₀'}**.")
    st.plotly_chart(make_plot(dist_name, stat, alpha, tail, pvalue, df, True, critical),
                    use_container_width=True, key=f"p_{title}")
    st.markdown("**6. Conclusion**")
    if pvalue <= alpha:
        st.success(conclusion)
    else:
        st.info(conclusion)

def set_hypotheses(parameter, null_value, tail):
    if tail == "left":
        return f"{parameter} = {null_value}", f"{parameter} < {null_value}"
    if tail == "right":
        return f"{parameter} = {null_value}", f"{parameter} > {null_value}"
    return f"{parameter} = {null_value}", f"{parameter} ≠ {null_value}"

def run_test():
    global result_h0, result_h1
    test_name = st.session_state.test_name
    code = TESTS[test_name]
    alpha = st.selectbox("Significance level (α)", [0.01, 0.05, 0.10], index=1)
    tail_label = st.radio("Alternative hypothesis", list(TAILS.keys()), horizontal=True,
                          index=0 if code not in ("chi_var",) else 2)
    tail = TAILS[tail_label]
    if code.startswith("chi_") and code in ("chi_gof","chi_ind","chi_hom"):
        tail = "right"
        st.caption("Chi-square fit, independence and homogeneity tests are right-tailed.")
    st.divider()

    if code == "z_mean_1":
        st.markdown("**Use when:** testing one population mean with a known population standard deviation σ.")
        n=st.number_input("Sample size (n)", min_value=2, value=36)
        xbar=st.number_input("Sample mean (x̄)", value=52.0)
        mu=st.number_input("Hypothesized population mean (μ₀)", value=50.0)
        sigma=st.number_input("Known population SD (σ)", min_value=0.000001, value=6.0)
        stat=(xbar-mu)/(sigma/np.sqrt(n)); df=None
        formula=r"Z=\frac{\bar X-\mu_0}{\sigma/\sqrt n}"
        sub=f"({xbar} − {mu}) / ({sigma} / √{n})"
        param="μ"; null=mu
        dist_name="Z"; dist=norm
        note="Independent random observations; population σ known; population normal or sample sufficiently large for the CLT."
    elif code == "z_mean_2":
        st.markdown("**Use when:** comparing two independent population means when both population SDs are known.")
        c1,c2=st.columns(2)
        with c1:
            n1=st.number_input("Sample 1 size", min_value=2, value=40); m1=st.number_input("Sample 1 mean", value=72.0); s1=st.number_input("Population 1 SD", min_value=0.000001,value=10.0)
        with c2:
            n2=st.number_input("Sample 2 size", min_value=2, value=35); m2=st.number_input("Sample 2 mean", value=68.0); s2=st.number_input("Population 2 SD", min_value=0.000001,value=9.0)
        d0=st.number_input("Hypothesized difference (μ₁−μ₂)", value=0.0)
        se=np.sqrt(s1*s1/n1+s2*s2/n2); stat=((m1-m2)-d0)/se; df=None
        formula=r"Z=\frac{(\bar X_1-\bar X_2)-\Delta_0}{\sqrt{\sigma_1^2/n_1+\sigma_2^2/n_2}}"
        sub=f"[({m1} − {m2}) − {d0}] / √({s1}²/{n1} + {s2}²/{n2})"
        param="μ₁−μ₂"; null=d0; dist_name="Z"; dist=norm
        note="Two independent random samples; both population SDs known; each population normal or samples large enough for a normal approximation."
    elif code == "z_prop_1":
        st.markdown("**Use when:** testing one population proportion.")
        n=st.number_input("Sample size (n)", min_value=2,value=200); x=st.number_input("Number of successes (x)", min_value=0,value=112)
        p0=st.number_input("Hypothesized proportion (p₀)", min_value=0.0001,max_value=0.9999,value=0.5)
        if x>n: st.error("Success count cannot exceed sample size."); return
        ph=x/n; se=np.sqrt(p0*(1-p0)/n); stat=(ph-p0)/se; df=None
        formula=r"Z=\frac{\hat p-p_0}{\sqrt{p_0(1-p_0)/n}}"
        sub=f"({x}/{n} − {p0}) / √[{p0}(1−{p0})/{n}]"
        param="p"; null=p0; dist_name="Z"; dist=norm
        note="Random independent Bernoulli observations; null-based expected successes np₀ and failures n(1−p₀) should generally each be at least 5 (some courses use 10)."
        st.write(f"Sample proportion: p̂ = {ph:.5f}")
        if min(n*p0,n*(1-p0))<5: st.warning("Normal approximation may be poor: under H₀, expected successes or failures are below 5.")
    elif code == "z_prop_2":
        st.markdown("**Use when:** comparing two independent population proportions. The standard test uses a pooled estimate under H₀: p₁=p₂.")
        c1,c2=st.columns(2)
        with c1:
            n1=st.number_input("Group 1 size",min_value=2,value=150); x1=st.number_input("Group 1 successes",min_value=0,value=90)
        with c2:
            n2=st.number_input("Group 2 size",min_value=2,value=140); x2=st.number_input("Group 2 successes",min_value=0,value=70)
        if x1>n1 or x2>n2: st.error("Success count cannot exceed its group size."); return
        d0=st.number_input("Hypothesized difference (p₁−p₂)",value=0.0)
        if d0 == 0:
            pooled=(x1+x2)/(n1+n2)
            se=np.sqrt(pooled*(1-pooled)*(1/n1+1/n2))
            stat=(x1/n1-x2/n2)/se
            formula=r"Z=\frac{\hat p_1-\hat p_2}{\sqrt{\hat p(1-\hat p)(1/n_1+1/n_2)}}"
            sub=f"({x1}/{n1} − {x2}/{n2}) / √[{pooled:.5f}(1−{pooled:.5f})(1/{n1}+1/{n2})]"
            if min(n1*pooled,n1*(1-pooled),n2*pooled,n2*(1-pooled))<5:
                st.warning("At least one pooled expected cell count is below 5; consider an exact method.")
        else:
            p1=x1/n1
            p2=x2/n2
            q1=1-p1
            q2=1-p2
            se=np.sqrt(p1*q1/n1+p2*q2/n2)
            stat=((p1-p2)-d0)/se
            formula=r"Z=\frac{(\hat p_1-\hat p_2)-\delta_0}{\sqrt{\frac{\hat p_1q_1}{n_1}+\frac{\hat p_2q_2}{n_2}}}"
            sub=f"(({p1:.5f} − {p2:.5f}) − {d0}) / √[{p1:.5f}×{q1:.5f}/{n1} + {p2:.5f}×{q2:.5f}/{n2}]"
        df=None
        param="p₁−p₂"; null=d0; dist_name="Z"; dist=norm
        note="Independent groups; binary outcome. For zero hypothesized difference, pooled standard error is used. For nonzero hypothesized difference, unpooled standard error is used."
    elif code in ("t_1","t_pooled","t_welch"):
        if code == "t_1":
            st.markdown("**Use when:** testing one population mean with unknown population SD.")
            entry = st.radio("Data entry method", ["Summary statistics", "Raw observations"], horizontal=True, key="t1_entry")
            mu=st.number_input("Hypothesized mean", value=20.0)
            if entry == "Raw observations":
                raw=st.text_area("Sample observations (comma-separated or one per line)", "12, 15, 14, 18, 16", key="t1_raw")
                try: values=parse_raw_values(raw, "Sample observations")
                except ValueError as e: st.error(str(e)); return
                n=len(values); m=float(np.mean(values)); s=float(np.std(values, ddof=1)); sv=s*s
                with st.expander("Show calculated values"):
                    st.latex(r"\bar{x}=\frac{\sum x_i}{n}")
                    st.write(f"Sample size: n = {n}")
                    st.write(f"Sample mean: x̄ = {m:.6g}")
                    st.latex(r"s^2=\frac{\sum (x_i-\bar{x})^2}{n-1}")
                    st.write(f"Sample variance: s² = {sv:.6g}")
                    st.write(f"Sample standard deviation: s = {s:.6g}")
            else:
                n=st.number_input("Sample size",min_value=2,value=16); m=st.number_input("Sample mean",value=21.5); s=st.number_input("Sample SD",min_value=0.000001,value=4.0); sv=s*s
            if s <= 0: st.error("Sample standard deviation must be positive."); return
            df=n-1; stat=(m-mu)/(s/np.sqrt(n)); formula=r"t=\frac{\bar X-\mu_0}{s/\sqrt n}"; sub=f"({m} − {mu}) / ({s}/√{n})"; param="μ"; null=mu
            note="Random independent observations; quantitative outcome; population approximately normal for small n, with no severe outliers. For large n, t inference is more robust."
        else:
            st.markdown("**Use when:** comparing two independent means with unknown population SDs.")
            entry = st.radio("Data entry method", ["Summary statistics", "Raw observations"], horizontal=True, key=f"{code}_entry")
            d0=st.number_input("Hypothesized difference (μ₁−μ₂)",value=0.0)
            if entry == "Raw observations":
                c1,c2=st.columns(2)
                with c1: raw1=st.text_area("Group 1 observations", "12, 15, 14, 18, 16", key=f"{code}_raw1")
                with c2: raw2=st.text_area("Group 2 observations", "10, 13, 12, 15, 14", key=f"{code}_raw2")
                try: v1=parse_raw_values(raw1,"Group 1 observations"); v2=parse_raw_values(raw2,"Group 2 observations")
                except ValueError as e: st.error(str(e)); return
                n1,n2=len(v1),len(v2); m1,m2=float(np.mean(v1)),float(np.mean(v2)); s1,s2=float(np.std(v1,ddof=1)),float(np.std(v2,ddof=1))
                with st.expander("Show calculated values"):
                    st.write(f"Group 1: n₁ = {n1}, mean = {m1:.6g}, variance = {s1*s1:.6g}, SD = {s1:.6g}")
                    st.write(f"Group 2: n₂ = {n2}, mean = {m2:.6g}, variance = {s2*s2:.6g}, SD = {s2:.6g}")
            else:
                c1,c2=st.columns(2)
                with c1:
                    n1=st.number_input("Sample 1 size",min_value=2,value=20); m1=st.number_input("Sample 1 mean",value=78.0); s1=st.number_input("Sample 1 SD",min_value=0.000001,value=8.0)
                with c2:
                    n2=st.number_input("Sample 2 size",min_value=2,value=18); m2=st.number_input("Sample 2 mean",value=73.0); s2=st.number_input("Sample 2 SD",min_value=0.000001,value=9.0)
            if s1 <= 0 or s2 <= 0: st.error("Sample standard deviations must be positive."); return
            if code=="t_pooled":
                sp2=((n1-1)*s1*s1+(n2-1)*s2*s2)/(n1+n2-2); sp=np.sqrt(sp2)
                se=sp*np.sqrt(1/n1+1/n2); df=n1+n2-2
                formula=r"t=\frac{(\bar X_1-\bar X_2)-\Delta_0}{s_p\sqrt{1/n_1+1/n_2}},\quad s_p^2=\frac{(n_1-1)s_1^2+(n_2-1)s_2^2}{n_1+n_2-2}"
                sub=f"[({m1}−{m2})−{d0}] / [{sp:.5f}√(1/{n1}+1/{n2})]"
                note="Independent random samples; approximately normal populations for small samples; equal population variances are assumed."
                with st.expander("Show calculated values"):
                    st.write(f"Sample variances: s₁² = {s1*s1:.6g}; s₂² = {s2*s2:.6g}")
                    st.write(f"Pooled variance: sₚ² = {sp2:.6g}; pooled SD: sₚ = {sp:.6g}")
            else:
                a=s1*s1/n1; b=s2*s2/n2; se=np.sqrt(a+b)
                df=(a+b)**2/(a*a/(n1-1)+b*b/(n2-1))
                formula=r"t=\frac{(\bar X_1-\bar X_2)-\Delta_0}{\sqrt{s_1^2/n_1+s_2^2/n_2}}"
                sub=f"[({m1}−{m2})−{d0}] / √({s1}²/{n1}+{s2}²/{n2})"
                note="Independent random samples; do not assume equal population variances; approximate normality/no severe outliers for small samples."
                with st.expander("Show calculated values"):
                    st.write(f"Sample variances: s₁² = {s1*s1:.6g}; s₂² = {s2*s2:.6g}")
                    st.write(f"Standard error = {se:.6g}; Welch degrees of freedom = {df:.6g}")
            stat=((m1-m2)-d0)/se; param="μ₁−μ₂"; null=d0
        dist_name="t"; dist=t_dist
    elif code == "t_paired":
        st.markdown("**Use when:** the same people/items are measured twice, or observations are naturally matched.")
        entry=st.radio("Data entry method",["Summary statistics of differences","Raw paired observations","Raw paired differences"],horizontal=True,key="paired_entry")
        d0=st.number_input("Hypothesized mean difference (μd₀)",value=0.0)
        if entry == "Summary statistics of differences":
            n=st.number_input("Number of paired differences (n)",min_value=2,value=12); md=st.number_input("Mean paired difference (d̄)",value=2.4); sd=st.number_input("SD of paired differences (sᵈ)",min_value=0.000001,value=3.0)
        elif entry == "Raw paired differences":
            raw=st.text_area("Paired differences (comma-separated or one per line)","2, 1, 3, 4, 2",key="paired_diff_raw")
            try: diffs=parse_raw_values(raw,"Paired differences")
            except ValueError as e: st.error(str(e)); return
            n=len(diffs); md=float(np.mean(diffs)); sd=float(np.std(diffs,ddof=1))
            with st.expander("Show calculated values"):
                st.write(f"Number of pairs: n = {n}; mean difference = {md:.6g}; variance = {sd*sd:.6g}; SD = {sd:.6g}")
        else:
            c1,c2=st.columns(2)
            with c1: raw1=st.text_area("Before Measurements", "12, 15, 14, 18, 16",key="paired_raw1")
            with c2: raw2=st.text_area("After Measurements", "10, 14, 11, 15, 14",key="paired_raw2")
            try: v1=parse_raw_values(raw1,"Before Measurements"); v2=parse_raw_values(raw2,"After Measurements")
            except ValueError as e: st.error(str(e)); return
            if len(v1)!=len(v2): st.error("The two paired lists must contain the same number of observations."); return
            diffs=v2-v1; n=len(diffs); md=float(np.mean(diffs)); sd=float(np.std(diffs,ddof=1))
            with st.expander("Show calculated values"):
                st.write(f"Number of pairs: n = {n}; mean difference = {md:.6g}; variance of differences = {sd*sd:.6g}; SD of differences = {sd:.6g}")
        if sd <= 0: st.error("SD of paired differences must be positive."); return
        df=n-1; stat=(md-d0)/(sd/np.sqrt(n)); formula=r"t=\frac{\bar d-\mu_{d0}}{s_d/\sqrt n}"; sub=f"({md} − {d0}) / ({sd}/√{n})"; param="μd"; null=d0; dist_name="t"; dist=t_dist
        note="Paired observations; analyze within-pair differences. Differences should be independent across pairs and approximately normal for small n."
    elif code == "chi_var":
        st.markdown("**Use when:** testing a single normally distributed population variance σ².")
        entry=st.radio("Data entry method",["Summary statistics","Raw observations"],horizontal=True,key="chi_var_entry")
        if entry == "Raw observations":
            raw=st.text_area("Sample observations (comma-separated or one per line)","12, 15, 14, 18, 16",key="chi_var_raw")
            try: values=parse_raw_values(raw,"Sample observations")
            except ValueError as e: st.error(str(e)); return
            n=len(values); sv=float(np.var(values,ddof=1))
            with st.expander("Show calculated values"):
                st.write(f"Sample size: n = {n}; sample variance: s² = {sv:.6g}; sample SD = {np.sqrt(sv):.6g}")
        else:
            n=st.number_input("Sample size",min_value=2,value=20); sv=st.number_input("Sample variance (s²)",min_value=0.000001,value=25.0)
        v0=st.number_input("Hypothesized population variance (σ₀²)",min_value=0.000001,value=16.0)
        if sv <= 0: st.error("Sample variance must be positive."); return
        df=n-1; stat=(df*sv)/v0; formula=r"\chi^2=\frac{(n-1)s^2}{\sigma_0^2}"; sub=f"({n}−1)×{sv}/{v0}"; param="σ²"; null=v0; dist_name="Chi-square"; dist=chi2
        note="A random sample from a normally distributed population is essential. This test is sensitive to non-normality."
    elif code == "chi_gof":
        st.markdown("**Use when:** comparing observed counts in one categorical variable with a specified theoretical distribution.")
        raw_o=st.text_input("Observed frequencies (comma-separated)", "18,22,20,40")
        expected_method=st.radio("Expected frequencies",["Enter expected counts","Calculate from hypothesized proportions", "Calculate from a theoretical distribution"], horizontal=True)
        if expected_method == "Enter expected counts":
            raw_e=st.text_input("Expected frequencies (counts, comma-separated)", "25,25,25,25")
        else:
            k_guess=len([v for v in raw_o.split(",") if v.strip()])
            equal=st.checkbox("All categories have equal expected proportions",value=True)
            if equal:
                proportions=np.repeat(1.0/max(k_guess,1),max(k_guess,1))
            else:
                raw_p=st.text_input("Hypothesized proportions (comma-separated)", "0.25,0.25,0.25,0.25")
                try: proportions=np.array([float(v.strip()) for v in raw_p.split(",")])
                except ValueError: st.error("Enter valid numeric hypothesized proportions."); return
            raw_e=None
        try:
            obs=np.array([float(v.strip()) for v in raw_o.split(",")])
            if expected_method == "Calculate from hypothesized proportions":
                if len(proportions)!=len(obs) or np.any(proportions<=0) or not np.isclose(proportions.sum(),1):
                    raise ValueError("Hypothesized proportions must be positive, match the number of categories, and sum to 1.")
                exp=obs.sum()*proportions
            else:
                exp=np.array([float(v.strip()) for v in raw_e.split(",")])
            if len(obs)<2 or len(obs)!=len(exp) or not np.all(np.isfinite(obs)) or not np.all(np.isfinite(exp)) or np.any(obs<0) or np.any(exp<=0) or not np.allclose(obs,np.round(obs)):
                raise ValueError("Invalid frequency lists.")
            if not np.isclose(obs.sum(),exp.sum()):
                raise ValueError("Expected frequencies must sum to the same total as observed frequencies.")
        except Exception as e:
            st.error(f"Check the frequency lists. They must have equal length, nonnegative whole-number observed counts, positive expected counts, and matching totals. {e}")
            return
        k=len(obs); df=k-1
        stat=float(np.sum((obs-exp)**2/exp))
        formula=r"\chi^2=\sum_{i=1}^{k}\frac{(O_i-E_i)^2}{E_i},\quad df=k-1"
        sub=f"Σ(Oᵢ−Eᵢ)²/Eᵢ across {k} categories"
        param="category probabilities"; null="the specified proportions"; dist_name="Chi-square"; dist=chi2; tail="right"
        note="One random sample; categories are mutually exclusive and exhaustive; expected counts should generally be at least 5. If distribution parameters are estimated from the sample, subtract the number estimated from df."
        with st.expander("Show calculated values"):
            st.write("Observed and expected frequencies", pd.DataFrame({"Observed":obs.astype(int),"Expected":exp}))
            st.latex(r"E_i=Np_i")
        if np.any(exp<5): st.warning("Some expected frequencies are below 5; the chi-square approximation may be unreliable.")
    else:
        st.markdown("**Enter a contingency table**. Rows and columns represent categories. Use comma-separated counts, one row per line.")
        st.caption("Example: 20,30,10 on the first line and 15,25,20 on the second line.")
        raw=st.text_area("Observed frequency table", "20,30,10\n15,25,20", height=110)
        try:
            table=np.array([[float(v.strip()) for v in line.split(",")] for line in raw.strip().splitlines()])
            if table.ndim!=2 or min(table.shape)<2 or not np.all(np.isfinite(table)) or np.any(table<0) or not np.allclose(table, np.round(table)):
                raise ValueError()
            if np.any(table.sum(axis=0)==0) or np.any(table.sum(axis=1)==0): raise ValueError()
        except Exception:
            st.error("Enter a rectangular table with at least 2 rows and 2 columns of nonnegative whole-number counts; no row or column may total zero.")
            return
        expected=np.outer(table.sum(axis=1),table.sum(axis=0))/table.sum()
        stat=float(np.sum((table-expected)**2/expected)); df=(table.shape[0]-1)*(table.shape[1]-1)
        formula=r"\chi^2=\sum\frac{(O-E)^2}{E},\quad E_{ij}=\frac{(\text{row total})(\text{column total})}{N}"
        sub=f"Σ(O−E)²/E across {table.size} cells"
        param="association / category distribution"; null="no association / same distributions"
        dist_name="Chi-square"; dist=chi2; tail="right"
        note="Independent observations; categories are mutually exclusive; expected cell counts should generally be at least 5 (rules vary by textbook)."
        with st.expander("Show calculated values"):
            st.write("Observed counts", pd.DataFrame(table))
            st.write("Expected counts", pd.DataFrame(expected).round(3))
            st.latex(r"E_{ij}=\frac{(\text{row total})(\text{column total})}{N}")
        if np.any(expected<5): st.warning("Some expected cell counts are below 5. The chi-square approximation may be unreliable; consider combining categories only when substantively justified or using an exact procedure.")
        if code=="chi_ind": st.info("Interpretation: tests whether the two categorical variables are associated in one population.")
        else: st.info("Interpretation: tests whether category distributions are the same across populations/groups.")
        st.write("Total N:", int(table.sum()))
    # Distribution and inference
    pvalue=tail_prob(dist,stat,tail,df)
    critical=critical_values(dist,alpha,tail,df)
    result_h0,result_h1=set_hypotheses(param,null,tail)
    decision=pvalue<=alpha
    if code == "chi_gof":
        result_h0,result_h1=("The population category proportions follow the specified distribution",
                             "The population category proportions do not follow the specified distribution")
    elif code == "chi_ind":
        result_h0,result_h1=("The two categorical variables are independent",
                             "The two categorical variables are associated")
    elif code == "chi_hom":
        result_h0,result_h1=("The category distribution is the same across the populations/groups",
                             "At least one population/group has a different category distribution")
    st.divider()
    st.subheader("Assumptions and conditions")
    st.write(note)
    result_panel(test_name,formula,sub,stat,dist_name,df,alpha,tail,pvalue,critical,
                 ("Reject H₀. There is sufficient statistical evidence, at the selected significance level, to support the alternative hypothesis."
                  if decision else "Do not reject H₀. The sample does not provide sufficient statistical evidence, at the selected significance level, to support the alternative hypothesis."))

with st.sidebar:
    st.header("Choose a procedure")
    st.selectbox("Statistical test", list(TESTS.keys()), key="test_name")
    st.markdown("---")
    st.markdown("### How to use")
    st.write("1. Select a test.")
    st.write("2. Enter sample information.")
    st.write("3. Choose α and H₁ direction.")
    st.write("4. Compare the critical-value and p-value methods.")
    st.caption("This is an educational aid. Check assumptions and study the worked steps, not only the final decision.")

try:
    run_test()
except (ValueError, ZeroDivisionError, FloatingPointError) as e:
    st.error(f"Input/calculation issue: {e}. Check that all standard deviations and hypothesized variances are positive and that counts are valid.")
    st.divider()
with st.expander("User Guide", expanded=False):
    st.markdown("""
**1. Introduction**:
Welcome to the Interactive Hypothesis Testing Simulator.
This application is designed to help undergraduate students in order to understand and practise hypothesis testing through interactive examples.
It covers Z-tests, t-tests, and chi-square tests. Rather than simply producing a final answer, the simulator guides you through the important stages of hypothesis testing, including:
- Formulating the null and alternative hypotheses
- Selecting the appropriate significance level.
- Calculating the test statistic
- Determining critical values.
- Understanding rejection and non-rejection regions
- Calculating and interpreting the p-value
- Making a statistical decision
- Drawing a conclusion in the context of the problem

**The simulator demonstrates two approaches to hypothesis testing:**
The **Critical-value approach** compare the calculated test statistic with the critical value(s).

**The P-value approach** compare the p-value with the selected significance level.
Both approaches should lead to the same statistical decision, apart from possible rounding differences.

**2. Understanding the Two Approaches:**
- In **Critical-value approach,** the calculated test statistic is compared with the critical value obtained from the relevant probability distribution.
If the test statistic falls in the rejection region, reject the null hypothesis.
If it does not fall in the rejection region, fail to reject the null hypothesis.
The simulator displays the critical value(s) and illustrates the rejection region graphically.

- The **p-value** measures how unusual the observed test statistic, or a more extreme result, would be if the null hypothesis were true.
- **Compare the p-value with the significance level (α):**
If p-value ≤ α, **reject the null hypothesis.**
If p-value > α, fail to reject the null hypothesis.
- Important: A p-value is not the probability that the null hypothesis is true.

**3. How to Use the Simulator:**
Follow these steps when solving a hypothesis-testing problem.
- Step 1: Select the appropriate test
- Step 2: Enter the sample information, hypothesized parameter, and other values requested by the selected test.
Check your entries carefully. For example, distinguish between population standard deviation (σ) and sample standard deviation (s).

- Step 3: Choose the significance level (α), such as:
- 0.01 (1%)
- 0.05 (5%)
- 0.10 (10%), 
Unless your question specifies otherwise, use the significance level given in the problem.
- Step 4: Select the alternative hypothesis or tail
- Step 5: Run the test
- Step 6: Study the results
- Step 7: Interpret the conclusion. Do not stop at the numerical decision. Explain what the result means in the context of the original problem.

**4. Which Test Should I Select?**:
Use the following guide to identify the appropriate procedure.

- **One-sample Z-test for a mean**:
One population mean, known population standard deviation
- **Two-sample Z-test for means**:
Difference between two independent population means, both population standard deviations known
- **One-sample Z-test for a proportion**:
One population proportion
- **Two-sample pooled Z-test for proportions**
Difference between two independent population proportions under H₀: p₁ = p₂
- **One-sample t-test**
One population mean, population standard deviation unknown
- **Independent two-sample pooled t-test**
Difference between two independent means, equal variances assumed
- **Independent two-sample Welch t-test**
Difference between two independent means, equal variances not assumed
- **Paired-sample t-test**
Mean difference between paired or related observations
- **Chi-square test for one population variance**
Hypothesis about one population variance or standard deviation under normality
- **Chi-square goodness-of-fit test**
Comparison of observed and expected categorical frequencies
- **Chi-square test of independence**
Association between two categorical variables in one population
- **Chi-square test of homogeneity**
Comparison of categorical distributions across populations or groups

A note about selecting tests: The sample size alone does not determine whether you should use a Z-test or t-test. Consider the parameter being tested, whether the population standard deviation is known, the sampling design, and the assumptions of the procedure.

**5. Understanding the Main Results:**
When you run a test, pay attention to the following outputs.

- **Test statistic:**
The test statistic measures how far the sample result is from the value specified under the null hypothesis, expressed in units of its standard error or through the relevant test distribution.

- **Degrees of freedom (df):**
Degrees of freedom are used to determine the appropriate reference distribution for certain tests, particularly t-tests and chi-square tests.

- **Critical value(s)-**
These are the boundary values separating the rejection and non-rejection regions for the selected significance level and alternative hypothesis.

- **Rejection region:**
The rejection region contains values of the test statistic that provide sufficient evidence against the null hypothesis at the selected significance level.

- **P-value:**
The p-value indicates how extreme the observed result is under the assumption that the null hypothesis is true.

- **Decision:**
The simulator indicates whether to reject or fail to reject the null hypothesis.

- **Conclusion:**
The conclusion translates the statistical decision into an interpretation related to the original problem.

**6. Important Statistical Interpretations:**
Remember these rules when writing your answers:
- Rejecting H₀ means that the sample provides sufficient statistical evidence in favour of H₁ at the selected significance level.
- Failing to reject H₀ does not prove that H₀ is true.
- Statistical significance does not necessarily mean practical importance.
- A statistically significant result does not automatically establish causation.
- The validity of a statistical test depends on whether its assumptions and conditions are reasonably satisfied.

**7. Special Instructions for Certain Tests:**
- **Paired-sample t-test:**
This simulator requires you to enter the paired differences rather than the two original sets of observations. Calculate each difference consistently, for example, before minus after.
- **Independent two-sample t-tests:**
Use the pooled t-test when the equal-population-variance assumption is justified. Use Welch's t-test when equal variances are not assumed. The two procedures are not interchangeable.
- **Chi-square goodness-of-fit:**
Enter observed and expected frequencies. Expected frequencies must be appropriate for the null hypothesis and must sum to the observed total.
- **Chi-square tests of independence and homogeneity:**
These procedures use contingency tables. The observed frequencies should be non-negative counts, and the expected frequencies and sampling assumptions should be examined.
- **Chi-square test for one population variance**
This procedure assumes that the population is normally distributed. Its validity is particularly sensitive to departures from normality.

**8. How to Practise Effectively:**
To get the maximum benefit from this simulator:
- First, solve a textbook problem manually.
- Enter the same information into the simulator.
- Compare your calculated test statistic with the simulator's result.
- Calculate the critical value independently and compare it with the displayed value.
- Calculate or verify the p-value.
- Compare the decisions from both approaches.
- Write your own conclusion before reading the simulator's conclusion.
- Change the significance level and observe how the decision may change.
- Try left-tailed, right-tailed, and two-tailed alternatives where appropriate.
- Practise with different numerical values rather than relying on one example.

**9. Final Advice:**
The purpose of this simulator is not to replace your understanding of hypothesis testing or your textbook calculations. It is a learning tool that helps you connect mathematical procedures with graphical representations and statistical interpretations.
Do not merely memorise which button to click. Understand why a particular test is selected, how its statistic is calculated, and what its result tells you.
The real objective is to develop the ability to solve and interpret hypothesis-testing problems independently.
""")
with st.expander("LICENSE", expanded=False):
    st.markdown("""
    HYPOTHESIS TESTING SIMULATOR
    
**Copyright (c) 2026 Zakir Hussain**

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

**Zakir Hussain**
- Government College of Management Science, Dir KPK Pakistan.
- Email: zakk.services01@gmail.com
""")
