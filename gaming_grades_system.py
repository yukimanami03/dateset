"""
Gaming & Grades: an intelligent analysis system  (Python)

What it does
  1. CLEANS the data (the Grade column is text with typos, e.g. "92..00").
  2. COMPARES students without gaming habits vs students with gaming habits
     (mean difference, Welch t-test, Mann-Whitney, effect size, bootstrap CI).
  3. ADJUSTS for other factors (school, sex, parents' education, parent revenue)
     with a regression, so the comparison is fairer.
  4. LEARNS a prediction model (random forest): predicts grade and the chance of
     a LOW grade, and explains which factors matter (permutation importance).
  5. WHAT-IF tool: predicted grade for a student profile at each gaming level.
  6. DASHBOARD: writes one self-contained HTML file (charts included, no internet).

Install:  pip install pandas numpy scipy scikit-learn matplotlib
Run:      python gaming_grades_system.py --csv gameandgrade_new.csv
          python gaming_grades_system.py --csv gameandgrade_new.csv --interactive

IMPORTANT: this finds ASSOCIATIONS, not proof of cause and effect. The CSV has no
codebook, so code numbers (0-5) are treated as ordered levels. Check what they mean.
"""
import argparse
import base64
import io
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, train_test_split

SEED = 42
LOW_GRADE = 75.0          # a grade below this counts as "low". Change to your passing mark.
RENAME = {"Sex": "sex", "School Code": "school", "Playing Years": "years",
          "Playing Often": "often", "Playing Hours": "hours", "Playing Games": "games",
          "Parent Revenue": "revenue", "Father Education": "father_edu",
          "Mother Education": "mother_edu"}
LABELS = {"sex": "Sex", "school": "School", "years": "Years playing", "often": "How often playing",
          "hours": "Hours playing", "revenue": "Parent revenue", "father_edu": "Father education",
          "mother_edu": "Mother education", "revenue_missing": "Revenue not recorded", "gamer": "Plays games (yes/no)"}
FEATURES = ["sex", "school", "years", "often", "hours", "gamer", "revenue", "revenue_missing",
            "father_edu", "mother_edu"]
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#718096"


# --------------------------------------------------------------------------- 1. clean
def parse_grade(text):
    """'77.50' -> 77.5 ; '92..00' -> 92.0 ; '7750,00%' is the same grade x100 (not used)."""
    t = str(text).strip().replace(",", ".")
    t = re.sub(r"\.{2,}", ".", t)
    try:
        return float(t)
    except ValueError:
        return np.nan


def load_clean(path):
    raw = pd.read_csv(path)
    log = [f"Rows read: {len(raw)}"]
    df = raw.rename(columns=RENAME).copy()
    df["grade"] = df["Grade"].map(parse_grade)
    bad = int(df["grade"].isna().sum())
    df = df.dropna(subset=["grade"]).drop(columns=["Grade", "percentage"])  # percentage = duplicate
    if bad:
        log.append(f"Dropped {bad} row(s) with an unreadable grade")
    # 'games' is 0 = no, 1 = yes (one row has a 2; treated as yes). It matches years/hours = 0.
    df["gamer"] = (df["games"] > 0).astype(int)
    # Parent revenue code 0 appears almost only in schools 7 and 9, so it looks like "not recorded"
    # (or a different coding at those schools), not "lowest income". Flag it and fill with the median.
    n0 = int((df["revenue"] == 0).sum())
    df["revenue_missing"] = (df["revenue"] == 0).astype(int)
    df.loc[df["revenue"] == 0, "revenue"] = int(df.loc[df["revenue"] > 0, "revenue"].median())
    log.append(f"Parent revenue code 0 ({n0} students, nearly all in schools 7 and 9) treated as 'not recorded'")
    log.append(f"Non-gamers: {(df.gamer == 0).sum()} | Gamers: {(df.gamer == 1).sum()} | Rows kept: {len(df)}")
    return df.reset_index(drop=True), log


# --------------------------------------------------------------------------- 2. compare
def compare_groups(df, n_boot=3000):
    a, b = df.loc[df.gamer == 0, "grade"], df.loc[df.gamer == 1, "grade"]
    diff = b.mean() - a.mean()
    t = stats.ttest_ind(b, a, equal_var=False)
    mw = stats.mannwhitneyu(b, a, alternative="two-sided")
    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    rng = np.random.default_rng(SEED)
    boots = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(n_boot)]
    return dict(n_non=len(a), n_gam=len(b), mean_non=a.mean(), mean_gam=b.mean(), diff=diff,
                ci=(np.percentile(boots, 2.5), np.percentile(boots, 97.5)),
                p_t=t.pvalue, p_mw=mw.pvalue, d=diff / pooled,
                low_non=(a < LOW_GRADE).mean(), low_gam=(b < LOW_GRADE).mean())


def ols(y, X, names):
    """Plain least squares with standard errors, 95% CI and p-values."""
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    resid = y - X1 @ beta
    dof = len(y) - X1.shape[1]
    cov = resid @ resid / dof * np.linalg.pinv(X1.T @ X1)
    se = np.sqrt(np.diag(cov))
    tval = beta / se
    p = 2 * stats.t.sf(np.abs(tval), dof)
    crit = stats.t.ppf(0.975, dof)
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    return {n: dict(coef=beta[i + 1], lo=beta[i + 1] - crit * se[i + 1],
                    hi=beta[i + 1] + crit * se[i + 1], p=p[i + 1]) for i, n in enumerate(names)}, r2


def adjusted_effects(df):
    """Gaming effect after holding school, sex, parents' education and revenue fixed."""
    school = pd.get_dummies(df["school"], prefix="s", drop_first=True).astype(float)
    ctrl = pd.concat([df[["sex", "revenue", "revenue_missing", "father_edu", "mother_edu"]].astype(float), school], axis=1)
    y = df["grade"].to_numpy(float)
    out = {}
    for key in ["gamer", "hours"]:
        X = pd.concat([df[[key]].astype(float), ctrl], axis=1)
        res, r2 = ols(y, X.to_numpy(), list(X.columns))
        out[key] = res[key]
        out[key]["r2"] = r2
    return out


def school_gaps(df):
    t = df.groupby(["school", "gamer"])["grade"].mean().unstack()
    t["n"] = df.groupby("school").size()
    t["gap"] = t[1] - t[0]
    return t.reset_index()


# --------------------------------------------------------------------------- 3. learn
def train_models(df):
    X, y = df[FEATURES], df["grade"]
    low = (y < LOW_GRADE).astype(int)
    reg = RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=SEED, n_jobs=-1)
    clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, random_state=SEED, n_jobs=-1)
    pred = cross_val_predict(reg, X, y, cv=KFold(5, shuffle=True, random_state=SEED))
    prob = cross_val_predict(clf, X, low, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                             method="predict_proba")[:, 1]
    base_mae = np.abs(y - y.mean()).mean()
    quality = dict(r2=1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                   mae=np.abs(y - pred).mean(), base_mae=base_mae, auc=roc_auc_score(low, prob))
    # which factors matter: shuffle each column on unseen data and see how much accuracy drops
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED)
    tmp = RandomForestRegressor(n_estimators=400, min_samples_leaf=5, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    imp = permutation_importance(tmp, Xte, yte, n_repeats=30, random_state=SEED, n_jobs=-1)
    importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
    reg.fit(X, y)
    clf.fit(X, low)
    return reg, clf, quality, importance


def what_if(reg, clf, profile):
    """Predicted grade and chance of a low grade at each 'hours' level (0 = no gaming)."""
    rows = []
    for h in range(0, 6):
        p = dict(profile)
        p["hours"] = h
        p["revenue_missing"] = 0
        p["gamer"] = int(h > 0)
        if h == 0:
            p["years"] = p["often"] = 0
        elif p["years"] == 0 or p["often"] == 0:
            p["years"], p["often"] = 2, 3
        rows.append(p)
    X = pd.DataFrame(rows)[FEATURES]
    return pd.DataFrame({"hours_level": range(6), "predicted_grade": reg.predict(X),
                         "chance_low_grade": clf.predict_proba(X)[:, 1]})


def typical_profile(df):
    nongame = df.drop(columns=["grade"]).median(numeric_only=True)
    return {k: int(round(nongame[k])) for k in ["sex", "school", "years", "often", "revenue", "father_edu", "mother_edu"]}


# --------------------------------------------------------------------------- 4. dashboard
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def make_charts(df, cmp, gaps, importance, wi):
    charts = {}
    # A. gamers vs non-gamers
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    means = [cmp["mean_non"], cmp["mean_gam"]]
    sems = [df[df.gamer == g].grade.sem() * 1.96 for g in (0, 1)]
    ax.bar(["No gaming", "Gaming"], means, yerr=sems, color=[BLUE, ORANGE], capsize=6)
    for i, m in enumerate(means):
        ax.text(i, m + 3.5, f"{m:.1f}", ha="center", fontweight="bold")
    ax.set_ylim(0, 100); ax.set_ylabel("Average grade"); ax.set_title("Average grade (bars = 95% range)")
    charts["groups"] = fig_to_b64(fig)
    # B. by hours level
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    g = df.groupby("hours")["grade"].agg(["mean", "count"])
    ax.plot(g.index, g["mean"], marker="o", color=ORANGE)
    for h, r in g.iterrows():
        ax.annotate(f"n={int(r['count'])}", (h, r["mean"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("Hours playing (level code, 0 = none)"); ax.set_ylabel("Average grade")
    ax.set_ylim(60, 90); ax.set_title("Grade by gaming hours level")
    charts["hours"] = fig_to_b64(fig)
    # C. within-school gap
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    gp = gaps.sort_values("gap")
    colors = [ORANGE if v < 0 else BLUE for v in gp["gap"]]
    ax.barh(gp["school"].astype(str), gp["gap"], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Gamers minus non-gamers (grade points)"); ax.set_ylabel("School code")
    ax.set_title("Same-school gap")
    charts["schools"] = fig_to_b64(fig)
    # D. what matters
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.barh([LABELS[i] for i in importance.index], importance.values, color=GREY)
    ax.set_xlabel("Drop in accuracy when shuffled"); ax.set_title("What the model relies on")
    charts["importance"] = fig_to_b64(fig)
    # E. what-if
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.plot(wi["hours_level"], wi["predicted_grade"], marker="o", color=BLUE)
    ax.set_xlabel("Hours playing (level code)"); ax.set_ylabel("Predicted grade")
    ax2 = ax.twinx()
    ax2.plot(wi["hours_level"], wi["chance_low_grade"] * 100, marker="s", color=ORANGE, ls="--")
    ax2.set_ylabel(f"Chance of grade < {LOW_GRADE:.0f} (%)", color=ORANGE)
    ax.set_title("What-if: typical student")
    charts["whatif"] = fig_to_b64(fig)
    return charts


def build_dashboard(df, log, cmp, adj, gaps, quality, importance, wi, profile, path):
    ch = make_charts(df, cmp, gaps, importance, wi)
    adj_g, adj_h = adj["gamer"], adj["hours"]
    n_school_lower = int((gaps["gap"] < 0).sum())

    def card(title, value, note):
        return f'<div class="card"><div class="t">{title}</div><div class="v">{value}</div><div class="n">{note}</div></div>'

    cards = "".join([
        card("Students", f"{len(df)}", f"{cmp['n_non']} no gaming / {cmp['n_gam']} gaming"),
        card("Raw gap", f"{cmp['diff']:+.1f}", f"grade points, gamers vs non-gamers (d = {cmp['d']:.2f})"),
        card("Fair gap", f"{adj_g['coef']:+.1f}", f"same school, sex, parents (95%: {adj_g['lo']:.1f} to {adj_g['hi']:.1f})"),
        card("Low grades", f"{cmp['low_gam']:.0%} vs {cmp['low_non']:.0%}", f"gamers vs non-gamers below {LOW_GRADE:.0f}"),
        card("Model accuracy", f"R² {quality['r2']:.2f}", f"avg error {quality['mae']:.1f} pts (guessing the mean: {quality['base_mae']:.1f})"),
        card("Low-grade detector", f"AUC {quality['auc']:.2f}", "0.5 = coin flip, 1.0 = perfect"),
    ])
    wi_rows = "".join(f"<tr><td>{int(r.hours_level)}</td><td>{r.predicted_grade:.1f}</td><td>{r.chance_low_grade:.0%}</td></tr>"
                      for r in wi.itertuples())
    prof = ", ".join(f"{LABELS[k]} {v}" for k, v in profile.items())
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Gaming and Grades Dashboard</title>
<style>
:root{{--bg:#f7fafc;--fg:#1a202c;--card:#fff;--line:#e2e8f0;--mut:#4a5568}}
@media (prefers-color-scheme:dark){{:root{{--bg:#171923;--fg:#edf2f7;--card:#1f2330;--line:#2d3348;--mut:#a0aec0}}}}
body{{margin:0;font-family:system-ui,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--fg)}}
header{{padding:24px 28px 8px}} h1{{margin:0;font-size:24px}} .sub{{color:var(--mut);margin-top:4px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;padding:12px 28px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}}
.t{{color:var(--mut);font-size:13px}} .v{{font-size:26px;font-weight:700;margin:4px 0}} .n{{font-size:12px;color:var(--mut)}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;padding:4px 28px 12px}}
.box{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;text-align:center}}
.box img{{max-width:100%;background:#fff;border-radius:6px}}
.panel{{margin:0 28px 14px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px}}
table{{border-collapse:collapse}} td,th{{border-bottom:1px solid var(--line);padding:6px 14px;text-align:right}}
.warn{{border-left:4px solid {ORANGE}}} li{{margin:4px 0}}
</style></head><body>
<header><h1>Gaming habits and grades</h1><div class="sub">Students without gaming vs students with gaming habits</div></header>
<div class="grid">{cards}</div>
<div class="charts">
<div class="box"><img src="data:image/png;base64,{ch['groups']}"></div>
<div class="box"><img src="data:image/png;base64,{ch['hours']}"></div>
<div class="box"><img src="data:image/png;base64,{ch['schools']}"></div>
<div class="box"><img src="data:image/png;base64,{ch['importance']}"></div>
<div class="box"><img src="data:image/png;base64,{ch['whatif']}"></div>
</div>
<div class="panel"><b>What the system found</b><ul>
<li>Students who play games average <b>{cmp['mean_gam']:.1f}</b> vs <b>{cmp['mean_non']:.1f}</b> for those who do not (gap {cmp['diff']:+.1f}; 95% range {cmp['ci'][0]:.1f} to {cmp['ci'][1]:.1f}; t-test p = {cmp['p_t']:.4f}).</li>
<li>Part of that gap comes from <i>which school</i> students attend and their parents' education. Comparing students in the same school with similar family background, the gap is <b>{adj_g['coef']:+.1f}</b> points (p = {adj_g['p']:.4f}).</li>
<li>Gamers score lower than non-gamers in <b>{n_school_lower} of {len(gaps)}</b> schools.</li>
<li>Each step up in the hours-playing level goes with <b>{adj_h['coef']:+.2f}</b> grade points (95%: {adj_h['lo']:.2f} to {adj_h['hi']:.2f}) after adjustment.</li>
<li>The model's strongest factors: <b>{", ".join(LABELS[i] for i in importance.index[::-1][:3])}</b>.</li></ul></div>
<div class="panel"><b>What-if table</b> for a typical student ({prof}). Hours level 0 = no gaming.
<table><tr><th>Hours level</th><th>Predicted grade</th><th>Chance of grade &lt; {LOW_GRADE:.0f}</th></tr>{wi_rows}</table></div>
<div class="panel warn"><b>Read this carefully</b><ul>
<li>These are <b>associations</b>, not proof that gaming causes lower grades. Students may differ in ways this dataset does not record.</li>
<li>The CSV has no codebook, so code numbers are treated as ordered levels. Confirm what each code means before reporting numbers.</li>
<li>"Revenue not recorded" is really a school marker: code 0 appears almost only in schools 7 and 9, which also have the highest grades. It is flagged so it does not distort the gaming comparison.</li>
<li>Some groups are small (see n on the charts). The model is a screening aid, not a verdict about any student.</li></ul>
<div class="n">Data cleaning: {" | ".join(log)}</div></div>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


# --------------------------------------------------------------------------- 5. run
def ask(prompt, default):
    s = input(f"{prompt} [{default}]: ").strip()
    return int(s) if s else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="gameandgrade_new.csv")
    ap.add_argument("--out", default="gaming_dashboard.html")
    ap.add_argument("--interactive", action="store_true", help="ask for a student profile and predict")
    args = ap.parse_args()

    df, log = load_clean(args.csv)
    print("\n".join(log))
    cmp = compare_groups(df)
    adj = adjusted_effects(df)
    gaps = school_gaps(df)
    reg, clf, quality, importance = train_models(df)
    profile = typical_profile(df)
    wi = what_if(reg, clf, profile)

    print(f"\nAverage grade: no gaming {cmp['mean_non']:.1f} | gaming {cmp['mean_gam']:.1f} | gap {cmp['diff']:+.1f}"
          f" (95% {cmp['ci'][0]:.1f} to {cmp['ci'][1]:.1f}, p={cmp['p_t']:.4f}, effect size d={cmp['d']:.2f})")
    print(f"Adjusted for school, sex, parents: gap {adj['gamer']['coef']:+.1f}"
          f" (95% {adj['gamer']['lo']:.1f} to {adj['gamer']['hi']:.1f}, p={adj['gamer']['p']:.4f})")
    print(f"Model: R2={quality['r2']:.2f}, avg error {quality['mae']:.1f} points, low-grade AUC={quality['auc']:.2f}")
    print("Top factors:", ", ".join(LABELS[i] for i in importance.index[::-1][:4]))

    build_dashboard(df, log, cmp, adj, gaps, quality, importance, wi, profile, args.out)
    print(f"\nDashboard saved: {args.out}  (open it in any web browser)")

    if args.interactive:
        print("\nEnter a student profile (press Enter to accept the typical value):")
        prof = {"sex": ask("Sex code (0/1)", profile["sex"]),
                "school": ask("School code (1-11)", profile["school"]),
                "revenue": ask("Parent revenue code (0-4)", profile["revenue"]),
                "father_edu": ask("Father education code (0-6)", profile["father_edu"]),
                "mother_edu": ask("Mother education code (0-6)", profile["mother_edu"]),
                "years": 2, "often": 3}
        print(what_if(reg, clf, prof).round(2).to_string(index=False))
        print("(Prediction from patterns in this dataset only, not a judgment of the student.)")


if __name__ == "__main__":
    main()
