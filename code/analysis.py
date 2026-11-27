"""
Reproduce the statistics reported in the article from data/S1_test_results_108.csv.

Usage:  python code/analysis.py
Requires: pandas, numpy, scipy, statsmodels
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binom
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "data" / "S1_test_results_108.csv")
d["n"] = d[["TN", "FP", "FN", "TP"]].sum(axis=1)
SCH = {"70:15:15": "70", "80:10:10": "80", "5-fold CV": "cv"}
d["s"] = d["Scheme"].map(SCH)
DOMS = ["100x", "400x", "Combined"]

# rank by macro F1, ties broken by AUC
d["rank"] = (d.sort_values(["Macro F1", "AUC-ROC"], ascending=False)
               .groupby(["Domain", "s"]).cumcount() + 1)
F = d.pivot_table(index=["Domain", "Model"], columns="s", values="Macro F1")
R = d.pivot_table(index=["Domain", "Model"], columns="s", values="rank")

print("== Effect of the partitioning scheme (36 blocks = 12 models x 3 domains)")
fr = stats.friedmanchisquare(F["70"], F["80"], F["cv"])
print(f"Friedman chi2 = {fr.statistic:.2f}, p = {fr.pvalue:.3f}, Kendall W = {fr.statistic / (36 * 2):.3f}")
pairs = [("70", "cv"), ("80", "cv"), ("70", "80")]
raw = [stats.wilcoxon(F[a], F[b]).pvalue for a, b in pairs]
for (a, b), p, ph in zip(pairs, raw, multipletests(raw, method="holm")[1]):
    print(f"  {a} vs {b}: median diff = {np.median(F[a] - F[b]) * 100:+.2f} pt, p = {p:.3f}, p_Holm = {ph:.3f}")

print("\n== Hold-out vs CV per domain (Wilcoxon over 12 models, Holm over 6 tests)")
rows, ps = [], []
for dom in DOMS:
    Q = F.loc[dom]
    for s in ["70", "80"]:
        ps.append(stats.wilcoxon(Q[s], Q["cv"]).pvalue)
        rows.append(dict(domain=dom, split=s, mean_split=Q[s].mean(), mean_cv=Q["cv"].mean(),
                         mean_diff_pt=(Q[s] - Q["cv"]).mean() * 100, higher_on_split=int((Q[s] > Q["cv"]).sum()),
                         best_split_minus_best_cv_pt=(Q[s].max() - Q["cv"].max()) * 100))
T = pd.DataFrame(rows); T["p_Holm"] = multipletests(ps, method="holm")[1]
print(T.round(4).to_string(index=False))

print("\n== Ranking agreement between schemes")
for dom in DOMS:
    Q, Rk = F.loc[dom], R.loc[dom]
    for a, b in [("70", "80"), ("70", "cv"), ("80", "cv")]:
        rho, p = stats.spearmanr(Q[a], Q[b])
        top3 = len(set(Rk[a].nsmallest(3).index) & set(Rk[b].nsmallest(3).index))
        extra = ""
        if b == "cv":
            w = Rk[a].idxmin()
            extra = f" | split winner {w}: CV rank {int(Rk.loc[w, 'cv'])}, F1 drop {(Q.loc[w, a] - Q.loc[w, 'cv']) * 100:.2f} pt"
        print(f"  {dom:8s} {a} vs {b}: rho = {rho:.3f}, p = {p:.3f}, top-3 overlap = {top3}{extra}")

print("\n== Resolution, Wilson 95% CI of the first-ranked model, and null simulation (20,000 replicates)")
rng = np.random.default_rng(42)
for dom in DOMS:
    pmed = d[(d.Domain == dom) & (d.s == "cv")]["Accuracy"].median()
    for s in ["70", "80", "cv"]:
        g = d[(d.Domain == dom) & (d.s == s)].sort_values("rank")
        n = int(g.n.iloc[0]); nN = int(g.TN.iloc[0] + g.FP.iloc[0])
        k = int(g.TN.iloc[0] + g.TP.iloc[0])
        lo, hi = proportion_confint(k, n, method="wilson")
        line = (f"  {dom:8s} {s:3s} n={n:4d} (N={nN}) one error: acc {100 / n:.2f} / Normal recall {100 / nN:.2f} pt; "
                f"top-1 acc {k / n * 100:.2f}% CI {lo * 100:.2f}-{hi * 100:.2f} (width {(hi - lo) * 100:.2f})")
        if s != "cv":
            sims = rng.binomial(n, pmed, size=(20000, 12)).max(axis=1) / n
            kk = np.arange(1, n + 1)
            exact = (1 - binom.cdf(kk - 1, n, pmed) ** 12).sum() / n
            line += (f"; null excess {(sims.mean() - pmed) * 100:.1f} pt (exact {(exact - pmed) * 100:.2f}), "
                     f"observed {(g.Accuracy.max() - pmed) * 100:.1f} pt")
        print(line)
