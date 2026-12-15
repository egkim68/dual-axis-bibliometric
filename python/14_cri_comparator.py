"""Competitive Recognition Index (CRI) as a comparator for RP (rival construction, one nonlinear indicator).
CRI_y = sum_t w(t) S_J(t) / (S_J(t) + S_F(t)) in each field-year pool (reference includes the journal); the journal
score is the article-weighted mean of CRI_y. Standard error: delta method (influence function of the attainment
probabilities), SE^2 = sum_y (N_y/N)^2 Var(phi_y)/N_y. Outputs:
  output/cri_scores.csv        journal scores, SE
  output/cri_evaluation.csv    per field: rank correlation with RP, SE agreement with the article bootstrap,
                               half-width ratio, split-half coverage of the table-only formula, quartile stability,
                               median interval as percent of the field.
Run time: a few minutes."""
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from common import FIELDS, load_articles

rng = np.random.default_rng(14)
B, SPLITS = 200, 100


def analytic(rp, se):
    z = (rp[None, :] - rp[:, None]) / se[None, :]
    q = norm.cdf(z); np.fill_diagonal(q, 0.0)
    f = norm.pdf(z) / se[None, :]; np.fill_diagonal(f, 0.0)
    return np.sqrt(f.sum(1) ** 2 * se ** 2 + (q * (1 - q)).sum(1))


def pool_info(x):
    """Per year: distinct values, weights, reference attainment."""
    info = {}
    for y, g in x.groupby("year"):
        v, c = np.unique(g.citations.to_numpy(), return_counts=True)
        w = c / c.sum()
        above = w[::-1].cumsum()[::-1] - w         # P(Y > t)
        info[y] = (v, w, above + 0.5 * w)
    return info


def cri_se(vals, years, info, with_se=True):
    """CRI and delta-method SE for one journal from its article values and years."""
    n = len(vals); cri = 0.0; var = 0.0
    for y in np.unique(years):
        v, w, q = info[y]
        idx = np.searchsorted(v, vals[years == y]); ny = len(idx)
        cnt = np.bincount(idx, minlength=len(v)) / ny
        s = cnt[::-1].cumsum()[::-1] - cnt + 0.5 * cnt
        cri += ny / n * np.sum(w * s / (s + q))
        if with_se:
            c = w * q / (s + q) ** 2
            phi_by_v = np.concatenate(([0.0], np.cumsum(c)[:-1])) + 0.5 * c
            phi = phi_by_v[idx]
            var += (ny / n) ** 2 * phi.var(ddof=1) / ny if ny > 1 else 0.0
    return cri, np.sqrt(var)


art = load_articles()
rows, scores = [], []
for field in FIELDS:
    x = art[art.field == field]
    info = pool_info(x)
    names = sorted(x.journal.unique())
    J = {j: (g.citations.to_numpy(), g.year.to_numpy(), g.u.to_numpy()) for j, g in x.groupby("journal")}
    cri = np.array([cri_se(J[j][0], J[j][1], info)[0] for j in names])
    se = np.array([cri_se(J[j][0], J[j][1], info)[1] for j in names])
    rp = np.array([J[j][2].mean() for j in names])
    se_raw = se.copy(); floor = 0.1 * np.median(se); n_floored = int((se < floor).sum())
    se = np.maximum(se, floor)
    # article bootstrap
    ranks_b, cri_b = [], []
    for _ in range(B):
        c = np.array([cri_se(J[j][0][i], J[j][1][i], info, False)[0]
                      for j in names for i in [rng.integers(0, len(J[j][0]), len(J[j][0]))]])
        cri_b.append(c); ranks_b.append(rankdata(-c))
    cri_b, ranks_b = np.array(cri_b), np.array(ranks_b)
    lo, hi = np.percentile(ranks_b, [2.5, 97.5], axis=0)
    boot_half = (hi - lo) / 2
    sd_f = analytic(cri, se)
    rank_obs = rankdata(-cri)
    tier = lambda r, n: np.minimum(3, ((r - 1) * 4 // n).astype(int))
    same_q = (tier(ranks_b, len(names)) == tier(rank_obs, len(names))[None, :]).mean()
    sd_raw = analytic(cri, np.maximum(se_raw, 1e-6))
    # split-half coverage of the table-only formula
    cover, cover_raw = [], []
    for _ in range(SPLITS):
        rk, sd, sd_nf = [], [], []
        perm = {j: rng.permutation(len(J[j][0])) for j in names}
        for half in (0, 1):
            m, s = [], []
            for j in names:
                h = len(perm[j]) // 2
                i = perm[j][:h] if half == 0 else perm[j][h:]
                a, b = cri_se(J[j][0][i], J[j][1][i], info)
                m.append(a); s.append(b)
            m, s = np.array(m), np.array(s); s_nf = np.maximum(s, 1e-6); s = np.maximum(s, 0.1 * np.median(s))
            rk.append(rankdata(-m)); sd.append(analytic(m, s)); sd_nf.append(analytic(m, s_nf))
        cover.append((np.abs(rk[0] - rk[1]) <= 1.96 * np.sqrt(sd[0] ** 2 + sd[1] ** 2)).mean())
        cover_raw.append((np.abs(rk[0] - rk[1]) <= 1.96 * np.sqrt(sd_nf[0] ** 2 + sd_nf[1] ** 2)).mean())
    se_boot = cri_b.std(axis=0, ddof=1)
    rows.append(dict(field=field, journals=len(names),
        rho_RP=spearmanr(cri, rp)[0],
        corr_se=np.corrcoef(se, se_boot)[0, 1], median_se_ratio=np.median(se / se_boot),
        corr_halfwidth=np.corrcoef(1.96 * sd_f, boot_half)[0, 1],
        median_halfwidth_ratio=np.median(1.96 * sd_f / np.maximum(boot_half, 0.5)),
        split_half_coverage=np.mean(cover), same_quartile_boot=same_q,
        journals_floored=n_floored, floor_value=floor, bootstrap_resamples=B, split_repetitions=SPLITS,
        corr_se_nofloor=np.corrcoef(se_raw, se_boot)[0, 1], median_se_ratio_nofloor=np.median(se_raw / se_boot),
        corr_halfwidth_nofloor=np.corrcoef(1.96 * sd_raw, boot_half)[0, 1],
        median_halfwidth_ratio_nofloor=np.median(1.96 * sd_raw / np.maximum(boot_half, 0.5)),
        split_half_coverage_nofloor=np.mean(cover_raw),
        median_interval_pct_field=100 * np.median(2 * boot_half) / len(names)))
    print(rows[-1], flush=True)
    scores.append(pd.DataFrame(dict(field=field, journal=names, CRI=cri, SE=se, RP=rp)))
pd.DataFrame(rows).round(4).to_csv("output/cri_evaluation.csv", index=False)
pd.concat(scores).round(5).to_csv("output/cri_scores.csv", index=False)
