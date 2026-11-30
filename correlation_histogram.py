"""
Correlation histograms ('Saxey plots'), molecular-ion-dissociation
track overlays, and 1D single-ion + neutral-loss spectrum analysis.
"""

import numpy as np
import pandas as pd
from itertools import permutations
import matplotlib.pyplot as plt


def build_pair_stream(pulse_number, mn, tof, min_multiplicity=2, max_multiplicity=8):
    """
    For every multi-hit event, emit BOTH orderings of every ion pair
    (i,j) and (j,i), so the resulting 2D histogram is diagonally
    symmetric, matching the paper's convention.

    Returns arrays: mn_i, mn_j, tof_i, tof_j  (one row per ordered pair)
    """
    df = pd.DataFrame({'pulse': pulse_number, 'mn': mn, 'tof': tof})

    mn_i_list, mn_j_list, tof_i_list, tof_j_list = [], [], [], []

    for _, grp in df.groupby('pulse'):
        n = len(grp)
        if n < min_multiplicity or n > max_multiplicity:
            continue
        mn_vals = grp['mn'].to_numpy()
        tof_vals = grp['tof'].to_numpy()
        for a, b in permutations(range(n), 2):
            mn_i_list.append(mn_vals[a])
            mn_j_list.append(mn_vals[b])
            tof_i_list.append(tof_vals[a])
            tof_j_list.append(tof_vals[b])

    return (np.array(mn_i_list), np.array(mn_j_list),
            np.array(tof_i_list), np.array(tof_j_list))


def mn_correlation_histogram(mn_i, mn_j, m_range=(0, 100), bin_width=0.02):
    """
    Direct reproduction of Figure 3/4/6-style m/n vs m/n correlation
    histograms (curved trails, Section 2.2).
    """
    bins = np.arange(m_range[0], m_range[1] + bin_width, bin_width)
    H, xedges, yedges = np.histogram2d(mn_i, mn_j, bins=[bins, bins])
    return H, xedges, yedges


def tof_correlation_histogram(tof_i, tof_j, n_bins=500):
    """
    Section 3.2's recommended representation: t2 vs (t2 - t1). This
    straightens the delayed-coincidence trails into vertical lines,
    making them easy to range/select. Here 'i' is treated as ion 1
    and 'j' as ion 2 for each ordered pair.
    """
    delta_t = tof_j - tof_i
    H, xedges, yedges = np.histogram2d(delta_t, tof_j, bins=n_bins)
    return H, xedges, yedges


def score_dissociation_candidate(mp, m1, m2, mn_i, mn_j, tolerance=0.15,
                                  exclude_radius=1.0):
    """
    Counts how many real (mn_i, mn_j) pairs fall within `tolerance` Da of
    the theoretical track, excluding points within `exclude_radius` of the
    trivial (m1, m2) coincidence endpoint.
    """
    m1_prime, m2_prime = dissociation_track(mp, m1, m2, n_points=2000)

    from scipy.spatial import cKDTree
    track_points = np.column_stack([m1_prime, m2_prime])
    tree = cKDTree(track_points)

    data_points = np.column_stack([mn_i, mn_j])
    dist, _ = tree.query(data_points)
    on_track = dist < tolerance

    near_endpoint = np.hypot(mn_i - m1, mn_j - m2) < exclude_radius
    on_track = on_track & (~near_endpoint)

    return int(on_track.sum())


def background_score(mp, m1, m2, mn_i, mn_j, tolerance=0.15, exclude_radius=1.0,
                     n_shuffles=5, seed=0):
    """
    Control/null estimate: shuffles `mn_j` relative to `mn_i` across
    `n_shuffles` trials and returns (bg_mean, bg_std).
    """
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_shuffles):
        shuffled_j = rng.permutation(mn_j)
        scores.append(score_dissociation_candidate(
            mp, m1, m2, mn_i, shuffled_j, tolerance, exclude_radius))
    return float(np.mean(scores)), float(np.std(scores))


def rank_candidates(candidates, mn_i, mn_j, tolerance=0.15, exclude_radius=1.0):
    """
    Scores each candidate against real data AND against shuffled-pair
    background, printing a ranked significance table.
    """
    results = []
    for mp, m1, m2, label in candidates:
        real_score = score_dissociation_candidate(mp, m1, m2, mn_i, mn_j,
                                                    tolerance, exclude_radius)
        bg_mean, bg_std = background_score(mp, m1, m2, mn_i, mn_j,
                                           tolerance, exclude_radius)
        sigma = (real_score - bg_mean) / bg_std if bg_std > 0 else float('inf')
        results.append((label, real_score, bg_mean, sigma))

    results.sort(key=lambda r: -r[3])
    print(f"{'Candidate':45s} {'real':>8s} {'bg_mean':>10s} {'sigma_above_bg':>15s}")
    for label, real_score, bg_mean, sigma in results:
        print(f"{label:45s} {real_score:8d} {bg_mean:10.1f} {sigma:15.1f}")
    return results


def estimate_dissociation_occurrence(n_track_observed, detector_efficiency,
                                     total_ions_detected=None):
    """
    Paper Section 3.3's method for estimating true dissociation occurrence
    from background-corrected observed track counts (two charged ions).
    """
    n_true_events = n_track_observed / (detector_efficiency ** 2)
    result = {
        'n_track_observed': n_track_observed,
        'n_true_dissociation_events': n_true_events,
    }
    if total_ions_detected is not None:
        total_ions_evaporated = total_ions_detected / detector_efficiency
        result['total_ions_evaporated_estimate'] = total_ions_evaporated
        result['rate_ppm'] = 1e6 * n_true_events / total_ions_evaporated
    return result


def dissociation_occurrence_report(mp, m1, m2, mn_i, mn_j, detector_efficiency,
                                   total_ions_detected, tolerance=0.5,
                                   exclude_radius=1.0, n_shuffles=5, seed=0):
    """
    Scores a two-charged-ion candidate pathway against real pair data,
    estimates shuffled-pair background along the track, subtracts
    background before scaling by efficiency^2, and reports occurrence and ppm rate.
    """
    n_raw = score_dissociation_candidate(
        mp, m1, m2, mn_i, mn_j, tolerance=tolerance, exclude_radius=exclude_radius)
    bg_mean, bg_std = background_score(
        mp, m1, m2, mn_i, mn_j, tolerance=tolerance,
        exclude_radius=exclude_radius, n_shuffles=n_shuffles, seed=seed)
    n_net = max(0.0, float(n_raw) - bg_mean)

    est = estimate_dissociation_occurrence(
        n_net, detector_efficiency, total_ions_detected)

    print(f"Raw on-track pairs: {n_raw}")
    print(f"Shuffled background mean (+/- std): {bg_mean:.1f} (+/- {bg_std:.1f})")
    print(f"Background-subtracted on-track pairs: {n_net:.1f}")
    print(f"Detector efficiency: {detector_efficiency}")
    print(f"Estimated TRUE dissociation events "
          f"(n_net / efficiency^2): {est['n_true_dissociation_events']:.0f}")
    if 'rate_ppm' in est:
        print(f"Estimated total ions evaporated "
              f"(total_detected / efficiency): {est['total_ions_evaporated_estimate']:.0f}")
        print(f"Dissociation rate: {est['rate_ppm']:.1f} ppm "
              f"(per million evaporated ions)")

    return {
        **est,
        'n_track_raw': n_raw,
        'bg_mean': bg_mean,
        'bg_std': bg_std,
    }


def dissociation_track(mp, m1, m2, n_points=200):
    """
    Parametric dissociation track for pathway mp -> m1 + m2 swept over
    fractional potential drop Vd/V0 in [0, 1).
    """
    frac = np.linspace(0, 0.999, n_points)

    def shifted(m_target, m_other):
        return m_target * mp / (frac * m_target + (1 - frac) * mp)

    m1_prime = shifted(m1, m2)
    m2_prime = shifted(m2, m1)
    return m1_prime, m2_prime


def single_ion_band_bounds(mp, m1, m2, n_points=2000, max_mass=None):
    """
    Theoretical range [band_lo, band_hi] of the apparent m/n of the single
    detected charged product m1 when parent mp dissociates into m1
    (charged) + m2 (neutral), for breakup anywhere from the surface
    (Vd/V0 = 0 -> m1) to just before the detector (Vd/V0 -> 1 -> mp).
    m2 is used only for mass balance; m2_prime is discarded. With the
    physical track the apparent mass always stays between m1 and mp, so no
    clipping is needed (max_mass is an optional extra upper clip).
    """
    m1_prime, _ = dissociation_track(mp, m1, m2, n_points=n_points)
    valid = np.isfinite(m1_prime) & (m1_prime > 0.0)
    if max_mass is not None:
        valid &= (m1_prime <= max_mass)
    vals = m1_prime[valid] if np.any(valid) else np.asarray([m1], dtype=float)
    return float(np.min(vals)), float(np.max(vals)), m1_prime


# ---------------------------------------------------------------------
# 1D neutral-loss analysis (single charged fragment + neutral)
# ---------------------------------------------------------------------

def _in_ranges(m, ranges, margin=0.0):
    """Boolean mask: m lies inside ANY {'lo','hi'} range (widened by margin)."""
    m = np.asarray(m, dtype=float)
    mask = np.zeros(m.shape, dtype=bool)
    for r in ranges:
        mask |= (m >= r['lo'] - margin) & (m <= r['hi'] + margin)
    return mask


def neutral_loss_template_density(m, mp, m1):
    """
    Expected shape of the neutral-loss tail: counts per Da of the apparent
    m/n of fragment m1 from parent mp, if the breakup is equally likely at
    every fractional potential Vd/V0 in [0, 1]. With
        m*(f) = m1*mp / (f*m1 + (1-f)*mp)
    the density is  s(m) = m1*mp / (|mp - m1| * m^2)  between m1 and mp
    (0 outside) and integrates to exactly 1, so an amplitude A multiplying
    it is the TOTAL number of ions that went through the channel.
    """
    m = np.asarray(m, dtype=float)
    lo, hi = min(m1, mp), max(m1, mp)
    s = m1 * mp / (abs(mp - m1) * np.where(m > 0, m, np.nan) ** 2)
    return np.where((m >= lo) & (m <= hi), s, 0.0)


def _fit_log_poly_poisson(x, n, w, order, n_iter=40):
    """Poisson fit of mu_i = w_i * exp(poly(x_i)) by IRLS (exact GLM fit).
    Returns polynomial coefficients (highest power first)."""
    V = np.vander(x, order + 1)
    c = np.polyfit(x, np.log((n + 0.5) / w), order)
    for _ in range(n_iter):
        lp = np.clip(V @ c, -50, 50)
        mu = w * np.exp(lp)
        z = lp + (n - mu) / mu
        A = V.T @ (mu[:, None] * V)
        b = V.T @ (mu * z)
        c_new = np.linalg.solve(A, b)
        if np.max(np.abs(c_new - c)) < 1e-10:
            c = c_new
            break
        c = c_new
    return c


def _fit_amplitude(n, B, S):
    """Poisson maximum-likelihood A >= 0 in n_i ~ Poisson(B_i + A*S_i),
    with the baseline B fixed. dL/dA is monotonic, so a bracketed root
    search is exact."""
    from scipy.optimize import brentq

    def dL(A):
        return float(np.sum(S * (n / (B + A * S) - 1.0)))

    if dL(0.0) <= 0.0 or S.sum() <= 0:
        return 0.0
    hi = max(1.0, 5.0 * n.sum() / S.sum())
    for _ in range(60):
        if dL(hi) < 0:
            break
        hi *= 2.0
    return float(brentq(dL, 0.0, hi))


def _fit_neutral_loss_variant(mn_sel, excl, mp, m1, band_lo, band_hi, gap,
                              order, scale, bw, left_span, right_span,
                              min_mass, min_free_fraction, sub=20):
    """One baseline choice (polynomial order, region-width scale): fit the
    baseline outside the band, then the template amplitude inside it."""
    left_hi = band_lo - gap
    left_lo = max(min_mass, band_lo - left_span * scale)
    right_lo = band_hi + gap
    right_hi = band_hi + right_span * scale
    if left_hi - left_lo < 3 * bw or right_hi - right_lo < 3 * bw:
        return None

    lo, hi = left_lo, right_hi
    n_bins = int(np.ceil((hi - lo) / bw))
    edges = lo + bw * np.arange(n_bins + 1)
    dm = bw / sub
    fine_c = lo + dm * (np.arange(n_bins * sub) + 0.5)
    bin_of = np.arange(n_bins * sub) // sub
    free_fine = (~_in_ranges(fine_c, excl)).astype(float)
    free_w = np.bincount(bin_of, weights=free_fine, minlength=n_bins) * dm
    S = np.bincount(bin_of, weights=neutral_loss_template_density(fine_c, mp, m1)
                    * free_fine * dm, minlength=n_bins)
    n = np.histogram(mn_sel, bins=edges)[0].astype(float)
    centres = 0.5 * (edges[:-1] + edges[1:])

    keep = free_w >= min_free_fraction * bw
    in_band = keep & (centres >= band_lo) & (centres <= band_hi)
    in_base = keep & ((centres <= left_hi) | (centres >= right_lo))
    if in_base.sum() < order + 4 or in_band.sum() < 3:
        return None

    mc, hw = 0.5 * (lo + hi), 0.5 * (hi - lo)
    x = (centres - mc) / hw
    coef = _fit_log_poly_poisson(x[in_base], n[in_base], free_w[in_base], order)
    mu_base = free_w[in_base] * np.exp(np.clip(np.polyval(coef, x[in_base]), -50, 50))
    dof = max(1, int(in_base.sum()) - (order + 1))
    chi2_red = float(np.sum((n[in_base] - mu_base) ** 2 / mu_base) / dof)

    # baseline expectation integrated over the FREE part of each band bin
    base_fine = np.exp(np.clip(np.polyval(coef, (fine_c - mc) / hw), -50, 50)) * free_fine * dm
    B = np.bincount(bin_of, weights=base_fine, minlength=n_bins)

    A = _fit_amplitude(n[in_band], B[in_band], S[in_band])
    fisher = float(np.sum(S[in_band] ** 2 / (B[in_band] + A * S[in_band])))
    A_err = 1.0 / np.sqrt(fisher) if fisher > 0 else np.nan

    # expected counts per bin for the diagnostic plot: inside the band use the
    # integrated baseline (+ template), elsewhere the baseline at the bin centre
    base_all = free_w * np.exp(np.clip(np.polyval(coef, x), -50, 50))
    diag = {
        'centres': centres[keep],
        'density': n[keep] / free_w[keep],
        'baseline_density': np.where(in_band, B, base_all)[keep] / free_w[keep],
        'model_density': np.where(in_band, B + A * S, base_all)[keep] / free_w[keep],
        'in_band': in_band[keep],
    }
    return {
        'order': order, 'span_scale': scale, 'A': A, 'A_stat_err': float(A_err),
        'baseline_chi2_red': chi2_red,
        'bg_band_integral': float(B[in_band].sum()),
        'n_band_bins_obs': float(n[in_band].sum()),
        'bg_counts_raw': float(n[in_base].sum()),
        'bg_total_width': float(free_w[in_base].sum()),
        'diag': diag,
    }


# ---------------------------------------------------------------------
# Per-peak tail baseline (default for the 1D neutral-loss fit)
# ---------------------------------------------------------------------

def _merge_intervals(intervals, gap=0.0):
    """Union of (lo, hi) intervals; intervals closer than `gap` are merged."""
    iv = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    out = []
    for lo, hi in iv:
        if out and lo - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


def _tail_density(x, edges, u, v, shape):
    """Sum of one-sided tails that start at each source's upper edge and decay
    towards higher m/n:  'exp': a*exp(-d/tau);  'pow': a/(1+d/tau)^2,
    with d = x - edge >= 0, a = exp(u), tau = exp(v)."""
    tot = np.zeros_like(x)
    for e, uk, vk in zip(edges, u, v):
        d = x - e
        m = d >= 0
        if not np.any(m):
            continue
        a, tau = np.exp(uk), np.exp(vk)
        if shape == 'exp':
            tot[m] += a * np.exp(-d[m] / tau)
        else:
            tot[m] += a / (1.0 + d[m] / tau) ** 2
    return tot


def _fit_tail_variant(mn_unr, excl, src_edges, mp, m1, band_lo, band_hi,
                      order, scale, shape, bw, left_span, right_span,
                      min_mass, min_free_fraction, sub=10):
    """
    One variant of the peak-tail baseline. Over the window around the band the
    unranged continuum is modelled as

        floor(m) + sum_k tail_k(m)  [+ A * s(m)  inside the band]

    floor = exp(polynomial of `order`); tail_k = one-sided decaying tail that
    starts at the upper edge of every ranged / masked peak k (own amplitude and
    decay length); s(m) = neutral-loss template. All parameters are fitted
    together by Poisson maximum likelihood (deviance residuals), first with
    A = 0 and then with A >= 0 free. The fit with A is only kept if its
    deviance is lower than the A = 0 fit.
    """
    from scipy.optimize import least_squares

    lo = max(min_mass, band_lo - left_span * scale)
    hi = band_hi + right_span * scale
    n_bins = int(np.ceil((hi - lo) / bw))
    if n_bins < 20:
        return None
    edges = lo + bw * np.arange(n_bins + 1)
    dm = bw / sub
    xf = lo + dm * (np.arange(n_bins * sub) + 0.5)
    bin_of = np.arange(n_bins * sub) // sub
    free_fine = (~_in_ranges(xf, excl)).astype(float)
    free_w = np.bincount(bin_of, weights=free_fine, minlength=n_bins) * dm
    S = np.bincount(bin_of, weights=neutral_loss_template_density(xf, mp, m1)
                    * free_fine * dm, minlength=n_bins)
    n = np.histogram(mn_unr, bins=edges)[0].astype(float)
    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = free_w >= min_free_fraction * bw
    in_band = keep & (centres >= band_lo) & (centres <= band_hi)
    if keep.sum() < 30 or in_band.sum() < 3:
        return None

    # sources whose tail can reach the window
    srcs = [e for e in src_edges if (lo - 25.0) < e < hi - 0.5]
    K = len(srcs)
    npoly = order + 1
    mc, hw = 0.5 * (lo + hi), 0.5 * (hi - lo)
    xn = (xf - mc) / hw
    dens_c = n[keep] / free_w[keep]
    c_low = max(float(np.percentile(dens_c, 20)), 1e-3)
    A0 = max(1.0, float(n[keep].sum()) / 10.0)

    def parts(theta, withA):
        coef = theta[:npoly]
        u = theta[npoly:npoly + K]
        v = theta[npoly + K:npoly + 2 * K]
        Au = theta[npoly + 2 * K] if withA else 0.0
        dens = np.exp(np.clip(np.polyval(coef, xn), -50, 50)) + _tail_density(xf, srcs, u, v, shape)
        B = np.bincount(bin_of, weights=dens * free_fine * dm, minlength=n_bins)
        return B, Au * A0

    def resid(theta, withA):
        B, A = parts(theta, withA)
        mu = np.maximum(B + A * S, 1e-9)[keep]
        nn = n[keep]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(nn > 0, nn * np.log(nn / mu), 0.0)
        dev = np.maximum(2.0 * (t - (nn - mu)), 0.0)
        return np.sign(nn - mu) * np.sqrt(dev)

    # starting values
    th0 = np.zeros(npoly + 2 * K)
    th0[npoly - 1] = np.log(0.5 * c_low)
    for k, e in enumerate(srcs):
        sel = keep & (centres > e) & (centres < e + 0.8)
        d0 = float(np.mean(n[sel] / free_w[sel])) if sel.any() else c_low
        th0[npoly + k] = np.log(max(d0 - 0.5 * c_low, 0.1 * c_low))
        th0[npoly + K + k] = np.log(2.0)
    lb = np.r_[np.full(npoly, -60.0), np.full(K, -8.0), np.full(K, np.log(0.15))]
    ub = np.r_[np.full(npoly, 60.0), np.full(K, 30.0), np.full(K, np.log(25.0))]

    def run(theta0, withA):
        l, u_ = (np.r_[lb, 0.0], np.r_[ub, 100.0]) if withA else (lb, ub)
        t0 = np.clip(theta0, l + 1e-9, u_ - 1e-9)
        r = least_squares(resid, t0, args=(withA,), bounds=(l, u_),
                          x_scale='jac', max_nfev=400)
        return r, float(np.sum(r.fun ** 2))

    r0, D0 = run(th0, False)
    best, Dbest, withA = r0, D0, False
    for A_init in (0.02, 0.1, 0.3, 1.0, 3.0):
        r1, D1 = run(np.r_[r0.x, A_init], True)
        if D1 < Dbest - 1e-6:
            best, Dbest, withA = r1, D1, True

    B, A = parts(best.x, withA)
    B0, _ = parts(r0.x, False)

    def pearson(Bv, Av):
        mu = np.maximum(Bv + Av * S, 1e-9)[keep]
        npar = len(r0.x) + (1 if withA else 0)
        return float(np.sum((n[keep] - mu) ** 2 / mu) / max(1, keep.sum() - npar))

    def profile(thr):
        """Profile-likelihood interval for A: the values of A (other
        parameters re-fitted) at which the deviance rises by `thr` above the
        best fit. Returns (A_lo, A_hi)."""
        def dev_at(Au):
            def rz(theta):
                Bv, _ = parts(np.r_[theta, 0.0], False)
                mu = np.maximum(Bv + Au * A0 * S, 1e-9)[keep]
                nn = n[keep]
                with np.errstate(divide='ignore', invalid='ignore'):
                    t = np.where(nn > 0, nn * np.log(nn / mu), 0.0)
                return np.sign(nn - mu) * np.sqrt(np.maximum(2.0 * (t - (nn - mu)), 0.0))
            t0 = np.clip(best.x[:len(r0.x)], lb + 1e-9, ub - 1e-9)
            rr = least_squares(rz, t0, bounds=(lb, ub), x_scale='jac', max_nfev=150)
            return min(float(np.sum(rr.fun ** 2)), 1e30)
        A_hat_u = A / A0
        g = lambda Au: dev_at(Au) - Dbest - thr
        # upper bound
        step = max(A_hat_u, 0.05)
        a, b = A_hat_u, A_hat_u + step
        for _ in range(10):
            if g(b) > 0:
                break
            a, b = b, b + 2 * step
            step *= 2
        else:
            return (0.0, 100.0 * A0)
        for _ in range(8):
            mid = 0.5 * (a + b)
            a, b = (mid, b) if g(mid) <= 0 else (a, mid)
        hi_u = 0.5 * (a + b)
        # lower bound
        if A_hat_u <= 0 or g(0.0) <= 0:
            lo_u = 0.0
        else:
            a, b = 0.0, A_hat_u
            for _ in range(8):
                mid = 0.5 * (a + b)
                a, b = (a, mid) if g(mid) > 0 else (mid, b)
            lo_u = 0.5 * (a + b)
        return lo_u * A0, hi_u * A0

    A_err = np.nan
    if withA:
        try:
            J = best.jac
            cov = np.linalg.inv(J.T @ J)
            A_err = float(np.sqrt(max(cov[-1, -1], 0.0)) * A0)
        except np.linalg.LinAlgError:
            pass

    model = B + A * S
    diag = {
        'centres': centres[keep],
        'density': n[keep] / free_w[keep],
        'baseline_density': B[keep] / free_w[keep],
        'model_density': model[keep] / free_w[keep],
        'in_band': in_band[keep],
    }
    return {
        'order': order, 'span_scale': scale, 'shape': shape, 'A': float(A),
        'A_stat_err': A_err,
        'baseline_chi2_red': pearson(B, A),
        'chi2_red_null': pearson(B0, 0.0),
        'delta_dev': float(D0 - Dbest),
        'bg_band_integral': float(B[in_band].sum()),
        'bg_counts_raw': float(n[keep & ~in_band].sum()),
        'bg_total_width': float(free_w[keep & ~in_band].sum()),
        'n_sources': K,
        '_profile': profile,
        'diag': diag,
    }


def _score_single_ion_neutral_loss_legacy(mp, m1, m2, mn_all, exclude_peak_mass=None,
                                          exclude_peak_halfwidth=0.5,
                                          bg_width=1.0, bg_gap=0.25):
    """Original flat-excess method (kept for ranges=None). It counts EVERY
    ion in the band, including real ranged peaks, and scales two narrow
    background windows up to the band width - see score_single_ion_neutral_loss."""
    mn = np.asarray(mn_all, dtype=float)
    band_lo, band_hi, _ = single_ion_band_bounds(mp, m1, m2)

    in_band_mask = (mn >= band_lo) & (mn <= band_hi)
    if exclude_peak_mass is not None and exclude_peak_halfwidth > 0:
        in_band_mask &= np.abs(mn - exclude_peak_mass) > exclude_peak_halfwidth
    n_in_band = int(np.sum(in_band_mask))

    bg_windows = []
    left_hi = band_lo - bg_gap
    left_lo = left_hi - bg_width
    if left_hi > left_lo:
        bg_windows.append((left_lo, left_hi))
    right_lo = band_hi + bg_gap
    right_hi = right_lo + bg_width
    if right_hi > right_lo:
        bg_windows.append((right_lo, right_hi))

    bg_counts = 0
    bg_total_width = 0.0
    for w_lo, w_hi in bg_windows:
        w_mask = (mn >= w_lo) & (mn <= w_hi)
        if exclude_peak_mass is not None and exclude_peak_halfwidth > 0:
            w_mask &= np.abs(mn - exclude_peak_mass) > exclude_peak_halfwidth
        bg_counts += int(np.sum(w_mask))
        bg_total_width += (w_hi - w_lo)

    grid = np.linspace(band_lo, band_hi, 10000)
    grid_mask = np.ones_like(grid, dtype=bool)
    if exclude_peak_mass is not None and exclude_peak_halfwidth > 0:
        grid_mask &= np.abs(grid - exclude_peak_mass) > exclude_peak_halfwidth
    band_eff_width = float(np.mean(grid_mask) * (band_hi - band_lo))

    n_bg_expected = (bg_counts * (band_eff_width / bg_total_width)
                     if bg_total_width > 0 and band_eff_width > 0 else 0.0)
    n_excess = max(0.0, float(n_in_band) - n_bg_expected)
    return {
        'method': 'legacy_flat_excess',
        'band_lo': band_lo, 'band_hi': band_hi,
        'n_in_band': n_in_band, 'n_bg_expected': n_bg_expected,
        'n_excess': n_excess, 'bg_counts_raw': bg_counts,
        'bg_total_width': bg_total_width, 'band_eff_width': band_eff_width,
    }


def score_single_ion_neutral_loss(mp, m1, m2, mn_all, exclude_peak_mass=None,
                                   exclude_peak_halfwidth=0.5,
                                   bg_width=1.0, bg_gap=0.25,
                                   ranges=None, range_margin=0.0,
                                   exclude_peak_masses=(), mask_intervals=(),
                                   bg_side='both', bg_range=None,
                                   fit_bin_width=0.1,
                                   baseline_orders=(1, 2, 3),
                                   baseline_span_scales=(0.5, 1.0, 1.5),
                                   baseline_left_span=9.0,
                                   baseline_right_span=12.0,
                                   baseline_min_mass=2.0,
                                   min_free_fraction=0.3,
                                   baseline_model='peak_tails',
                                   floor_orders=(1, 2),
                                   tail_shapes=('exp', 'pow'),
                                   window_scales=(0.7, 1.0),
                                   extra_peak_masses=(),
                                   extra_mask_intervals=(),
                                   source_merge_gap=0.5,
                                   profile_ci=True, profile_delta=2.71):
    """
    Quantifies 1-ionic + 1-neutral dissociation (e.g. SiO2(2+) -> Si(2+) +
    [O2]) on the 1D m/n array `mn_all` (all ions, any multiplicity).

    If `ranges` (the list from apt_io.read_rrng) is given, the improved
    method is used:

      1. UNRANGED IONS ONLY. Ions inside any .rrng range (widened by
         `range_margin` Da, plus +/- exclude_peak_halfwidth around
         exclude_peak_mass if given) are removed, so real peaks inside the
         band no longer count as "excess".
      2. PEAK-TAIL BASELINE (baseline_model='peak_tails', default). Every
         ranged / masked peak (ranges + exclude_peak_mass(es) +
         extra_peak_masses; peaks closer than source_merge_gap are merged)
         is a SOURCE of a one-sided tail that starts at its upper edge and
         decays towards higher m/n, with its own amplitude and decay length
         ('exp' or 'pow' shape). The unranged continuum is
         floor(m) + sum of source tails, floor = exp(polynomial, floor_orders).
         Floor, tails and (step 3) the template are fitted TOGETHER over a
         window around the band (window_scales x baseline_left/right_span) by
         Poisson maximum likelihood, so tails of neighbouring peaks (16, 32,
         44, 60 ...) are explained by their own sources and not by the
         template. baseline_model='smooth' selects the older single smooth
         exp(polynomial) baseline anchored on both sides of the band.
      3. TEMPLATE FIT. Inside the band the continuum is baseline +
         A * s(m), where s(m) = m1*mp / (|mp-m1| m^2) is the tail expected
         for equally likely breakup anywhere along the acceleration (see
         neutral_loss_template_density). A is the TOTAL number of ions that
         went through this channel, including the fraction hidden under
         ranged peaks (reported as 1 - visible_fraction).
      4. SPREAD, NOT ONE NUMBER. Steps 2-3 are repeated for every
         combination of floor_orders x window_scales x tail_shapes. Variants
         whose fit is clearly worse than the best one (reduced chi2 >
         1.25*best + 0.25) are discarded; the median of the rest is the best
         estimate. (A_low, A_high) is the profile-likelihood interval of A
         (deviance rise `profile_delta`, 2.71 = 90% two-sided / 95%
         one-sided; other parameters re-fitted) merged over the kept
         variants; with profile_ci=False it is just their min/max A.
         A_high is the number to quote when A_low is 0 (upper limit).
         Unranged peaks or bumps the model cannot describe (e.g. a localized
         bump at 26 Da) show up as a large reduced chi2: add them with
         extra_peak_masses / extra_mask_intervals.

    CAVEAT: the neutral-loss tail and ordinary thermal tails of nearby
    peaks have a similar smooth, falling shape, so they cannot be fully
    separated from the 1D spectrum alone. Read A as an UPPER-LIMIT-type
    estimate; A_stat_err is only the counting error and is usually much
    smaller than the A_low..A_high spread.

    Compatibility arguments from the older version: `mask_intervals`
    (list of (lo, hi)) is treated exactly like `ranges` when `ranges` is not
    given, so existing calls switch to the improved method automatically;
    `exclude_peak_masses` are removed (+/- exclude_peak_halfwidth) like
    exclude_peak_mass; `bg_side`, `bg_range` and `bg_width` only affect the
    legacy method - the improved method chooses its own baseline regions
    (baseline_left_span / baseline_right_span / bg_gap).

    If neither `ranges` nor `mask_intervals` is given, the original
    flat-excess method is used (it counts real peaks inside the band and is
    NOT recommended).

    Returns a dict. Backward-compatible keys: band_lo, band_hi, n_in_band
    (unranged ions in band), n_bg_expected (baseline in the band's free
    mass axis), n_excess (VISIBLE excess = A_best * visible_fraction),
    bg_counts_raw, bg_total_width, band_eff_width. New keys: A_best, A_low,
    A_high, A_stat_err, visible_fraction, baseline_chi2_red_median/max,
    variants, fit_diag.
    """
    if ranges is None and mask_intervals:
        ranges = [dict(lo=float(lo), hi=float(hi)) for lo, hi in mask_intervals
                  if float(hi) > float(lo)]
    if ranges is None:
        return _score_single_ion_neutral_loss_legacy(
            mp, m1, m2, mn_all, exclude_peak_mass, exclude_peak_halfwidth,
            bg_width, bg_gap)

    mn = np.asarray(mn_all, dtype=float)
    band_lo, band_hi, _ = single_ion_band_bounds(mp, m1, m2)

    excl = [dict(lo=r['lo'] - range_margin, hi=r['hi'] + range_margin) for r in ranges]
    pk_list = list(exclude_peak_masses or ()) + list(extra_peak_masses or ())
    if exclude_peak_mass is not None:
        pk_list.append(exclude_peak_mass)
    if exclude_peak_halfwidth > 0:
        for pk in pk_list:
            excl.append(dict(lo=pk - exclude_peak_halfwidth, hi=pk + exclude_peak_halfwidth))
    # tail sources = every ranged / masked peak (merged when closer than
    # source_merge_gap); extra_mask_intervals are only removed, not tail sources
    src_edges = [b for a, b in _merge_intervals([(e['lo'], e['hi']) for e in excl],
                                                source_merge_gap)]
    for lo_, hi_ in (extra_mask_intervals or ()):
        excl.append(dict(lo=float(lo_), hi=float(hi_)))

    use_tails = (baseline_model == 'peak_tails')
    if use_tails:
        scales_all = tuple(window_scales)
        left_span, right_span = baseline_left_span, baseline_right_span
    else:
        scales_all = tuple(baseline_span_scales)
        left_span, right_span = baseline_left_span, baseline_right_span

    # keep only unranged ions in the mass window any variant can touch
    m_lo = max(baseline_min_mass, band_lo - left_span * max(scales_all))
    m_hi = band_hi + right_span * max(scales_all) + 1.0
    sel = (mn >= m_lo) & (mn <= m_hi)
    mn_sel = mn[sel]
    mn_unr = mn_sel[~_in_ranges(mn_sel, excl)]

    variants = []
    if use_tails:
        for order in floor_orders:
            for scale in window_scales:
                for shape in tail_shapes:
                    v = _fit_tail_variant(
                        mn_unr, excl, src_edges, mp, m1, band_lo, band_hi,
                        order, scale, shape, fit_bin_width, left_span, right_span,
                        baseline_min_mass, min_free_fraction)
                    if v is not None:
                        variants.append(v)
    else:
        for order in baseline_orders:
            for scale in baseline_span_scales:
                v = _fit_neutral_loss_variant(
                    mn_unr, excl, mp, m1, band_lo, band_hi, bg_gap, order, scale,
                    fit_bin_width, baseline_left_span, baseline_right_span,
                    baseline_min_mass, min_free_fraction)
                if v is not None:
                    variants.append(v)
    if not variants:
        raise ValueError("neutral-loss fit: no usable baseline regions "
                         "(band too close to mass 0 or too few free bins).")

    # keep only variants that describe the data about as well as the best one
    # (a bad baseline shape must not widen or shift the answer); the others are
    # still listed in 'variants' with used=False
    chi_all = np.array([v['baseline_chi2_red'] for v in variants])
    chi_ok = chi_all <= 1.25 * np.nanmin(chi_all) + 0.25
    for v, ok in zip(variants, chi_ok):
        v['used'] = bool(ok)
    variants_all = variants
    variants = [v for v in variants_all if v['used']]
    for v in variants_all:
        if profile_ci and v['used'] and '_profile' in v:
            v['A_lo_prof'], v['A_hi_prof'] = v['_profile'](profile_delta)
        else:
            v['A_lo_prof'], v['A_hi_prof'] = v['A'], v['A']
        v.pop('_profile', None)
    As = np.array([v['A'] for v in variants])
    best = variants[int(np.argmin(np.abs(As - np.median(As))))]

    # visible fraction: part of the template that falls on UNRANGED mass axis
    fine = np.linspace(band_lo, band_hi, 40000)
    dmf = fine[1] - fine[0]
    free_f = ~_in_ranges(fine, excl)
    visible_fraction = float(np.sum(neutral_loss_template_density(fine, mp, m1) * free_f) * dmf)
    band_eff_width = float(free_f.mean() * (band_hi - band_lo))
    n_in_band = int(np.sum((mn_unr >= band_lo) & (mn_unr <= band_hi)))

    chi = np.array([v['baseline_chi2_red'] for v in variants])
    extra = {}
    if use_tails:
        extra = {
            'baseline_model': 'peak_tails',
            'chi2_red_null_median': float(np.median([v['chi2_red_null'] for v in variants])),
            'delta_dev_median': float(np.median([v['delta_dev'] for v in variants])),
            'n_tail_sources': int(best['n_sources']),
        }
    return {
        **extra,
        'method': 'unranged_template',
        'band_lo': band_lo, 'band_hi': band_hi,
        'n_in_band': n_in_band,
        'n_bg_expected': best['bg_band_integral'],
        'n_excess': float(best['A'] * visible_fraction),
        'A_best': float(np.median(As)),
        'A_low': float(min(v['A_lo_prof'] for v in variants)),
        'A_high': float(max(v['A_hi_prof'] for v in variants)),
        'A_stat_err': best['A_stat_err'],
        'visible_fraction': visible_fraction,
        'baseline_chi2_red_median': float(np.median(chi)),
        'baseline_chi2_red_max': float(chi.max()),
        'n_variants': len(variants),
        'n_variants_tried': len(variants_all),
        'variants': [{k: v[k] for k in ('order', 'span_scale', 'shape', 'A', 'A_stat_err',
                                         'baseline_chi2_red', 'chi2_red_null', 'delta_dev', 'used',
                                         'A_lo_prof', 'A_hi_prof')
                      if k in v} for v in variants_all],
        'bg_counts_raw': best['bg_counts_raw'],
        'bg_total_width': best['bg_total_width'],
        'band_eff_width': band_eff_width,
        'fit_diag': best['diag'],
    }


def neutral_loss_occurrence_report(mp, m1, m2, mn_all, detector_efficiency,
                                    total_ions_detected,
                                    exclude_peak_mass=None,
                                    exclude_peak_halfwidth=0.5,
                                    bg_width=1.0, bg_gap=0.25,
                                    ranges=None, **fit_kwargs):
    """
    Reports unranged in-band counts, baseline, template-fit channel
    amplitude and estimated true dissociation occurrence for a
    1-ionic + 1-neutral pathway. Only ONE charged fragment is detected, so
    the event count is corrected by a single power of `detector_efficiency`.

    Pass `ranges=read_rrng(...)` to use the improved unranged-ions /
    peak-tail-baseline / template-fit method (see
    score_single_ion_neutral_loss; extra keyword arguments such as
    range_margin, fit_bin_width, baseline_orders, baseline_span_scales go
    straight to it). With ranges=None the old flat-excess method runs.

    With the improved method, n_true_dissociation_events = A_best /
    efficiency, where A_best is the TOTAL channel count (it includes the
    part of the tail hidden under ranged peaks), and the *_low / *_high
    entries give the range over the baseline choices. 'n_excess' remains the
    visible excess in unranged bins.
    """
    stats = score_single_ion_neutral_loss(
        mp, m1, m2, mn_all,
        exclude_peak_mass=exclude_peak_mass,
        exclude_peak_halfwidth=exclude_peak_halfwidth,
        bg_width=bg_width, bg_gap=bg_gap, ranges=ranges, **fit_kwargs)
    total_ions_evaporated = total_ions_detected / detector_efficiency

    def rate(n_ev):
        return 1e6 * n_ev / total_ions_evaporated if total_ions_evaporated > 0 else 0.0

    print(f"Band [m1_prime.min(), m1_prime.max()]: [{stats['band_lo']:.4f}, {stats['band_hi']:.4f}] Da")
    if stats['method'] == 'legacy_flat_excess':
        print("!! Legacy method (no ranges given): counts real ranged peaks inside the band "
              "and scales narrow background windows - pass ranges=read_rrng(...) instead.")
        n_true = stats['n_excess'] / detector_efficiency
        print(f"Raw ions in band: {stats['n_in_band']}")
        print(f"Expected local background in band: {stats['n_bg_expected']:.1f}")
        print(f"Excess tail ions (above local bg): {stats['n_excess']:.1f}")
        print(f"Estimated TRUE dissociation events (excess / efficiency): {n_true:.0f}")
        print(f"Estimated total ions evaporated (total_detected / efficiency): {total_ions_evaporated:.0f}")
        print(f"Dissociation rate: {rate(n_true):.1f} ppm (per million evaporated ions)")
        return {**stats, 'detector_efficiency': detector_efficiency,
                'n_true_dissociation_events': n_true,
                'total_ions_evaporated_estimate': total_ions_evaporated,
                'rate_ppm': rate(n_true)}

    n_true = stats['A_best'] / detector_efficiency
    n_true_lo = stats['A_low'] / detector_efficiency
    n_true_hi = stats['A_high'] / detector_efficiency
    print(f"Unranged ions in band: {stats['n_in_band']}  "
          f"(baseline expectation {stats['n_bg_expected']:.0f}, "
          f"visible excess {stats['n_excess']:.0f})")
    print(f"Visible fraction of the tail (rest hidden under ranged peaks): "
          f"{stats['visible_fraction']:.3f}")
    print(f"Channel amplitude A (total ions, {stats['n_variants']} of "
          f"{stats.get('n_variants_tried', stats['n_variants'])} baseline variants kept): "
          f"best {stats['A_best']:.0f}  range [{stats['A_low']:.0f}, {stats['A_high']:.0f}]  "
          f"(counting error +/-{stats['A_stat_err']:.0f})")
    print(f"Estimated TRUE dissociation events (A / efficiency): {n_true:.0f}  "
          f"range [{n_true_lo:.0f}, {n_true_hi:.0f}]")
    print(f"Estimated total ions evaporated (total_detected / efficiency): {total_ions_evaporated:.0f}")
    print(f"Dissociation rate: {rate(n_true):.1f} ppm  range [{rate(n_true_lo):.1f}, "
          f"{rate(n_true_hi):.1f}] (per million evaporated ions)")
    if 'chi2_red_null_median' in stats:
        print(f"Peak-tail baseline: {stats['n_tail_sources']} tail sources; reduced chi2 "
              f"{stats['baseline_chi2_red_median']:.2f} with template vs "
              f"{stats['chi2_red_null_median']:.2f} without; template improves the fit by "
              f"delta-deviance {stats['delta_dev_median']:.0f}.")
    if stats['baseline_chi2_red_median'] > 5:
        print(f"!! Model does not describe the unranged continuum (median reduced chi2 "
              f"{stats['baseline_chi2_red_median']:.1f}): look at the fit plot for an unranged peak "
              f"or bump and pass it via extra_peak_masses=(...) (peak with a tail) or "
              f"extra_mask_intervals=((lo, hi),) (just remove it); trust the A range, "
              f"not the counting error.")
    if stats['A_low'] == 0.0:
        print(f"!! The data are also consistent with NO neutral-loss tail (A_low = 0). "
              f"Quote this as an UPPER LIMIT: A < {stats['A_high']:.0f} ions, i.e. "
              f"< {n_true_hi:.0f} dissociation events, < {rate(n_true_hi):.1f} ppm.")
    return {**stats, 'detector_efficiency': detector_efficiency,
            'n_true_dissociation_events': n_true,
            'n_true_dissociation_events_low': n_true_lo,
            'n_true_dissociation_events_high': n_true_hi,
            'total_ions_evaporated_estimate': total_ions_evaporated,
            'rate_ppm': rate(n_true), 'rate_ppm_low': rate(n_true_lo),
            'rate_ppm_high': rate(n_true_hi)}


def plot_neutral_loss_fit(stats, label='', out_path='neutral_loss_fit.png'):
    """Diagnostic plot of the improved method's best variant: unranged ion
    density (counts/Da of free mass axis), fitted baseline, baseline +
    template inside the band. Pass the dict returned by
    score_single_ion_neutral_loss / neutral_loss_occurrence_report (with
    ranges=...). Inspect it: the baseline should follow the data outside
    the band, and the template should account for any bump inside it."""
    d = stats['fit_diag']
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(d['centres'], d['density'], '.', ms=3, color='steelblue', label='unranged ions')
    ax.plot(d['centres'], d['baseline_density'], '-', color='gray', lw=1.5, label='baseline')
    ax.plot(d['centres'], d['model_density'], '-', color='crimson', lw=1.5,
            label='baseline + template')
    ax.axvspan(stats['band_lo'], stats['band_hi'], color='crimson', alpha=0.08)
    ax.set_yscale('log')
    ax.set_xlabel('Mass-to-charge ratio, m/n (Da)')
    ax.set_ylabel('Unranged ions per Da of free mass axis')
    ax.set_title(f"Neutral-loss fit {label}  A={stats['A_best']:.0f} "
                 f"[{stats['A_low']:.0f}, {stats['A_high']:.0f}]")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_1d_neutral_loss_spectrum(mn_all, pathways, out_path='neutral_loss_1d_spectrum.png',
                                  m_range=(25.0, 65.0), bin_width=0.05):
    """
    Builds a plain 1D histogram of `mn_all` (all ions, not filtered by
    multiplicity and not pair-streamed) and overlays shaded vertical
    bands `[m1_prime.min(), m1_prime.max()]` for 1-ionic + 1-neutral
    dissociation pathways.
    """
    mn = np.asarray(mn_all, dtype=float)
    bins = np.arange(m_range[0], m_range[1] + bin_width, bin_width)
    counts, edges = np.histogram(mn, bins=bins)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.hist(mn, bins=bins, histtype='stepfilled', color='steelblue',
            alpha=0.75, label='All ions m/n (unfiltered)')
    ax.set_yscale('log')
    ax.set_ylim(bottom=max(0.8, 0.5))

    for mp, m1, m2, label, color in pathways:
        band_lo, band_hi, _ = single_ion_band_bounds(mp, m1, m2)
        ax.axvspan(
            band_lo, band_hi,
            color=color, alpha=0.25,
            label=f"{label} [{band_lo:.2f}, {band_hi:.2f}] Da"
        )

    ax.set_xlim(m_range[0], m_range[1])
    ax.set_xlabel('Mass-to-charge ratio, m/n (Da)')
    ax.set_ylabel('Ion counts (log scale)')
    ax.set_title('1D Mass Spectrum with 1-Ionic + 1-Neutral Dissociation Band')
    ax.legend(loc='upper right', fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return counts, edges


def breakup_fraction_from_mass(mp, m1, m1_observed):
    """
    Inverse of Eq. (2.8): given an observed (measured) daughter-ion mass
    m1_observed, solve for the fractional potential drop Vd/V0 at which
    the parent ion (mass mp) must have dissociated to produce that shift.
    """
    m1_observed = np.asarray(m1_observed, dtype=float)
    denom = m1_observed * (m1 - mp)
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = mp * (m1 - m1_observed) / denom
    frac = np.where((frac >= 0) & (frac < 1), frac, np.nan)
    return frac


def breakup_voltage_from_mass(mp, m1, m1_observed, v0):
    """
    Same as breakup_fraction_from_mass, but scaled by the ACTUAL recorded
    accelerating voltage (V0) for that event to give a real Vd in volts.
    """
    frac = breakup_fraction_from_mass(mp, m1, m1_observed)
    return frac * np.asarray(v0, dtype=float)


def breakup_location_histogram(mp, m1, m2, mn_i, mn_j, tolerance=0.15, bins=40):
    """
    Selects the subset of real ion-pair data points lying close to the
    theoretical dissociation track for pathway mp -> m1 + m2, converts
    each one to its implied Vd/V0 via breakup_fraction_from_mass, and
    returns a 1D histogram of breakup locations along the flight path.
    """
    track_m1, track_m2 = dissociation_track(mp, m1, m2, n_points=2000)

    from scipy.spatial import cKDTree
    track_points = np.column_stack([track_m1, track_m2])
    tree = cKDTree(track_points)
    data_points = np.column_stack([mn_i, mn_j])
    dist, _ = tree.query(data_points)
    on_track = dist < tolerance

    frac = breakup_fraction_from_mass(mp, m1, mn_i[on_track])
    frac = frac[~np.isnan(frac)]

    counts, edges = np.histogram(frac, bins=bins, range=(0, 1))
    return counts, edges, frac
