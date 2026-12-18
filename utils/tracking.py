# Position/velocity estimators for timestamped noisy position reports
#
# All functions are vectorised over users. Inputs:
#   times:   (K,) report times in seconds, increasing (the last is "now")
#   reports: (K, N, 2) reported 2D positions in metres
# Each returns (position_now, velocity): both (N, 2), position at times[-1].

import numpy as np


def difference_velocity(times, reports):
    """Velocity from the first and last report; position is the last report."""
    velocity = (reports[-1] - reports[0]) / (times[-1] - times[0])
    return reports[-1].copy(), velocity


def least_squares_track(times, reports):
    """Fit a straight constant-velocity line through all reports."""
    t = times - times[-1]                      # 0 at the latest report
    design = np.stack((np.ones_like(t), t), axis=1)
    # Solve for every user and axis at once: (2, K) @ (K, N*2).
    coeffs, *_ = np.linalg.lstsq(design, reports.reshape(len(t), -1), rcond=None)
    coeffs = coeffs.reshape(2, *reports.shape[1:])
    return coeffs[0], coeffs[1]


def kalman_cv(times, reports, meas_std_axis, accel_std=0.5, init_speed_std=30.0):
    """Constant-velocity Kalman filter over the reports.

    State per user and axis: [position, velocity]. The process model is white
    acceleration with standard deviation accel_std (m/s^2), giving the usual
    discrete covariance q * [[dt^3/3, dt^2/2], [dt^2/2, dt]] with q = accel_std^2.
    The filter starts at the first report with zero velocity and a broad
    velocity prior (init_speed_std, m/s). Axes are independent, so x and y run
    as separate 2-state filters. Returns the filtered position/velocity at the
    last report and the final 2x2 covariance (same for every user and axis).
    """
    r = max(float(meas_std_axis), 1e-6) ** 2   # avoid a singular update at zero noise
    q = accel_std ** 2
    state = np.stack((reports[0], np.zeros_like(reports[0])), axis=0)   # (2, N, 2)
    cov = np.diag([r, init_speed_std ** 2])
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        state = np.einsum("ij,jna->ina", transition, state)
        cov = transition @ cov @ transition.T + q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        # Measure position only: H = [1, 0].
        gain = cov[:, 0] / (cov[0, 0] + r)
        innovation = reports[k] - state[0]
        state = state + gain[:, None, None] * innovation[None]
        cov = cov - np.outer(gain, cov[0])
    return state[0], state[1], cov


def predict_position(position_now, velocity, horizon_s):
    """Constant-velocity extrapolation over horizon_s seconds."""
    return position_now + velocity * horizon_s


def path_on_grid(tree, starts, velocities, t_start, t_end, max_gap_m=0.75, step_m=0.5):
    """True where a straight constant-velocity path stays on the receiver grid.

    Samples each user's true path from t_start to t_end (seconds, relative to
    the start position) about every step_m metres and requires every sample to
    be within max_gap_m of a dataset point. On a 1 m grid an open-street point
    is at most ~0.71 m from a receiver, so a larger gap means the path crosses
    a building, a blocked area or leaves the map.
    tree: cKDTree of dataset positions; starts, velocities: (N, 2).
    """
    speed = np.linalg.norm(velocities, axis=1)
    n_samples = max(2, int(np.ceil(speed.max() * (t_end - t_start) / step_m)) + 1)
    times = np.linspace(t_start, t_end, n_samples)
    samples = starts[None] + velocities[None] * times[:, None, None]       # (S, N, 2)
    gap, _ = tree.query(samples.reshape(-1, 2))
    return np.all(gap.reshape(n_samples, -1) <= max_gap_m, axis=0)


def gnss_correlated_noise(times, n_users, loc_std, tau_s=5.0, jitter_std=0.2, rng=None):
    """Generate 2D time-correlated GNSS-like position errors matching radial RMS loc_std.

    Combines a stationary discrete-time Gauss-Markov (Ornstein-Uhlenbeck) bias
    with correlation time `tau_s` and small independent per-report jitter
    `jitter_std` (radial RMS, capped at `loc_std`). Per-axis variances satisfy
    sigma_bias^2 + sigma_jitter^2 = (loc_std / sqrt(2))^2 so the marginal
    radial RMS displacement at every report time equals `loc_std`.

    Returns:
        errors: (K, N, 2) array of 2D position errors in metres.
    """
    times = np.asarray(times, dtype=float)
    k_len = len(times)
    if loc_std <= 0.0:
        return np.zeros((k_len, n_users, 2), dtype=float)
    if rng is None:
        rng = np.random.default_rng()

    total_axis_var = (float(loc_std) ** 2) / 2.0
    eff_jitter = min(float(jitter_std), float(loc_std))
    jitter_axis_var = (eff_jitter ** 2) / 2.0
    bias_axis_std = np.sqrt(max(total_axis_var - jitter_axis_var, 0.0))
    jitter_axis_std = np.sqrt(jitter_axis_var)

    bias = np.zeros((k_len, n_users, 2), dtype=float)
    if bias_axis_std > 0.0:
        bias[0] = rng.normal(0.0, bias_axis_std, size=(n_users, 2))
        for k in range(1, k_len):
            dt = max(float(times[k] - times[k - 1]), 0.0)
            alpha = np.exp(-dt / float(tau_s)) if tau_s > 0.0 else 0.0
            innov_std = bias_axis_std * np.sqrt(max(1.0 - alpha ** 2, 0.0))
            bias[k] = alpha * bias[k - 1] + rng.normal(0.0, innov_std, size=(n_users, 2))

    jitter = rng.normal(0.0, jitter_axis_std, size=(k_len, n_users, 2)) if jitter_axis_std > 0.0 else 0.0
    return bias + jitter


def project_onto_route(xy, starts, ends, lengths, cumulative):
    """Orthogonally project 2D point(s) onto a route polyline.

    Args:
        xy: (2,) or (..., 2) query coordinates in metres.
        starts, ends: (M, 2) segment endpoints.
        lengths: (M,) segment lengths (> 0).
        cumulative: (M+1,) cumulative arc lengths starting at 0.

    Returns:
        s_hat: projected arc length(s) along the route.
        snapped_xy: projected 2D point(s) on the route.
        cross_track_m: perpendicular distance(s) from query to route.
    """
    pts = np.asarray(xy, dtype=float)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    orig_shape = pts.shape[:-1]
    flat = pts.reshape(-1, 2)  # (Q, 2)

    seg_vec = ends - starts  # (M, 2)
    seg_len_sq = np.maximum(lengths ** 2, 1e-18)  # (M,)
    # Projection fraction t in [0, 1] for every (query, segment) pair.
    rel = flat[:, None, :] - starts[None, :, :]  # (Q, M, 2)
    t = np.sum(rel * seg_vec[None, :, :], axis=-1) / seg_len_sq[None, :]  # (Q, M)
    t = np.clip(t, 0.0, 1.0)
    proj = starts[None, :, :] + t[:, :, None] * seg_vec[None, :, :]  # (Q, M, 2)
    dist_sq = np.sum((flat[:, None, :] - proj) ** 2, axis=-1)  # (Q, M)

    best = np.argmin(dist_sq, axis=1)
    q_idx = np.arange(len(flat))
    snapped = proj[q_idx, best]
    s_hat = cumulative[best] + t[q_idx, best] * lengths[best]
    cross_track = np.sqrt(dist_sq[q_idx, best])

    if single:
        return float(s_hat[0]), snapped[0], float(cross_track[0])
    return (
        s_hat.reshape(orig_shape),
        snapped.reshape(*orig_shape, 2),
        cross_track.reshape(orig_shape),
    )


def advance_along_route(starts, ends, lengths, cumulative, s_start, delta_s):
    """Advance along a route polyline from arc length `s_start` by `delta_s`."""
    s_target = np.clip(np.asarray(s_start, dtype=float) + np.asarray(delta_s, dtype=float), 0.0, cumulative[-1])
    scalar = s_target.ndim == 0
    s_flat = np.atleast_1d(s_target)
    ids = np.searchsorted(cumulative[1:], s_flat, side="right").clip(max=len(lengths) - 1)
    frac = (s_flat - cumulative[ids]) / np.maximum(lengths[ids], 1e-18)
    xy = starts[ids] + frac[:, None] * (ends[ids] - starts[ids])
    return xy[0] if scalar else xy.reshape(*s_target.shape, 2)
