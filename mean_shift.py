"""Mean Shift clustering and segmentation from scratch (NumPy only, grayscale and RGB).

Implements both a straightforward per-pixel baseline (`mean_shift_baseline`) and a
memory-bounded vectorized active-set implementation (`mean_shift_optimized`) that
executes the same mathematical Mean Shift procedure with product Gaussian or Uniform
kernels and independent spatial / color bandwidths.
"""
import math
import time

import numpy as np

KERNEL_GAUSSIAN = "Gaussian"
KERNEL_UNIFORM = "Uniform (flat)"
KERNELS = (KERNEL_GAUSSIAN, KERNEL_UNIFORM)

METHOD_OPTIMIZED = "Optimized (vectorized)"
METHOD_BASELINE = "Baseline (per-pixel)"
METHODS = (METHOD_OPTIMIZED, METHOD_BASELINE)

VIEW_MODE_COLORS = "Mode colors"
VIEW_CLUSTER_MAP = "Cluster map"
VIEW_BOUNDARY = "Boundary overlay"
VIEW_MODES = (VIEW_MODE_COLORS, VIEW_CLUSTER_MAP, VIEW_BOUNDARY)


class MeanShiftCancelled(Exception):
    """Raised when an in-flight Mean Shift operation is cancelled."""


def _check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise MeanShiftCancelled("Mean Shift was cancelled.")


def _validate_inputs(
    image,
    spatial_bandwidth,
    color_bandwidth,
    tol,
    max_iter,
    merge_threshold,
    kernel,
    use_spatial,
    kernel_support,
):
    """Validate image and Mean Shift parameters."""
    if not isinstance(image, np.ndarray):
        image = np.asarray(image)
    if image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 2:
        img = image.astype(np.float64, copy=False)
        channels = 1
    elif image.ndim == 3:
        if image.shape[2] == 1:
            img = image[:, :, 0].astype(np.float64, copy=False)
            channels = 1
        elif image.shape[2] == 3:
            img = image.astype(np.float64, copy=False)
            channels = 3
        else:
            raise ValueError(f"Expected 3-channel RGB image, got shape {image.shape}.")
    else:
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {image.shape}.")

    if use_spatial and spatial_bandwidth <= 0:
        raise ValueError("spatial_bandwidth must be > 0 when use_spatial=True.")
    if color_bandwidth <= 0:
        raise ValueError("color_bandwidth must be > 0.")
    if tol <= 0:
        raise ValueError("Convergence tolerance (tol) must be > 0.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    if merge_threshold < 0:
        raise ValueError("merge_threshold must be non-negative.")
    if kernel not in KERNELS:
        raise ValueError(f"Unknown kernel: {kernel}. Expected one of {KERNELS}.")

    if kernel_support is None:
        support = 2.0 if kernel == KERNEL_GAUSSIAN else 1.0
    else:
        if kernel_support <= 0:
            raise ValueError("kernel_support must be > 0.")
        support = float(kernel_support)

    return img, channels, support


def _build_feature_grid(img, channels, use_spatial):
    """Return (H, W, D) float64 features: [y, x, color...] or [color...]."""
    h, w = img.shape[:2]
    color = img[:, :, None] if channels == 1 else img
    if not use_spatial:
        return color.astype(np.float64, copy=True)

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float64),
        np.arange(w, dtype=np.float64),
        indexing="ij",
    )
    return np.concatenate((yy[:, :, None], xx[:, :, None], color), axis=2)


def _merge_modes(
    modes_flat,
    use_spatial,
    spatial_bandwidth,
    merge_threshold,
    spatial_merge_bandwidth=None,
    cancel_event=None,
):
    """Merge converged mode vectors that fall within merge thresholds.

    Spatial and color distances are checked independently when `use_spatial` is True:
    two modes merge if ||m_s1 - m_s2|| <= spatial_merge_bandwidth AND
    ||m_r1 - m_r2|| <= merge_threshold.
    """
    n_samples, dim = modes_flat.shape
    color_start = 2 if use_spatial else 0
    color_thresh_sq = float(merge_threshold) ** 2

    if use_spatial:
        hs_merge = float(spatial_bandwidth if spatial_merge_bandwidth is None else spatial_merge_bandwidth)
        hs_merge_sq = hs_merge * hs_merge
    else:
        hs_merge_sq = 0.0

    # Collapse nearly-identical converged modes (within 1e-4) before greedy merging
    # for large speedups without changing cluster assignments.
    _check_cancelled(cancel_event)
    quant = np.round(modes_flat, decimals=4)
    uniq_modes, inv_idx, uniq_counts = np.unique(
        quant, axis=0, return_inverse=True, return_counts=True
    )
    _check_cancelled(cancel_event)
    inv_idx = inv_idx.ravel()
    # Use exact average of original modes per unique rounded bucket
    n_uniq = uniq_modes.shape[0]
    uniq_exact = np.zeros((n_uniq, dim), dtype=np.float64)
    np.add.at(uniq_exact, inv_idx, modes_flat)
    uniq_exact /= uniq_counts[:, None]

    # Process larger basins first so dominant modes anchor clusters deterministically
    order = np.argsort(-uniq_counts, kind="mergesort")

    cap = min(n_uniq, 128)
    centers = np.empty((cap, dim), dtype=np.float64)
    center_sums = np.empty((cap, dim), dtype=np.float64)
    center_weights = np.empty(cap, dtype=np.float64)
    n_clusters = 0
    uniq_labels = np.empty(n_uniq, dtype=np.int32)
    if use_spatial:
        bucket_size = hs_merge if hs_merge > 0 else 1.0
        bucket_radius = int(math.ceil(hs_merge / bucket_size))
        spatial_buckets = {}
        center_buckets = []

    for u_idx in order:
        _check_cancelled(cancel_event)
        pt = uniq_exact[u_idx]
        w = float(uniq_counts[u_idx])
        matched = -1

        if n_clusters > 0:
            if use_spatial:
                pt_bucket = (math.floor(pt[0] / bucket_size), math.floor(pt[1] / bucket_size))
                candidate_set = set()
                for dy in range(-bucket_radius, bucket_radius + 1):
                    for dx in range(-bucket_radius, bucket_radius + 1):
                        candidate_set.update(
                            spatial_buckets.get(
                                (pt_bucket[0] + dy, pt_bucket[1] + dx), ()
                            )
                        )
                best_score = float("inf")
                for candidate in sorted(candidate_set):
                    center = centers[candidate]
                    dr2 = 0.0
                    for channel in range(color_start, dim):
                        color_delta = center[channel] - pt[channel]
                        dr2 += color_delta * color_delta
                    if not dr2 <= color_thresh_sq:
                        continue

                    dy = center[0] - pt[0]
                    dx = center[1] - pt[1]
                    ds2 = dy * dy + dx * dx
                    if not ds2 <= hs_merge_sq:
                        continue

                    score = ds2 / max(hs_merge_sq, 1e-12) + dr2 / max(color_thresh_sq, 1e-12)
                    if score < best_score:
                        best_score = score
                        matched = candidate
            else:
                active_centers = centers[:n_clusters]
                dr2 = np.sum((active_centers[:, color_start:] - pt[color_start:]) ** 2, axis=1)
                mask = dr2 <= color_thresh_sq
                if np.any(mask):
                    score = np.where(mask, dr2, np.inf)
                    matched = int(np.argmin(score))

        if matched >= 0:
            uniq_labels[u_idx] = matched
            center_weights[matched] += w
            center_sums[matched] += pt * w
            centers[matched] = center_sums[matched] / center_weights[matched]
            if use_spatial:
                old_bucket = center_buckets[matched]
                new_bucket = (
                    math.floor(centers[matched, 0] / bucket_size),
                    math.floor(centers[matched, 1] / bucket_size),
                )
                if new_bucket != old_bucket:
                    spatial_buckets[old_bucket].remove(matched)
                    if not spatial_buckets[old_bucket]:
                        del spatial_buckets[old_bucket]
                    spatial_buckets.setdefault(new_bucket, set()).add(matched)
                    center_buckets[matched] = new_bucket
        else:
            if n_clusters >= cap:
                cap *= 2
                new_c = np.empty((cap, dim), dtype=np.float64)
                new_s = np.empty((cap, dim), dtype=np.float64)
                new_w = np.empty(cap, dtype=np.float64)
                new_c[:n_clusters] = centers[:n_clusters]
                new_s[:n_clusters] = center_sums[:n_clusters]
                new_w[:n_clusters] = center_weights[:n_clusters]
                centers, center_sums, center_weights = new_c, new_s, new_w
            centers[n_clusters] = pt
            center_sums[n_clusters] = pt * w
            center_weights[n_clusters] = w
            uniq_labels[u_idx] = n_clusters
            if use_spatial:
                bucket = (
                    math.floor(pt[0] / bucket_size),
                    math.floor(pt[1] / bucket_size),
                )
                spatial_buckets.setdefault(bucket, set()).add(n_clusters)
                center_buckets.append(bucket)
            n_clusters += 1

    raw_labels = uniq_labels[inv_idx]
    final_centers = centers[:n_clusters]

    # Sort cluster IDs by pixel count descending for clean, deterministic numbering
    pixel_counts = np.bincount(raw_labels, minlength=n_clusters)
    sort_order = np.argsort(-pixel_counts, kind="mergesort")
    remap = np.empty(n_clusters, dtype=np.int32)
    remap[sort_order] = np.arange(n_clusters, dtype=np.int32)
    return remap[raw_labels], final_centers[sort_order]


def _finalize_result(
    modes_2d,
    iters_2d,
    channels,
    use_spatial,
    spatial_bandwidth,
    merge_threshold,
    spatial_merge_bandwidth,
    method_name,
    elapsed_ms,
    cancel_event=None,
):
    """Merge modes, label pixels, and reconstruct segmented uint8 image."""
    _check_cancelled(cancel_event)
    h, w, dim = modes_2d.shape
    labels_flat, cluster_centers = _merge_modes(
        modes_2d.reshape(-1, dim),
        use_spatial=use_spatial,
        spatial_bandwidth=spatial_bandwidth,
        merge_threshold=merge_threshold,
        spatial_merge_bandwidth=spatial_merge_bandwidth,
        cancel_event=cancel_event,
    )
    _check_cancelled(cancel_event)
    labels_2d = labels_flat.reshape(h, w)
    color_start = 2 if use_spatial else 0
    center_colors = np.rint(np.clip(cluster_centers[:, color_start:], 0.0, 255.0)).astype(np.uint8)
    segmented = center_colors[labels_2d]
    if channels == 1:
        segmented = segmented[:, :, 0]

    return {
        "labels": labels_2d,
        "segmented": segmented,
        "modes": modes_2d,
        "cluster_centers": cluster_centers,
        "num_clusters": int(cluster_centers.shape[0]),
        "mean_iterations": float(iters_2d.mean()),
        "max_iterations_used": int(iters_2d.max()),
        "method": method_name,
        "elapsed_ms": elapsed_ms,
    }


def mean_shift_baseline(
    image,
    spatial_bandwidth=4.0,
    color_bandwidth=20.0,
    tol=2.5,
    max_iter=10,
    merge_threshold=15.0,
    kernel=KERNEL_GAUSSIAN,
    use_spatial=True,
    kernel_support=None,
    spatial_merge_bandwidth=None,
    cancel_event=None,
):
    """Baseline Mean Shift segmentation processing every pixel sequentially."""
    t_start = time.perf_counter()
    _check_cancelled(cancel_event)
    img, channels, support = _validate_inputs(
        image, spatial_bandwidth, color_bandwidth, tol, max_iter,
        merge_threshold, kernel, use_spatial, kernel_support,
    )
    h, w = img.shape[:2]
    _check_cancelled(cancel_event)
    features = _build_feature_grid(img, channels, use_spatial)
    _check_cancelled(cancel_event)
    modes = features.copy()
    iters_used = np.zeros((h, w), dtype=np.int32)

    hs = float(spatial_bandwidth)
    hr = float(color_bandwidth)
    hs_sq = hs * hs
    hr_sq = hr * hr
    r_s = support * hs if use_spatial else 0.0
    r_r = support * hr
    r_s_sq = r_s * r_s
    r_r_sq = r_r * r_r
    tol_sq = float(tol) ** 2
    is_gaussian = kernel == KERNEL_GAUSSIAN

    if use_spatial:
        for y0 in range(h):
            for x0 in range(w):
                _check_cancelled(cancel_event)
                cur = modes[y0, x0].copy()
                for it in range(1, max_iter + 1):
                    _check_cancelled(cancel_event)
                    yc, xc = cur[0], cur[1]
                    cc = cur[2:]

                    y_min = max(0, int(math.floor(yc - r_s)))
                    y_max = min(h, int(math.ceil(yc + r_s)) + 1)
                    x_min = max(0, int(math.floor(xc - r_s)))
                    x_max = min(w, int(math.ceil(xc + r_s)) + 1)

                    patch = features[y_min:y_max, x_min:x_max]
                    ds2 = (patch[:, :, 0] - yc) ** 2 + (patch[:, :, 1] - xc) ** 2
                    dr2 = np.sum((patch[:, :, 2:] - cc) ** 2, axis=2)

                    mask = (ds2 <= r_s_sq) & (dr2 <= r_r_sq)
                    if not np.any(mask):
                        iters_used[y0, x0] = it
                        break

                    if is_gaussian:
                        weights = np.exp(-0.5 * (ds2[mask] / hs_sq + dr2[mask] / hr_sq))
                    else:
                        weights = np.ones(int(np.count_nonzero(mask)), dtype=np.float64)

                    w_sum = float(weights.sum())
                    if w_sum <= 0.0:
                        iters_used[y0, x0] = it
                        break

                    pts = patch[mask]
                    new_cur = (weights[:, None] * pts).sum(axis=0) / w_sum
                    shift_sq = float(np.sum((new_cur - cur) ** 2))
                    cur = new_cur
                    iters_used[y0, x0] = it
                    if shift_sq < tol_sq:
                        break
                modes[y0, x0] = cur
    else:
        flat_feats = features.reshape(-1, channels)
        flat_modes = modes.reshape(-1, channels)
        flat_iters = iters_used.ravel()
        for idx in range(flat_feats.shape[0]):
            _check_cancelled(cancel_event)
            cur = flat_modes[idx].copy()
            for it in range(1, max_iter + 1):
                _check_cancelled(cancel_event)
                dr2 = np.sum((flat_feats - cur) ** 2, axis=1)
                mask = dr2 <= r_r_sq
                if not np.any(mask):
                    flat_iters[idx] = it
                    break

                if is_gaussian:
                    weights = np.exp(-0.5 * (dr2[mask] / hr_sq))
                else:
                    weights = np.ones(int(np.count_nonzero(mask)), dtype=np.float64)

                w_sum = float(weights.sum())
                if w_sum <= 0.0:
                    flat_iters[idx] = it
                    break

                new_cur = (weights[:, None] * flat_feats[mask]).sum(axis=0) / w_sum
                shift_sq = float(np.sum((new_cur - cur) ** 2))
                cur = new_cur
                flat_iters[idx] = it
                if shift_sq < tol_sq:
                    break
            flat_modes[idx] = cur

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return _finalize_result(
        modes,
        iters_used,
        channels=channels,
        use_spatial=use_spatial,
        spatial_bandwidth=hs,
        merge_threshold=merge_threshold,
        spatial_merge_bandwidth=spatial_merge_bandwidth,
        method_name=METHOD_BASELINE,
        elapsed_ms=elapsed_ms,
        cancel_event=cancel_event,
    )


def mean_shift_optimized(
    image,
    spatial_bandwidth=4.0,
    color_bandwidth=20.0,
    tol=2.5,
    max_iter=10,
    merge_threshold=15.0,
    kernel=KERNEL_GAUSSIAN,
    use_spatial=True,
    kernel_support=None,
    spatial_merge_bandwidth=None,
    cancel_event=None,
):
    """Optimized Mean Shift segmentation using chunked vectorization and active-set pruning.

    Without spatial coordinates (`use_spatial=False`), deduplicates identical color/intensity
    vectors with exact multiplicity weights, reducing redundant trajectories dramatically.
    With spatial coordinates (`use_spatial=True`), vectorizes neighborhood gathering over
    memory-bounded batches of unconverged pixels while executing the exact same Mean Shift
    update equations as `mean_shift_baseline`.
    """
    t_start = time.perf_counter()
    _check_cancelled(cancel_event)
    img, channels, support = _validate_inputs(
        image, spatial_bandwidth, color_bandwidth, tol, max_iter,
        merge_threshold, kernel, use_spatial, kernel_support,
    )
    _check_cancelled(cancel_event)
    h, w = img.shape[:2]
    features = _build_feature_grid(img, channels, use_spatial)
    _check_cancelled(cancel_event)

    hs = float(spatial_bandwidth)
    hr = float(color_bandwidth)
    hs_sq = hs * hs
    hr_sq = hr * hr
    r_s = support * hs if use_spatial else 0.0
    r_r = support * hr
    r_s_sq = r_s * r_s
    r_r_sq = r_r * r_r
    tol_sq = float(tol) ** 2
    is_gaussian = kernel == KERNEL_GAUSSIAN

    if not use_spatial:
        flat_feats = features.reshape(-1, channels)
        uniq_feats, inv_idx, uniq_counts = np.unique(
            flat_feats, axis=0, return_inverse=True, return_counts=True
        )
        _check_cancelled(cancel_event)
        inv_idx = inv_idx.ravel()
        n_uniq = uniq_feats.shape[0]
        cur_modes = uniq_feats.copy()
        active = np.ones(n_uniq, dtype=bool)
        uniq_iters = np.zeros(n_uniq, dtype=np.int32)
        counts_f = uniq_counts.astype(np.float64)

        batch_size = max(16, min(1024, 1_500_000 // max(n_uniq, 1)))
        for it in range(1, max_iter + 1):
            _check_cancelled(cancel_event)
            active_idx = np.flatnonzero(active)
            if active_idx.size == 0:
                break
            uniq_iters[active_idx] = it

            for start in range(0, active_idx.size, batch_size):
                _check_cancelled(cancel_event)
                b_idx = active_idx[start:start + batch_size]
                batch = cur_modes[b_idx]  # (B, C)
                diff = uniq_feats[None, :, :] - batch[:, None, :]  # (B, U, C)
                dr2 = np.sum(diff * diff, axis=2)  # (B, U)
                valid = dr2 <= r_r_sq

                if is_gaussian:
                    w_mat = np.where(valid, np.exp(-0.5 * (dr2 / hr_sq)), 0.0) * counts_f[None, :]
                else:
                    w_mat = valid.astype(np.float64) * counts_f[None, :]

                w_sum = w_mat.sum(axis=1)
                has_w = w_sum > 0.0
                safe_sum = np.where(has_w, w_sum, 1.0)
                new_batch = (w_mat @ uniq_feats) / safe_sum[:, None]
                new_batch = np.where(has_w[:, None], new_batch, batch)

                shift_sq = np.sum((new_batch - batch) ** 2, axis=1)
                cur_modes[b_idx] = new_batch
                converged = (~has_w) | (shift_sq < tol_sq)
                active[b_idx[converged]] = False

        modes = cur_modes[inv_idx].reshape(h, w, channels)
        iters_used = uniq_iters[inv_idx].reshape(h, w)
    else:
        n_pixels = h * w
        dim = 2 + channels
        color_grid = img[:, :, None] if channels == 1 else img
        flat_feats = features.reshape(n_pixels, dim)
        cur_modes = flat_feats.copy()
        active = np.ones(n_pixels, dtype=bool)
        flat_iters = np.zeros(n_pixels, dtype=np.int32)

        r_s_int = int(math.ceil(r_s))
        # +1 margin guarantees every pixel within Euclidean r_s of continuous (yc, xc)
        # is covered when centering on (rint(yc), rint(xc)).
        win_rad = r_s_int + 1
        win_side = 2 * win_rad + 1
        use_local_window = (win_side * win_side) < n_pixels

        if use_local_window:
            dy_vals = np.arange(-win_rad, win_rad + 1, dtype=np.int32)
            dx_vals = np.arange(-win_rad, win_rad + 1, dtype=np.int32)
            oy_grid, ox_grid = np.meshgrid(dy_vals, dx_vals, indexing="ij")
            # Pre-filter corner offsets whose distance exceeds r_s + sqrt(2)*0.5 + eps
            max_offset_dist = r_s + 0.8
            keep = (oy_grid * oy_grid + ox_grid * ox_grid) <= (max_offset_dist * max_offset_dist)
            offset_y = oy_grid[keep]
            offset_x = ox_grid[keep]
            color_channels = [np.ascontiguousarray(color_grid[:, :, c]) for c in range(channels)]
            max_batch_elements = 75_000
            batch_size = max(1, min(128, max_batch_elements // offset_y.size))

            for it in range(1, max_iter + 1):
                _check_cancelled(cancel_event)
                active_idx = np.flatnonzero(active)
                if active_idx.size == 0:
                    break
                flat_iters[active_idx] = it

                n_active = active_idx.size
                # Tail optimization: once few pixels remain active, direct spatial
                # window slicing beats sweeping all offset pairs across the grid.
                if n_active <= max(128, offset_y.size // 4):
                    for pix_idx in active_idx:
                        _check_cancelled(cancel_event)
                        cur = cur_modes[pix_idx]
                        yc_p, xc_p = cur[0], cur[1]
                        cc_p = cur[2:]

                        y_min = max(0, int(math.floor(yc_p - r_s)))
                        y_max = min(h, int(math.ceil(yc_p + r_s)) + 1)
                        x_min = max(0, int(math.floor(xc_p - r_s)))
                        x_max = min(w, int(math.ceil(xc_p + r_s)) + 1)

                        patch = features[y_min:y_max, x_min:x_max]
                        ds2_p = (patch[:, :, 0] - yc_p) ** 2 + (patch[:, :, 1] - xc_p) ** 2
                        dr2_p = np.sum((patch[:, :, 2:] - cc_p) ** 2, axis=2)
                        mask_p = (ds2_p <= r_s_sq) & (dr2_p <= r_r_sq)
                        if not np.any(mask_p):
                            active[pix_idx] = False
                            continue
                        if is_gaussian:
                            w_p = np.exp(-0.5 * (ds2_p[mask_p] / hs_sq + dr2_p[mask_p] / hr_sq))
                        else:
                            w_p = np.ones(int(np.count_nonzero(mask_p)), dtype=np.float64)
                        w_sum_p = float(w_p.sum())
                        if w_sum_p <= 0.0:
                            active[pix_idx] = False
                            continue
                        new_cur = (w_p[:, None] * patch[mask_p]).sum(axis=0) / w_sum_p
                        shift_sq_p = float(np.sum((new_cur - cur) ** 2))
                        cur_modes[pix_idx] = new_cur
                        if shift_sq_p < tol_sq:
                            active[pix_idx] = False
                    continue

                for start in range(0, n_active, batch_size):
                    _check_cancelled(cancel_event)
                    batch_idx = active_idx[start:start + batch_size]
                    batch = cur_modes[batch_idx]
                    yc = batch[:, 0]
                    xc = batch[:, 1]
                    cy_int = np.rint(yc).astype(np.int32)
                    cx_int = np.rint(xc).astype(np.int32)

                    ny_raw = cy_int[:, None] + offset_y[None, :]
                    nx_raw = cx_int[:, None] + offset_x[None, :]
                    in_bounds = (ny_raw >= 0) & (ny_raw < h) & (nx_raw >= 0) & (nx_raw < w)
                    ny = np.clip(ny_raw, 0, h - 1)
                    nx = np.clip(nx_raw, 0, w - 1)
                    ds2 = (ny_raw - yc[:, None]) ** 2 + (nx_raw - xc[:, None]) ** 2
                    neighbors = [channel[ny, nx] for channel in color_channels]
                    dr2 = np.zeros_like(ds2)
                    for c in range(channels):
                        color_diff = neighbors[c] - batch[:, 2 + c, None]
                        dr2 += color_diff * color_diff

                    valid = in_bounds & (ds2 <= r_s_sq) & (dr2 <= r_r_sq)
                    if is_gaussian:
                        weights = np.zeros_like(ds2)
                        if np.any(valid):
                            weights[valid] = np.exp(
                                -0.5 * (ds2[valid] / hs_sq + dr2[valid] / hr_sq)
                            )
                    else:
                        weights = valid.astype(np.float64)

                    weight_sum = weights.sum(axis=1)
                    has_weights = weight_sum > 0.0
                    safe_sum = np.where(has_weights, weight_sum, 1.0)
                    cols = [
                        (weights * ny).sum(axis=1) / safe_sum,
                        (weights * nx).sum(axis=1) / safe_sum,
                    ]
                    for c in range(channels):
                        cols.append((weights * neighbors[c]).sum(axis=1) / safe_sum)
                    new_batch = np.column_stack(cols)
                    new_batch = np.where(has_weights[:, None], new_batch, batch)

                    shift_sq = np.sum((new_batch - batch) ** 2, axis=1)
                    cur_modes[batch_idx] = new_batch
                    converged = (~has_weights) | (shift_sq < tol_sq)
                    active[batch_idx[converged]] = False
        else:
            # Large bandwidth relative to image size: vectorized all-pairs chunking
            batch_size = max(16, min(1024, 1_500_000 // max(n_pixels, 1)))
            all_y = flat_feats[:, 0]
            all_x = flat_feats[:, 1]
            all_c = flat_feats[:, 2:]

            for it in range(1, max_iter + 1):
                _check_cancelled(cancel_event)
                active_idx = np.flatnonzero(active)
                if active_idx.size == 0:
                    break
                flat_iters[active_idx] = it

                for start in range(0, active_idx.size, batch_size):
                    _check_cancelled(cancel_event)
                    b_idx = active_idx[start:start + batch_size]
                    batch = cur_modes[b_idx]
                    ds2 = (all_y[None, :] - batch[:, 0:1]) ** 2 + (all_x[None, :] - batch[:, 1:2]) ** 2
                    dr2 = np.sum((all_c[None, :, :] - batch[:, None, 2:]) ** 2, axis=2)
                    valid = (ds2 <= r_s_sq) & (dr2 <= r_r_sq)

                    if is_gaussian:
                        w_mat = np.zeros_like(ds2)
                        if np.any(valid):
                            w_mat[valid] = np.exp(
                                -0.5 * (ds2[valid] / hs_sq + dr2[valid] / hr_sq)
                            )
                    else:
                        w_mat = valid.astype(np.float64)

                    w_sum = w_mat.sum(axis=1)
                    has_w = w_sum > 0.0
                    safe_sum = np.where(has_w, w_sum, 1.0)
                    new_batch = (w_mat @ flat_feats) / safe_sum[:, None]
                    new_batch = np.where(has_w[:, None], new_batch, batch)

                    shift_sq = np.sum((new_batch - batch) ** 2, axis=1)
                    cur_modes[b_idx] = new_batch
                    converged = (~has_w) | (shift_sq < tol_sq)
                    active[b_idx[converged]] = False

        modes = cur_modes.reshape(h, w, dim)
        iters_used = flat_iters.reshape(h, w)

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return _finalize_result(
        modes,
        iters_used,
        channels=channels,
        use_spatial=use_spatial,
        spatial_bandwidth=hs,
        merge_threshold=merge_threshold,
        spatial_merge_bandwidth=spatial_merge_bandwidth,
        method_name=METHOD_OPTIMIZED,
        elapsed_ms=elapsed_ms,
        cancel_event=cancel_event,
    )


def mean_shift(
    image,
    spatial_bandwidth=4.0,
    color_bandwidth=20.0,
    tol=2.5,
    max_iter=10,
    merge_threshold=15.0,
    kernel=KERNEL_GAUSSIAN,
    use_spatial=True,
    method=METHOD_OPTIMIZED,
    kernel_support=None,
    spatial_merge_bandwidth=None,
    cancel_event=None,
):
    """Run Mean Shift segmentation using either the optimized or baseline engine."""
    if method == METHOD_OPTIMIZED:
        return mean_shift_optimized(
            image,
            spatial_bandwidth=spatial_bandwidth,
            color_bandwidth=color_bandwidth,
            tol=tol,
            max_iter=max_iter,
            merge_threshold=merge_threshold,
            kernel=kernel,
            use_spatial=use_spatial,
            kernel_support=kernel_support,
            spatial_merge_bandwidth=spatial_merge_bandwidth,
            cancel_event=cancel_event,
        )
    if method == METHOD_BASELINE:
        return mean_shift_baseline(
            image,
            spatial_bandwidth=spatial_bandwidth,
            color_bandwidth=color_bandwidth,
            tol=tol,
            max_iter=max_iter,
            merge_threshold=merge_threshold,
            kernel=kernel,
            use_spatial=use_spatial,
            kernel_support=kernel_support,
            spatial_merge_bandwidth=spatial_merge_bandwidth,
            cancel_event=cancel_event,
        )
    raise ValueError(f"Unknown method: {method}. Expected one of {METHODS}.")


def _labels_to_palette(labels, num_clusters):
    """Map cluster labels (0..K-1) to distinct RGB colors."""
    if num_clusters <= 0:
        return np.zeros((*labels.shape, 3), dtype=np.uint8)
    hues = np.linspace(0.0, 1.0, num_clusters, endpoint=False)
    palette = np.empty((num_clusters, 3), dtype=np.uint8)
    for i, hue in enumerate(hues):
        sector = int(hue * 6.0)
        f = hue * 6.0 - sector
        p = 0.1425
        q = 0.95 * (1.0 - 0.85 * f)
        t = 0.95 * (1.0 - 0.85 * (1.0 - f))
        v = 0.95
        rgb = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][sector % 6]
        palette[i] = np.rint(np.array(rgb) * 255.0).astype(np.uint8)
    return palette[labels]


def _render_boundary_overlay(image, labels):
    """Draw cluster boundaries in bright cyan over the original image."""
    if image.ndim == 2:
        base = np.repeat(np.rint(np.clip(image, 0, 255)).astype(np.uint8)[:, :, None], 3, axis=2)
    else:
        base = np.rint(np.clip(image, 0, 255)).astype(np.uint8).copy()

    h, w = labels.shape
    boundary = np.zeros((h, w), dtype=bool)
    boundary[:-1, :] |= labels[:-1, :] != labels[1:, :]
    boundary[1:, :] |= labels[1:, :] != labels[:-1, :]
    boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    boundary[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    base[boundary] = (0, 229, 255)
    return base


def render_segmentation(image, result, view=VIEW_MODE_COLORS):
    """Render a visualization-ready uint8 image for a Mean Shift result."""
    if view == VIEW_MODE_COLORS:
        return result["segmented"]
    if view == VIEW_CLUSTER_MAP:
        return _labels_to_palette(result["labels"], result["num_clusters"])
    if view == VIEW_BOUNDARY:
        return _render_boundary_overlay(image, result["labels"])
    raise ValueError(f"Unknown view mode: {view}")


def segment(
    image,
    spatial_bandwidth=4.0,
    color_bandwidth=20.0,
    tol=2.5,
    max_iter=10,
    merge_threshold=15.0,
    kernel=KERNEL_GAUSSIAN,
    use_spatial=True,
    method=METHOD_OPTIMIZED,
    view=VIEW_MODE_COLORS,
    kernel_support=None,
    spatial_merge_bandwidth=None,
    cancel_event=None,
):
    """Run Mean Shift segmentation and return (display_image, result_dict)."""
    result = mean_shift(
        image,
        spatial_bandwidth=spatial_bandwidth,
        color_bandwidth=color_bandwidth,
        tol=tol,
        max_iter=max_iter,
        merge_threshold=merge_threshold,
        kernel=kernel,
        use_spatial=use_spatial,
        method=method,
        kernel_support=kernel_support,
        spatial_merge_bandwidth=spatial_merge_bandwidth,
        cancel_event=cancel_event,
    )
    display = render_segmentation(image, result, view=view)
    return display, result
