"""Region Growing image segmentation from scratch (NumPy only, grayscale and RGB)."""
from collections import deque
import math

import numpy as np

SEED_AUTO = "Auto (Histogram peaks)"
SEED_MANUAL = "Manual coordinates"
SEED_MODES = (SEED_AUTO, SEED_MANUAL)

CRIT_SEED_DIFF = "Seed intensity difference"
CRIT_MEAN_DIFF = "Region mean difference"
CRIT_MEAN_VAR = "Mean & variance (adaptive)"
CRIT_COLOR_RGB = "Color similarity (RGB)"
CRITERIA = (CRIT_SEED_DIFF, CRIT_MEAN_DIFF, CRIT_MEAN_VAR, CRIT_COLOR_RGB)

CONN_4 = 4
CONN_8 = 8
CONNECTIVITIES = (CONN_4, CONN_8)

VIEW_MEAN = "Region mean colors"
VIEW_LABELS = "Label map"
VIEW_OVERLAY = "Boundary overlay"
VIEW_MODES = (VIEW_MEAN, VIEW_LABELS, VIEW_OVERLAY)

_NEIGHBORS_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_NEIGHBORS_8 = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def _validate_image(image):
    """Validate and normalize input image to float64 (H, W) or (H, W, 3)."""
    if not isinstance(image, np.ndarray):
        image = np.asarray(image)
    if image.size == 0:
        raise ValueError("Input image is empty.")
    if image.ndim == 2:
        return image.astype(np.float64, copy=False)
    if image.ndim == 3:
        if image.shape[2] == 1:
            return image[:, :, 0].astype(np.float64, copy=False)
        if image.shape[2] == 3:
            return image.astype(np.float64, copy=False)
        raise ValueError(f"Expected 3-channel RGB image, got shape {image.shape}.")
    raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {image.shape}.")


def _smooth_1d(arr, sigma):
    """Smooth a 1D array with a Gaussian kernel from scratch."""
    if sigma <= 0:
        return arr.astype(np.float64, copy=True)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(arr.astype(np.float64), radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _local_variance_map(img_float):
    """Compute 3x3 local intensity/color variance per pixel for stable seed placement."""
    padded = np.pad(img_float, ((1, 1), (1, 1)) if img_float.ndim == 2 else ((1, 1), (1, 1), (0, 0)),
                    mode="edge")
    h, w = img_float.shape[:2]
    acc = np.zeros_like(img_float, dtype=np.float64)
    acc_sq = np.zeros_like(img_float, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            patch = padded[dy:dy + h, dx:dx + w]
            acc += patch
            acc_sq += patch * patch
    mean = acc / 9.0
    var = np.maximum(acc_sq / 9.0 - mean * mean, 0.0)
    if var.ndim == 3:
        return var.sum(axis=2)
    return var


def _pick_homogeneous_pixel(candidates, var_map, chosen_coords, min_spatial_distance):
    """Pick the lowest-variance candidate pixel, preferring spatial separation."""
    if candidates.shape[0] == 0:
        return None
    cand_vars = var_map[candidates[:, 0], candidates[:, 1]]
    order = np.argsort(cand_vars, kind="mergesort")
    if not chosen_coords or min_spatial_distance <= 0:
        idx = int(order[0])
        return int(candidates[idx, 0]), int(candidates[idx, 1])

    min_d2 = float(min_spatial_distance) ** 2
    chosen_arr = np.array(chosen_coords, dtype=np.float64)
    for idx in order:
        cy, cx = int(candidates[idx, 0]), int(candidates[idx, 1])
        dists_sq = (chosen_arr[:, 0] - cy) ** 2 + (chosen_arr[:, 1] - cx) ** 2
        if np.all(dists_sq >= min_d2):
            return cy, cx

    idx = int(order[0])
    return int(candidates[idx, 0]), int(candidates[idx, 1])


def select_histogram_seeds(
    image,
    num_seeds=4,
    min_peak_distance=20,
    smooth_sigma=2.0,
    min_spatial_distance=10,
):
    """Automatically select seed coordinates (y, x) from image histogram peaks.

    For grayscale images, finds well-separated peaks in the smoothed 256-bin
    intensity histogram. For RGB images, finds well-separated peaks in a
    quantized 16x16x16 color histogram. In both cases, picks representative
    pixels with minimal local 3x3 variance so seeds land inside homogeneous regions.
    """
    if num_seeds < 1:
        raise ValueError("num_seeds must be at least 1.")
    if min_peak_distance < 0:
        raise ValueError("min_peak_distance must be non-negative.")
    if smooth_sigma < 0:
        raise ValueError("smooth_sigma must be non-negative.")

    img = _validate_image(image)
    var_map = _local_variance_map(img)
    chosen_coords = []

    if img.ndim == 2:
        quantized = np.rint(np.clip(img, 0.0, 255.0)).astype(np.uint8)
        hist = np.bincount(quantized.ravel(), minlength=256).astype(np.float64)
        smoothed = _smooth_1d(hist, smooth_sigma)

        # Find local maxima (including plateau centers and boundaries)
        peaks = []
        for i in range(256):
            if smoothed[i] <= 0.0:
                continue
            left_ok = (i == 0) or (smoothed[i] >= smoothed[i - 1])
            right_ok = (i == 255) or (smoothed[i] >= smoothed[i + 1])
            strict = (i == 0 or smoothed[i] > smoothed[i - 1]) or (i == 255 or smoothed[i] > smoothed[i + 1])
            if left_ok and right_ok and strict:
                peaks.append(i)
        if not peaks:
            peaks = [int(np.argmax(hist))]

        peaks.sort(key=lambda idx: smoothed[idx], reverse=True)
        selected_levels = []
        for level in peaks:
            if all(abs(level - prev) >= min_peak_distance for prev in selected_levels):
                selected_levels.append(level)
                if len(selected_levels) >= num_seeds:
                    break

        if not selected_levels:
            selected_levels = [int(np.argmax(hist))]

        for level in selected_levels:
            diff = np.abs(img - float(level))
            min_diff = float(diff.min())
            tol = max(min_diff, 1.5)
            ys, xs = np.where(diff <= tol)
            if ys.size == 0:
                ys, xs = np.where(diff == min_diff)
            coords = np.column_stack((ys, xs))
            picked = _pick_homogeneous_pixel(coords, var_map, chosen_coords, min_spatial_distance)
            if picked is not None and picked not in chosen_coords:
                chosen_coords.append(picked)
    else:
        bins = 16
        bin_size = 256.0 / bins
        q = np.clip((img / bin_size).astype(np.int32), 0, bins - 1)
        flat_idx = (q[:, :, 0] * (bins * bins) + q[:, :, 1] * bins + q[:, :, 2]).ravel()
        hist3d = np.bincount(flat_idx, minlength=bins ** 3).reshape(bins, bins, bins).astype(np.float64)

        if smooth_sigma > 0:
            # Separable light 3D smoothing so adjacent quantization bins merge smoothly
            pad = np.pad(hist3d, 1, mode="edge")
            smoothed = (
                0.5 * hist3d
                + (1.0 / 12.0) * (
                    pad[0:bins, 1:bins + 1, 1:bins + 1] + pad[2:bins + 2, 1:bins + 1, 1:bins + 1]
                    + pad[1:bins + 1, 0:bins, 1:bins + 1] + pad[1:bins + 1, 2:bins + 2, 1:bins + 1]
                    + pad[1:bins + 1, 1:bins + 1, 0:bins] + pad[1:bins + 1, 1:bins + 1, 2:bins + 2]
                )
            )
        else:
            smoothed = hist3d

        # Find 26-neighbor local maxima on populated bins
        peaks = []
        nonzero = np.argwhere(hist3d > 0)
        for br, bg, bb in nonzero:
            val = smoothed[br, bg, bb]
            r0, r1 = max(0, br - 1), min(bins, br + 2)
            g0, g1 = max(0, bg - 1), min(bins, bg + 2)
            b0, b1 = max(0, bb - 1), min(bins, bb + 2)
            patch = smoothed[r0:r1, g0:g1, b0:b1]
            if val >= patch.max():
                peaks.append((val, (int(br), int(bg), int(bb))))

        if not peaks:
            best = np.unravel_index(int(np.argmax(hist3d)), hist3d.shape)
            peaks = [(float(hist3d[best]), (int(best[0]), int(best[1]), int(best[2])))]

        peaks.sort(key=lambda item: item[0], reverse=True)
        selected_colors = []
        selected_bins = []
        min_color_d2 = float(min_peak_distance) ** 2

        for _, b_tuple in peaks:
            center = np.array(
                [(b_tuple[0] + 0.5) * bin_size, (b_tuple[1] + 0.5) * bin_size, (b_tuple[2] + 0.5) * bin_size],
                dtype=np.float64,
            )
            if all(float(np.sum((center - prev) ** 2)) >= min_color_d2 for prev in selected_colors):
                selected_colors.append(center)
                selected_bins.append(b_tuple)
                if len(selected_bins) >= num_seeds:
                    break

        for b_tuple in selected_bins:
            mask = (q[:, :, 0] == b_tuple[0]) & (q[:, :, 1] == b_tuple[1]) & (q[:, :, 2] == b_tuple[2])
            ys, xs = np.where(mask)
            if ys.size == 0:
                center = np.array([(b_tuple[c] + 0.5) * bin_size for c in range(3)], dtype=np.float64)
                d2 = np.sum((img - center) ** 2, axis=2)
                min_y, min_x = np.unravel_index(int(np.argmin(d2)), d2.shape)
                ys, xs = np.array([min_y]), np.array([min_x])
            coords = np.column_stack((ys, xs))
            picked = _pick_homogeneous_pixel(coords, var_map, chosen_coords, min_spatial_distance)
            if picked is not None and picked not in chosen_coords:
                chosen_coords.append(picked)

    if not chosen_coords:
        chosen_coords.append((img.shape[0] // 2, img.shape[1] // 2))
    return chosen_coords


def _parse_and_validate_seeds(seeds, height, width):
    """Normalize single or multiple (y, x) seed coordinates and check bounds."""
    if isinstance(seeds, (tuple, list)) and len(seeds) == 2 and isinstance(seeds[0], (int, np.integer)):
        raw_list = [seeds]
    elif isinstance(seeds, np.ndarray) and seeds.ndim == 1 and seeds.shape[0] == 2:
        raw_list = [tuple(seeds.tolist())]
    else:
        raw_list = list(seeds)

    if len(raw_list) == 0:
        raise ValueError("At least one seed point must be provided.")

    cleaned = []
    seen = set()
    for item in raw_list:
        if len(item) != 2:
            raise ValueError(f"Each seed must be a (y, x) pair, got {item}.")
        y, x = int(item[0]), int(item[1])
        if not (0 <= y < height and 0 <= x < width):
            raise ValueError(f"Seed ({y}, {x}) is out of bounds for image size ({height}, {width}).")
        if (y, x) not in seen:
            seen.add((y, x))
            cleaned.append((y, x))
    return cleaned


def _labels_to_palette(labels, num_regions):
    """Map region labels (0 = unassigned, 1..K = regions) to a distinct RGB image."""
    h, w = labels.shape
    out = np.full((h, w, 3), (18, 20, 26), dtype=np.uint8)
    if num_regions <= 0:
        return out

    hues = np.linspace(0.0, 1.0, num_regions, endpoint=False)
    palette = np.empty((num_regions + 1, 3), dtype=np.uint8)
    palette[0] = (18, 20, 26)
    for i, hue in enumerate(hues, start=1):
        sector = int(hue * 6.0)
        f = hue * 6.0 - sector
        p = 0.1425
        q = 0.95 * (1.0 - 0.85 * f)
        t = 0.95 * (1.0 - 0.85 * (1.0 - f))
        v = 0.95
        rgb = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][sector % 6]
        palette[i] = np.rint(np.array(rgb) * 255.0).astype(np.uint8)

    return palette[labels]


def _render_overlay(image, labels, seeds):
    """Draw region boundaries and seed markers over the original image."""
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
    boundary &= labels > 0

    base[boundary] = (0, 229, 255)

    for sy, sx in seeds:
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                ny, nx = sy + dy, sx + dx
                if 0 <= ny < h and 0 <= nx < w:
                    if abs(dy) <= 1 and abs(dx) <= 1:
                        base[ny, nx] = (255, 68, 68)
                    elif abs(dy) == 2 or abs(dx) == 2:
                        if dy == 0 or dx == 0:
                            base[ny, nx] = (255, 255, 255)
    return base


def region_growing(
    image,
    seeds=None,
    threshold=20.0,
    connectivity=CONN_4,
    criterion=CRIT_MEAN_DIFF,
    max_iter=5000,
    num_seeds=4,
    min_peak_distance=20,
    smooth_sigma=2.0,
    std_factor=2.0,
    min_var_samples=5,
):
    """Segment a grayscale or RGB image via iterative Region Growing from scratch.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale (H, W) or 3D RGB (H, W, 3) array.
    seeds : list[tuple[int, int]] | tuple[int, int] | None
        Manual (y, x) seed coordinates. If None, seeds are selected automatically
        from histogram peaks.
    threshold : float
        Similarity threshold (>= 0).
    connectivity : int
        4 or 8 neighborhood connectivity.
    criterion : str
        One of CRITERIA.
    max_iter : int
        Maximum number of BFS expansion waves (>= 1).
    num_seeds : int
        Number of seeds to select when `seeds` is None.
    min_peak_distance : int | float
        Minimum intensity/color distance between auto-selected histogram peaks.
    smooth_sigma : float
        Gaussian smoothing sigma for 1D histogram peak detection.
    std_factor : float
        Standard-deviation multiplier for `CRIT_MEAN_VAR`.
    min_var_samples : int
        Minimum region pixel count before variance adaptation engages.

    Returns
    -------
    dict with keys:
        labels, segmented, seeds, num_regions, region_means, region_sizes,
        assigned_pixels, unassigned_pixels, iterations, stopped_by_max_iter
    """
    img = _validate_image(image)
    height, width = img.shape[:2]
    is_rgb = img.ndim == 3

    if threshold < 0:
        raise ValueError("threshold must be non-negative.")
    if connectivity not in CONNECTIVITIES:
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}.")
    if criterion not in CRITERIA:
        raise ValueError(f"Unknown criterion: {criterion}. Expected one of {CRITERIA}.")
    if criterion == CRIT_COLOR_RGB and not is_rgb:
        raise ValueError("Color similarity criterion requires an RGB image (H, W, 3).")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    if seeds is None:
        seed_list = select_histogram_seeds(
            img,
            num_seeds=num_seeds,
            min_peak_distance=min_peak_distance,
            smooth_sigma=smooth_sigma,
        )
    else:
        seed_list = _parse_and_validate_seeds(seeds, height, width)

    offsets = _NEIGHBORS_4 if connectivity == CONN_4 else _NEIGHBORS_8
    labels_list = [[0] * width for _ in range(height)]
    img_data = img.tolist()

    num_regions = len(seed_list)
    queue = deque()

    # Per-region state indexed by 1..num_regions
    # Store as mutable lists for fast tight-loop updates
    seed_vals = [None] * (num_regions + 1)
    counts = [0] * (num_regions + 1)
    means = [None] * (num_regions + 1)
    m2s = [0.0] * (num_regions + 1)

    for reg_id, (sy, sx) in enumerate(seed_list, start=1):
        val = img_data[sy][sx]
        labels_list[sy][sx] = reg_id
        if is_rgb:
            seed_vals[reg_id] = (val[0], val[1], val[2])
            means[reg_id] = [val[0], val[1], val[2]]
        else:
            seed_vals[reg_id] = val
            means[reg_id] = val
        counts[reg_id] = 1
        m2s[reg_id] = 0.0
        queue.append((sy, sx, reg_id))

    thresh = float(threshold)
    thresh_sq = thresh * thresh
    iterations = 0
    stopped_by_max_iter = False

    while queue:
        if iterations >= max_iter:
            stopped_by_max_iter = True
            break
        iterations += 1
        wave_size = len(queue)

        for _ in range(wave_size):
            cy, cx, reg_id = queue.popleft()
            for dy, dx in offsets:
                ny = cy + dy
                nx = cx + dx
                if not (0 <= ny < height and 0 <= nx < width):
                    continue
                if labels_list[ny][nx] != 0:
                    continue

                pix = img_data[ny][nx]
                cnt = counts[reg_id]
                mu = means[reg_id]

                if is_rgb:
                    pr, pg, pb = pix[0], pix[1], pix[2]
                    if criterion == CRIT_SEED_DIFF:
                        sv = seed_vals[reg_id]
                        dr = pr - sv[0]
                        dg = pg - sv[1]
                        db = pb - sv[2]
                        accept = (dr * dr + dg * dg + db * db) <= thresh_sq
                    elif criterion == CRIT_MEAN_DIFF:
                        dr = pr - mu[0]
                        dg = pg - mu[1]
                        db = pb - mu[2]
                        accept = (dr * dr + dg * dg + db * db) <= thresh_sq
                    elif criterion == CRIT_MEAN_VAR:
                        dr = pr - mu[0]
                        dg = pg - mu[1]
                        db = pb - mu[2]
                        dist = math.sqrt(dr * dr + dg * dg + db * db)
                        if cnt < min_var_samples:
                            accept = dist <= thresh
                        else:
                            sigma = math.sqrt(max(m2s[reg_id] / cnt, 0.0))
                            bound = min(thresh * 2.0, thresh * 0.6 + std_factor * sigma)
                            accept = dist <= bound
                    else:  # CRIT_COLOR_RGB (Redmean perceptual RGB distance scaled to Euclidean range)
                        mr, mg, mb = mu[0], mu[1], mu[2]
                        r_mean = 0.5 * (pr + mr)
                        dr = pr - mr
                        dg = pg - mg
                        db = pb - mb
                        dist_sq = (
                            (2.0 + r_mean / 256.0) * dr * dr
                            + 4.0 * dg * dg
                            + (2.0 + (255.0 - r_mean) / 256.0) * db * db
                        ) / 3.0
                        accept = dist_sq <= thresh_sq

                    if accept:
                        labels_list[ny][nx] = reg_id
                        new_cnt = cnt + 1
                        counts[reg_id] = new_cnt
                        dr1 = pr - mu[0]
                        dg1 = pg - mu[1]
                        db1 = pb - mu[2]
                        mu[0] += dr1 / new_cnt
                        mu[1] += dg1 / new_cnt
                        mu[2] += db1 / new_cnt
                        m2s[reg_id] += dr1 * (pr - mu[0]) + dg1 * (pg - mu[1]) + db1 * (pb - mu[2])
                        queue.append((ny, nx, reg_id))
                else:
                    if criterion == CRIT_SEED_DIFF:
                        accept = abs(pix - seed_vals[reg_id]) <= thresh
                    elif criterion == CRIT_MEAN_DIFF:
                        accept = abs(pix - mu) <= thresh
                    else:  # CRIT_MEAN_VAR
                        dist = abs(pix - mu)
                        if cnt < min_var_samples:
                            accept = dist <= thresh
                        else:
                            sigma = math.sqrt(max(m2s[reg_id] / cnt, 0.0))
                            bound = min(thresh * 2.0, thresh * 0.6 + std_factor * sigma)
                            accept = dist <= bound

                    if accept:
                        labels_list[ny][nx] = reg_id
                        new_cnt = cnt + 1
                        counts[reg_id] = new_cnt
                        d1 = pix - mu
                        new_mu = mu + d1 / new_cnt
                        means[reg_id] = new_mu
                        m2s[reg_id] += d1 * (pix - new_mu)
                        queue.append((ny, nx, reg_id))

    labels = np.array(labels_list, dtype=np.int32)
    region_means = {}
    region_sizes = {}

    if is_rgb:
        palette = np.zeros((num_regions + 1, 3), dtype=np.uint8)
        for reg_id in range(1, num_regions + 1):
            m = np.array(means[reg_id], dtype=np.float64)
            region_means[reg_id] = m
            region_sizes[reg_id] = counts[reg_id]
            palette[reg_id] = np.rint(np.clip(m, 0.0, 255.0)).astype(np.uint8)
        segmented = palette[labels]
    else:
        palette = np.zeros(num_regions + 1, dtype=np.uint8)
        for reg_id in range(1, num_regions + 1):
            m = float(means[reg_id])
            region_means[reg_id] = m
            region_sizes[reg_id] = counts[reg_id]
            palette[reg_id] = np.uint8(round(min(max(m, 0.0), 255.0)))
        segmented = palette[labels]

    assigned_pixels = int(sum(counts[1:]))
    total_pixels = height * width
    return {
        "labels": labels,
        "segmented": segmented,
        "seeds": seed_list,
        "num_regions": num_regions,
        "region_means": region_means,
        "region_sizes": region_sizes,
        "assigned_pixels": assigned_pixels,
        "unassigned_pixels": total_pixels - assigned_pixels,
        "iterations": iterations,
        "stopped_by_max_iter": stopped_by_max_iter,
    }


def render_segmentation(image, result, view=VIEW_MEAN):
    """Render a visualization-ready uint8 image for a Region Growing result."""
    if view == VIEW_MEAN:
        return result["segmented"]
    if view == VIEW_LABELS:
        return _labels_to_palette(result["labels"], result["num_regions"])
    if view == VIEW_OVERLAY:
        return _render_overlay(image, result["labels"], result["seeds"])
    raise ValueError(f"Unknown view mode: {view}")


def segment(
    image,
    seeds=None,
    threshold=20.0,
    connectivity=CONN_4,
    criterion=CRIT_MEAN_DIFF,
    max_iter=5000,
    num_seeds=4,
    min_peak_distance=20,
    smooth_sigma=2.0,
    std_factor=2.0,
    view=VIEW_MEAN,
):
    """Run Region Growing and return (display_image, result_dict)."""
    result = region_growing(
        image,
        seeds=seeds,
        threshold=threshold,
        connectivity=connectivity,
        criterion=criterion,
        max_iter=max_iter,
        num_seeds=num_seeds,
        min_peak_distance=min_peak_distance,
        smooth_sigma=smooth_sigma,
        std_factor=std_factor,
    )
    display = render_segmentation(image, result, view=view)
    return display, result
