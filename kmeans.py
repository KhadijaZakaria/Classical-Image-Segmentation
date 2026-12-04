"""Member 2 - K-means clustering from scratch (numpy only, grayscale and RGB images)."""
import numpy as np

KMEANS_PP = "K-means++"
RANDOM = "Random"
INIT_METHODS = (KMEANS_PP, RANDOM)

VIEW_CENTROID = "Centroid colors"
VIEW_CLUSTER_MAP = "Cluster map"
VIEW_MODES = (VIEW_CENTROID, VIEW_CLUSTER_MAP)


def _build_features(image, spatial_weight):
    """Flatten image pixels into (N, D) float64 feature vectors.

    Features are [gray] or [R, G, B]. When spatial_weight > 0, normalized (y, x)
    coordinates scaled to [0, 255] * spatial_weight are appended.
    """
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {image.shape}")

    channels = image.shape[2] if image.ndim == 3 else 1
    features = image.reshape(-1, channels).astype(np.float64)

    if spatial_weight > 0:
        height, width = image.shape[:2]
        scale = 255.0 / max(height - 1, width - 1, 1)
        yy, xx = np.meshgrid(
            np.arange(height, dtype=np.float64) * scale,
            np.arange(width, dtype=np.float64) * scale,
            indexing="ij",
        )
        coords = np.column_stack((yy.ravel(), xx.ravel())) * float(spatial_weight)
        features = np.hstack((features, coords))

    return features, channels


def _init_centroids(features, k, init_method, rng):
    """Pick initial K centroids using Random sampling or K-means++."""
    n_samples = features.shape[0]
    if init_method == RANDOM:
        indices = rng.choice(n_samples, size=k, replace=False)
        return features[indices].copy()

    if init_method != KMEANS_PP:
        raise ValueError(f"Unknown initialization method: {init_method}")

    first = int(rng.integers(n_samples))
    centroids = [features[first].copy()]
    min_dist_sq = np.sum((features - centroids[0]) ** 2, axis=1)

    for _ in range(1, k):
        total = min_dist_sq.sum()
        if total <= 0:
            next_idx = int(rng.integers(n_samples))
        else:
            probs = min_dist_sq / total
            next_idx = int(rng.choice(n_samples, p=probs))
        centroid = features[next_idx].copy()
        centroids.append(centroid)
        dist_sq = np.sum((features - centroid) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)

    return np.array(centroids, dtype=np.float64)


def _assign_clusters(features, centroids, chunk_size=65536):
    """Assign each pixel to its nearest centroid using squared Euclidean distance."""
    n_samples = features.shape[0]
    labels = np.empty(n_samples, dtype=np.int32)
    min_dists_sq = np.empty(n_samples, dtype=np.float64)

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        diff = features[start:end, None, :] - centroids[None, :, :]
        dists_sq = np.sum(diff ** 2, axis=2)
        chunk_labels = np.argmin(dists_sq, axis=1)
        labels[start:end] = chunk_labels
        min_dists_sq[start:end] = dists_sq[np.arange(end - start), chunk_labels]

    return labels, min_dists_sq


def _labels_to_palette(labels, k):
    """Map integer labels (H, W) to distinct RGB colors for visual inspection."""
    hues = np.linspace(0.0, 1.0, k, endpoint=False)
    palette = np.empty((k, 3), dtype=np.uint8)
    for i, hue in enumerate(hues):
        # Simple HSV (S=0.85, V=0.95) -> RGB conversion without extra dependencies
        sector = int(hue * 6.0)
        f = hue * 6.0 - sector
        p, q, t = 0.1425, 0.95 * (1.0 - 0.85 * f), 0.95 * (1.0 - 0.85 * (1.0 - f))
        v = 0.95
        rgb = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][sector % 6]
        palette[i] = np.rint(np.array(rgb) * 255.0).astype(np.uint8)
    return palette[labels]


def kmeans(image, k=4, init=KMEANS_PP, max_iter=50, tol=0.5, spatial_weight=0.0, seed=42):
    """Run K-means clustering on a grayscale (H, W) or RGB (H, W, 3) image.

    Returns a dict with:
        labels      : (H, W) int32 cluster index per pixel
        centroids   : (K, D) float64 final centroids
        segmented   : uint8 image with each pixel replaced by its centroid color/gray
        iterations  : number of iterations executed
        converged   : whether centroid shift fell below `tol`
        inertia     : final sum of squared distances (SSE)
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    height, width = image.shape[:2]
    if k > height * width:
        raise ValueError("k cannot exceed the number of pixels in the image")

    features, channels = _build_features(image, spatial_weight)
    rng = np.random.default_rng(seed)
    centroids = _init_centroids(features, k, init, rng)

    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        labels, min_dists_sq = _assign_clusters(features, centroids)

        new_centroids = np.empty_like(centroids)
        for cluster_id in range(k):
            mask = labels == cluster_id
            if np.any(mask):
                new_centroids[cluster_id] = features[mask].mean(axis=0)
            else:
                # Re-seed an empty cluster to the worst-represented pixel
                farthest = int(np.argmax(min_dists_sq))
                new_centroids[cluster_id] = features[farthest]
                min_dists_sq[farthest] = -1.0

        shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
        centroids = new_centroids
        if shift < tol:
            converged = True
            break

    labels, min_dists_sq = _assign_clusters(features, centroids)
    labels_2d = labels.reshape(height, width)

    color_centers = np.rint(np.clip(centroids[:, :channels], 0.0, 255.0)).astype(np.uint8)
    segmented = color_centers[labels_2d]
    if channels == 1:
        segmented = segmented[:, :, 0]

    return {
        "labels": labels_2d,
        "centroids": centroids,
        "segmented": segmented,
        "iterations": iterations,
        "converged": converged,
        "inertia": float(min_dists_sq.sum()),
    }


def segment(image, k=4, init=KMEANS_PP, max_iter=50, tol=0.5,
            spatial_weight=0.0, seed=42, view=VIEW_CENTROID):
    """Run K-means and return (display_image, info_dict)."""
    result = kmeans(
        image,
        k=k,
        init=init,
        max_iter=max_iter,
        tol=tol,
        spatial_weight=spatial_weight,
        seed=seed,
    )
    if view == VIEW_CLUSTER_MAP:
        display = _labels_to_palette(result["labels"], k)
    else:
        display = result["segmented"]
    return display, result
