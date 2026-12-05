"""Member 4 - Agglomerative (hierarchical) clustering from scratch (numpy only, grayscale and RGB images).

Single, complete and average (UPGMA) linkage are computed with the Lance-Williams update on a
dense pairwise distance matrix. Because that matrix is O(N^2) in memory, the image is first
reduced to at most `max_samples` block-averaged pixels (a regular grid of superpixels); every
original pixel then inherits the label of the block that contains it.
"""
import numpy as np

import kmeans
import mean_shift as ms

LINKAGE_SINGLE = "Single (min)"
LINKAGE_COMPLETE = "Complete (max)"
LINKAGE_AVERAGE = "Average (UPGMA)"
LINKAGES = (LINKAGE_AVERAGE, LINKAGE_COMPLETE, LINKAGE_SINGLE)

VIEW_CENTROID = "Cluster colors"
VIEW_CLUSTER_MAP = "Cluster map"
VIEW_BOUNDARY = "Boundary overlay"
VIEW_MODES = (VIEW_CENTROID, VIEW_CLUSTER_MAP, VIEW_BOUNDARY)

DEFAULT_MAX_SAMPLES = 1500
MAX_SAMPLES_LIMIT = 3000


def _block_downsample(image, max_samples):
    """Average the image over square blocks so that at most `max_samples` blocks remain.

    Returns (small, row_map, col_map, block) where `small` is a float64 (h, w[, C]) block-mean
    image and `row_map` / `col_map` give, for every original row / column, its block index.
    """
    height, width = image.shape[:2]
    block = 1
    while (-(-height // block)) * (-(-width // block)) > max_samples:
        block += 1

    row_map = np.arange(height) // block
    col_map = np.arange(width) // block
    if block == 1:
        return image.astype(np.float64), row_map, col_map, block

    row_starts = np.arange(0, height, block)
    col_starts = np.arange(0, width, block)
    sums = np.add.reduceat(image.astype(np.float64), row_starts, axis=0)
    sums = np.add.reduceat(sums, col_starts, axis=1)
    row_counts = np.diff(np.append(row_starts, height)).astype(np.float64)
    col_counts = np.diff(np.append(col_starts, width)).astype(np.float64)
    counts = np.outer(row_counts, col_counts)
    if image.ndim == 3:
        counts = counts[:, :, None]
    return sums / counts, row_map, col_map, block


def _pairwise_distances(features):
    """Dense (N, N) Euclidean distance matrix with an infinite diagonal."""
    sq_norms = np.einsum("ij,ij->i", features, features)
    dist = features @ features.T
    dist *= -2.0
    dist += sq_norms[:, None]
    dist += sq_norms[None, :]
    np.maximum(dist, 0.0, out=dist)
    np.sqrt(dist, out=dist)
    np.fill_diagonal(dist, np.inf)
    return dist


def agglomerative_cluster(features, n_clusters, linkage=LINKAGE_AVERAGE):
    """Cluster (N, D) feature vectors bottom-up until `n_clusters` clusters remain.

    Uses the Lance-Williams recurrence on a distance matrix plus a cached nearest-neighbour per
    row, so each merge costs O(N) on average instead of re-scanning the whole matrix.

    Returns (labels, merge_distances): labels is an (N,) int32 array in 0..n_clusters-1 and
    merge_distances holds the linkage distance of every merge performed, in merge order.
    """
    if linkage not in LINKAGES:
        raise ValueError(f"Unknown linkage: {linkage}. Expected one of {LINKAGES}.")
    n_samples = features.shape[0]
    if n_clusters < 1:
        raise ValueError("n_clusters must be at least 1")
    if n_clusters > n_samples:
        raise ValueError(
            f"n_clusters ({n_clusters}) cannot exceed the number of clustered samples ({n_samples})"
        )

    dist = _pairwise_distances(np.asarray(features, dtype=np.float64))
    rows = np.arange(n_samples)
    sizes = np.ones(n_samples, dtype=np.float64)
    active = np.ones(n_samples, dtype=bool)
    owner = np.arange(n_samples)  # representative cluster index of every sample

    nn_idx = np.argmin(dist, axis=1)
    nn_dist = dist[rows, nn_idx]
    merge_distances = []

    for _ in range(n_samples - n_clusters):
        first = int(np.argmin(nn_dist))
        second = int(nn_idx[first])
        keep, drop = (first, second) if first < second else (second, first)
        merge_distances.append(float(nn_dist[first]))

        row_keep, row_drop = dist[keep], dist[drop]
        if linkage == LINKAGE_SINGLE:
            merged = np.minimum(row_keep, row_drop)
        elif linkage == LINKAGE_COMPLETE:
            merged = np.maximum(row_keep, row_drop)
        else:
            merged = (sizes[keep] * row_keep + sizes[drop] * row_drop) / (sizes[keep] + sizes[drop])
        merged[keep] = np.inf
        merged[drop] = np.inf

        dist[keep, :] = merged
        dist[:, keep] = merged
        dist[drop, :] = np.inf
        dist[:, drop] = np.inf

        sizes[keep] += sizes[drop]
        active[drop] = False
        owner[owner == drop] = keep
        nn_dist[drop] = np.inf

        # Rows whose cached nearest neighbour was merged away (and the merged row) are rescanned.
        stale = active & ((nn_idx == keep) | (nn_idx == drop))
        stale[keep] = True
        stale_rows = np.flatnonzero(stale)
        sub = dist[stale_rows]
        best = np.argmin(sub, axis=1)
        nn_idx[stale_rows] = best
        nn_dist[stale_rows] = sub[np.arange(stale_rows.size), best]

        # Any other row may now be closest to the merged cluster.
        closer = active & ~stale & (dist[:, keep] < nn_dist)
        nn_idx[closer] = keep
        nn_dist[closer] = dist[closer, keep]

    _, labels = np.unique(owner, return_inverse=True)
    return labels.astype(np.int32), np.array(merge_distances, dtype=np.float64)


def agglomerative(image, n_clusters=4, linkage=LINKAGE_AVERAGE, spatial_weight=0.0,
                  max_samples=DEFAULT_MAX_SAMPLES):
    """Run agglomerative clustering on a grayscale (H, W) or RGB (H, W, 3) image.

    Returns a dict with:
        labels          : (H, W) int32 cluster index per pixel
        centroids       : (K, C) float64 mean gray / RGB of every cluster over the full image
        segmented       : uint8 image with each pixel replaced by its cluster color / gray
        n_clusters      : number of clusters produced
        linkage         : linkage method used
        n_samples       : number of block-averaged samples that were actually clustered
        block_size      : side (in pixels) of the square blocks used for downsampling
        merge_distances : linkage distance of every merge, in order
    """
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {image.shape}")
    if max_samples < 2:
        raise ValueError("max_samples must be at least 2")
    height, width = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1

    small, row_map, col_map, block = _block_downsample(image, min(max_samples, MAX_SAMPLES_LIMIT))
    features, _ = kmeans._build_features(small, spatial_weight)
    block_labels, merge_distances = agglomerative_cluster(features, n_clusters, linkage)

    small_h, small_w = small.shape[:2]
    labels_2d = block_labels.reshape(small_h, small_w)[row_map][:, col_map]

    flat_labels = labels_2d.ravel()
    k = int(block_labels.max()) + 1
    counts = np.maximum(np.bincount(flat_labels, minlength=k), 1)
    pixels = image.reshape(-1, channels).astype(np.float64)
    centroids = np.column_stack(
        [np.bincount(flat_labels, weights=pixels[:, c], minlength=k) / counts for c in range(channels)]
    )

    colors = np.rint(np.clip(centroids, 0.0, 255.0)).astype(np.uint8)
    segmented = colors[labels_2d]
    if channels == 1:
        segmented = segmented[:, :, 0]

    return {
        "labels": labels_2d,
        "centroids": centroids,
        "segmented": segmented,
        "n_clusters": k,
        "linkage": linkage,
        "n_samples": small_h * small_w,
        "block_size": block,
        "merge_distances": merge_distances,
    }


def render_segmentation(image, result, view=VIEW_CENTROID):
    """Render a visualization-ready uint8 image for an agglomerative result."""
    if view == VIEW_CENTROID:
        return result["segmented"]
    if view == VIEW_CLUSTER_MAP:
        return kmeans._labels_to_palette(result["labels"], result["n_clusters"])
    if view == VIEW_BOUNDARY:
        return ms._render_boundary_overlay(image, result["labels"])
    raise ValueError(f"Unknown view mode: {view}")


def segment(image, n_clusters=4, linkage=LINKAGE_AVERAGE, spatial_weight=0.0,
            max_samples=DEFAULT_MAX_SAMPLES, view=VIEW_CENTROID):
    """Run agglomerative clustering and return (display_image, info_dict)."""
    result = agglomerative(
        image,
        n_clusters=n_clusters,
        linkage=linkage,
        spatial_weight=spatial_weight,
        max_samples=max_samples,
    )
    display = render_segmentation(image, result, view=view)
    return display, result
