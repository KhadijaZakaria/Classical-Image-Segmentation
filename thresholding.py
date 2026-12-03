"""Member 1 - Thresholding (numpy only, grayscale uint8 images).

Terminology
-----------
cuts   : ascending intensity values that split the histogram into classes.
         A pixel belongs to class i when cuts[i-1] <= pixel < cuts[i].
labels : image holding the class index (0 .. classes-1) of every pixel.
"""
import numpy as np

# Method names (also used by the GUI)
OPTIMAL = "Optimal (iterative)"
OTSU = "Otsu"
SPECTRAL = "Spectral (multilevel)"
METHODS = (OPTIMAL, OTSU, SPECTRAL)

INTENSITY_LEVELS = 256
MAX_ITERATIONS = 100
TOLERANCE = 0.5


def optimal_cuts(gray):
    """Optimal (iterative) thresholding with a single cut.

    Start from the corner pixels as 'background' and everything else as
    'object', then repeat: threshold = (mean_low + mean_high) / 2
    until the threshold stops moving.
    """
    pixels = gray.astype(float).ravel()
    corners = np.array([gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1]], dtype=float)

    background_mean = corners.mean()
    object_mean = (pixels.sum() - corners.sum()) / max(pixels.size - 4, 1)
    threshold = (background_mean + object_mean) / 2

    for _ in range(MAX_ITERATIONS):
        low, high = pixels[pixels < threshold], pixels[pixels >= threshold]
        if low.size == 0 or high.size == 0:      # flat region: nothing to split
            break
        new_threshold = (low.mean() + high.mean()) / 2
        converged = abs(new_threshold - threshold) < TOLERANCE
        threshold = new_threshold
        if converged:
            break
    return np.array([threshold])


def multilevel_otsu_cuts(gray, classes):
    """Find the (classes - 1) cuts that maximise the between-class variance.

    Dynamic programming over the histogram:
    every class [i, j) contributes gain(i, j) = (sum of p*level)^2 / (sum of p),
    and we look for the partition of [0, 256) with the largest total gain.
    With classes=2 this is plain Otsu; with classes>2 it is spectral
    (multilevel) thresholding.
    """
    histogram = np.bincount(gray.ravel(), minlength=INTENSITY_LEVELS)
    prob = histogram / histogram.sum()

    # cum_*[j] = sum over intensity levels < j
    cum_prob = np.concatenate(([0.0], np.cumsum(prob)))
    cum_mean = np.concatenate(([0.0], np.cumsum(prob * np.arange(INTENSITY_LEVELS))))

    weight = cum_prob[None, :] - cum_prob[:, None]     # weight[i, j] for class [i, j)
    mass = cum_mean[None, :] - cum_mean[:, None]
    gain = np.divide(mass ** 2, weight, out=np.zeros_like(weight), where=weight > 0)
    gain[np.tril_indices(INTENSITY_LEVELS + 1)] = -np.inf   # class needs i < j

    best = gain[0].copy()            # best[j]: one class covering [0, j)
    starts = []                      # starts[k][j]: where the last class begins
    for _ in range(classes - 1):
        candidate = best[:, None] + gain
        starts.append(candidate.argmax(axis=0))
        best = candidate.max(axis=0)

    cuts, end = [], INTENSITY_LEVELS
    for start in reversed(starts):   # backtrack from the last class
        end = start[end]
        cuts.append(end)
    return np.array(cuts[::-1])


def find_cuts(gray, method, classes):
    if method == OPTIMAL:
        return optimal_cuts(gray)
    return multilevel_otsu_cuts(gray, classes)


def class_count(method, classes):
    """Optimal and Otsu always produce 2 classes; only Spectral is multilevel."""
    return classes if method == SPECTRAL else 2


def global_threshold(gray, method, classes):
    """One set of cuts computed from the whole image -> label image."""
    cuts = find_cuts(gray, method, class_count(method, classes))
    return np.digitize(gray, cuts).astype(np.uint8)


def _stretch(values, size, step, axis):
    """Linearly interpolate `values` along `axis` back to `size` samples (1 sample per `step`)."""
    last = values.shape[axis] - 1
    position = np.minimum(np.arange(size) / step, last)
    low = position.astype(int)
    high = np.minimum(low + 1, last)
    fraction = (position - low).reshape([-1 if a == axis else 1 for a in range(values.ndim)])
    return np.take(values, low, axis) * (1 - fraction) + np.take(values, high, axis) * fraction


def local_threshold(gray, method, classes, window_size, step):
    """Sliding-window thresholding.

    A window centred every `step` pixels gets its own cuts. The cuts are then
    interpolated to every pixel, so each pixel is compared with the cuts of the
    windows around it. step=1 is the exact per-pixel sliding window; a larger
    step is faster and gives almost the same result.
    """
    height, width = gray.shape
    half = window_size // 2
    centers_y = range(0, height, step)
    centers_x = range(0, width, step)
    levels = class_count(method, classes)

    cut_map = np.zeros((len(centers_y), len(centers_x), levels - 1))
    for i, y in enumerate(centers_y):
        for j, x in enumerate(centers_x):
            window = gray[max(y - half, 0):y + half + 1, max(x - half, 0):x + half + 1]
            cut_map[i, j] = find_cuts(window, method, levels)

    cut_map = _stretch(_stretch(cut_map, height, step, axis=0), width, step, axis=1)
    return (gray[:, :, None] >= cut_map).sum(axis=2).astype(np.uint8)   # class = cuts passed


def segment(gray, method, classes=2, local=False, window_size=31, step=8):
    """Run a thresholding method and return an image ready to display."""
    if local:
        labels = local_threshold(gray, method, classes, window_size, step)
    else:
        labels = global_threshold(gray, method, classes)

    top_label = class_count(method, classes) - 1
    return (labels.astype(int) * 255 // top_label).astype(np.uint8)
