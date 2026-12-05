# Image Segmentation Studio — Region Growing & Mean Shift

Complete from-scratch Python & NumPy implementations of **Region Growing** and **Mean Shift** image segmentation, integrated into the **Image Segmentation Studio** PyQt5 desktop application with dedicated tabs for each algorithm, plus CLI execution, unit/integration tests, and reproducible parameter-sweep experiments.

## Features

- **From-scratch implementations (NumPy only)**: No built-in segmentation or clustering calls from OpenCV, scikit-image, scikit-learn, or SciPy.
- **Grayscale & RGB support** in both algorithms and both GUI tabs.
- **Separate GUI tabs** in `MainWindow`:
  - `Thresholding`
  - `K-means`
  - `Region Growing` (interactive seed clicking, auto histogram-peak seeds, 4/8 connectivity, 4 similarity predicates)
  - `Mean Shift` (Gaussian/Uniform kernels, independent spatial & color bandwidths, Spatial+Color vs Color-only, Optimized vs Baseline engine)
  - `Agglomerative` (team member placeholder)
- **CLI & reproducible experiments** via `main.py` and `experiments.py`.

---

## Installation

Python 3.10+ is recommended. Install dependencies:

```bash
pip install numpy pillow matplotlib PyQt5
```

---

## How to Run

### 1. Launch the GUI Application
```bash
python main.py
```
Use **Upload Shared Image** in the top bar (or **Upload Image** / drag-and-drop inside any tab) to load an image across all tabs. Select **Region Growing** or **Mean Shift** from the tabs and configure any parameters directly in the UI. Mean Shift runs only after clicking **Run Mean Shift**. In the **Region Growing** tab under **Manual coordinates**, left-click directly on the **Original** image canvas to place `(y, x)` seeds.

### 2. Run Tests
```bash
python test_segmentation.py
```

### 3. Run Reproducible Experiments & Benchmarks
```bash
python experiments.py
```
This generates synthetic grayscale and RGB images in `samples/`, runs parameter sweeps and timing benchmarks, and writes comparison figures and `results/benchmark_report.txt` to `results/`.

---

## Parameters Reference

### Region Growing (`region_growing.py`)
| Parameter | Description | Default |
|---|---|---|
| `seeds` | List of `(y, x)` coordinates, or `None` for automatic histogram-peak seed selection | `None` |
| `num_seeds` | Maximum number of automatic seeds extracted from histogram peaks | `4` |
| `min_peak_distance` | Minimum intensity or RGB Euclidean distance between selected histogram peaks | `20` |
| `smooth_sigma` | Gaussian smoothing sigma for 1D histogram peak detection | `2.0` |
| `criterion` | Homogeneity predicate: `Seed intensity difference`, `Region mean difference`, `Mean & variance (adaptive)`, or `Color similarity (RGB)` | `Region mean difference` |
| `threshold` | Similarity acceptance threshold | `20.0` |
| `connectivity` | `4` (4-connected) or `8` (8-connected) neighborhood | `4` |
| `max_iter` | Maximum BFS expansion waves | `5000` |
| `view` | Visualization: `Region mean colors`, `Label map`, or `Boundary overlay` | `Region mean colors` |

### Mean Shift (`mean_shift.py`)
| Parameter | Description | Default |
|---|---|---|
| `spatial_bandwidth` ($K_s$) | Spatial Gaussian/search bandwidth in pixels (treated independently from color) | `4.0` |
| `color_bandwidth` ($K_f$) | Intensity / RGB color bandwidth | `20.0` |
| `tol` | Convergence tolerance on the Mean Shift vector norm | `2.5` |
| `max_iter` | Maximum Mean Shift iterations per point | `10` |
| `merge_threshold` | Color distance threshold for merging converged modes | `15.0` |
| `kernel` | `Gaussian` (product spatial-range Gaussian) or `Uniform (flat)` | `Gaussian` |
| `use_spatial` | Include `(y, x)` coordinates (`True`) or cluster purely in color/intensity space (`False`) | `True` |
| `method` | `Optimized (vectorized)` or `Baseline (per-pixel)` | `Optimized (vectorized)` |
| `view` | Visualization: `Mode colors`, `Cluster map`, or `Boundary overlay` | `Mode colors` |

---

## Mean Shift Performance & Optimization Notes

- **Baseline (`mean_shift_baseline`)**: Processes every pixel sequentially with per-pixel spatial window slicing and kernel weighting.
- **Bottlenecks identified**:
  1. Per-pixel Python loop overhead across tens of thousands of pixels and iterations.
  2. Redundant trajectory evaluations for identical feature vectors when `use_spatial=False`.
  3. Unnecessary evaluations on already-converged pixels and large `(B, M, C)` temporary array allocations.
- **Optimizations (`mean_shift_optimized`)** (mathematically equivalent to the baseline):
  - **Exact feature deduplication** with multiplicity weights when `use_spatial=False` (achieves >250× speedup on grayscale images with `max_mode_diff < 1e-12`).
  - **Active-set pruning + bounded neighborhood-tile vectorization** when `use_spatial=True`, processing many offsets together with bounded temporary memory.
  - **Spatially indexed mode merging**, checking only nearby centers before applying the same exact spatial and color thresholds.
  - **Adaptive tail switch** to direct slicing once few active pixels remain in late iterations.
  - **Bucketed vectorized mode merging** (`_merge_modes`) collapsing near-identical converged modes (`1e-4`) prior to greedy cluster assignment.
- The GUI uses a **512-pixel maximum-side preview** for larger images and scales the segmentation map back to the original dimensions. This is approximate; the direct algorithm functions still process the full input array.

---

## Project Structure

```text
computer_vision_task4/
├── main.py                  # GUI application entry point (launches MainWindow)
├── main_window.py           # Main studio window with shared image bar, RegionGrowingTab, MeanShiftTab, and other tabs
├── region_growing.py        # Region Growing algorithm, histogram-peak seeds, predicates, rendering
├── mean_shift.py            # Mean Shift baseline & optimized implementations + rendering
├── test_segmentation.py     # Unit and GUI integration tests (unittest)
├── experiments.py           # Parameter sweep experiments, visualizations & timing benchmarks
├── image_utils.py           # Shared image loading, grayscale conversion & QPixmap helpers
├── widgets.py               # Reusable ImageView (with pixel_clicked), ImageCard, PlaceholderTab
├── theme.py                 # Dark studio Fusion QSS theme
├── thresholding.py          # Thresholding implementation
├── thresholding_tab.py      # Thresholding tab
├── kmeans.py                # K-means implementation
├── kmeans_tab.py            # K-means tab
├── samples/                 # Generated grayscale and RGB sample test images
└── results/                 # Saved segmentation outputs, comparison grids & benchmark report
```
