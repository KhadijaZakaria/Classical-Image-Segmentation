"""Member 4 tests: agglomerative clustering core (vs. a naive reference) and GUI integration."""
import os
import unittest

import numpy as np

import agglomerative as ag


def naive_agglomerative(features, k, linkage):
    """O(N^3) textbook reference using raw point-to-point distances (no Lance-Williams)."""
    clusters = [[i] for i in range(len(features))]
    dist = np.linalg.norm(features[:, None] - features[None], axis=2)
    reduce_fn = {ag.LINKAGE_SINGLE: np.min, ag.LINKAGE_COMPLETE: np.max,
                 ag.LINKAGE_AVERAGE: np.mean}[linkage]
    while len(clusters) > k:
        best, pair = np.inf, None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                d = reduce_fn(dist[np.ix_(clusters[a], clusters[b])])
                if d < best:
                    best, pair = d, (a, b)
        a, b = pair
        clusters[a] = clusters[a] + clusters[b]
        del clusters[b]
    labels = np.empty(len(features), dtype=np.int32)
    for cid, members in enumerate(clusters):
        labels[members] = cid
    return labels


def same_partition(a, b):
    return len(set(zip(a.tolist(), b.tolist()))) == len(set(a.tolist())) == len(set(b.tolist()))


def synthetic_rgb(height=60, width=80):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, : width // 2] = (200, 30, 30)
    image[height // 2:, width // 2:] = (30, 30, 200)
    image[: height // 2, width // 2:] = (30, 200, 30)
    return image


class AgglomerativeCoreTests(unittest.TestCase):
    def test_matches_naive_reference_for_all_linkages(self):
        rng = np.random.default_rng(1)
        features = rng.normal(size=(40, 3)) * 20.0
        for linkage in ag.LINKAGES:
            for k in (2, 4, 7):
                labels, _ = ag.agglomerative_cluster(features, k, linkage)
                expected = naive_agglomerative(features, k, linkage)
                self.assertTrue(same_partition(labels, expected), (linkage, k))

    def test_merge_distances_monotonic_and_counted(self):
        rng = np.random.default_rng(2)
        features = rng.normal(size=(60, 2))
        for linkage in ag.LINKAGES:
            labels, merges = ag.agglomerative_cluster(features, 5, linkage)
            self.assertEqual(merges.size, 55)
            self.assertEqual(len(np.unique(labels)), 5)
            self.assertTrue(np.all(np.diff(merges) >= -1e-9))

    def test_invalid_arguments(self):
        features = np.zeros((5, 2))
        with self.assertRaises(ValueError):
            ag.agglomerative_cluster(features, 0)
        with self.assertRaises(ValueError):
            ag.agglomerative_cluster(features, 6)
        with self.assertRaises(ValueError):
            ag.agglomerative_cluster(features, 2, linkage="ward")

    def test_color_and_gray_segmentation_recovers_regions(self):
        rgb = synthetic_rgb()
        gray = (rgb @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)
        for linkage in ag.LINKAGES:
            display, info = ag.segment(rgb, n_clusters=3, linkage=linkage, max_samples=500)
            self.assertEqual(display.shape, rgb.shape)
            self.assertEqual(info["labels"].shape, rgb.shape[:2])
            self.assertEqual(len(np.unique(info["labels"])), 3)
            self.assertEqual(len(np.unique(display.reshape(-1, 3), axis=0)), 3)

            display, info = ag.segment(gray, n_clusters=3, linkage=linkage, max_samples=500)
            self.assertEqual(display.shape, gray.shape)
            self.assertEqual(info["centroids"].shape, (3, 1))

    def test_downsampling_bounds_samples_on_large_image(self):
        rng = np.random.default_rng(3)
        big = rng.integers(0, 256, size=(700, 900, 3), dtype=np.uint8)
        result = ag.agglomerative(big, n_clusters=5, max_samples=800)
        self.assertLessEqual(result["n_samples"], 800)
        self.assertGreater(result["block_size"], 1)
        self.assertEqual(result["labels"].shape, big.shape[:2])

    def test_spatial_weight_and_views(self):
        rgb = synthetic_rgb()
        display, info = ag.segment(rgb, n_clusters=4, spatial_weight=0.5, max_samples=400)
        for view in ag.VIEW_MODES:
            out = ag.render_segmentation(rgb, info, view=view)
            self.assertEqual(out.shape, rgb.shape)
            self.assertEqual(out.dtype, np.uint8)


@unittest.skipUnless(
    os.environ.get("QT_QPA_PLATFORM") or os.environ.get("DISPLAY"),
    "set QT_QPA_PLATFORM=offscreen to run GUI tests headless",
)
class AgglomerativeTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def _wait(self, tab, timeout_ms=15000):
        from PyQt5.QtTest import QTest
        waited = 0
        while tab._is_running and waited < timeout_ms:
            QTest.qWait(25)
            waited += 25
        self.assertFalse(tab._is_running)

    def test_tab_runs_and_syncs_through_main_window(self):
        from main_window import MainWindow
        window = MainWindow()
        tab = window.agglomerative_tab
        window._share_image(synthetic_rgb(), "synthetic.png", source=None)
        self.assertIsNotNone(tab.rgb)

        for linkage in ag.LINKAGES:
            tab.linkage_box.setCurrentText(linkage)
            tab.k_spin.setValue(3)
            tab._apply()
            self._wait(tab)
            self.assertTrue(tab.result_view.has_image())
            self.assertIn("3 clusters", tab.status_label.text())

        tab.gray_mode_btn.click()
        self._wait(tab)
        self.assertEqual(tab._last_result["centroids"].shape[1], 1)

        tab.view_box.setCurrentText(ag.VIEW_BOUNDARY)
        tab.reset_result()
        self.assertFalse(tab.result_view.has_image())
        window.close()


if __name__ == "__main__":
    unittest.main()
