import numpy as np

from aero_track.detection.fusion import (
    NMSFusion,
    WBFFusion,
    make_fusion,
    nms,
    weighted_boxes_fusion,
)
from aero_track.domain.boxes import iou_matrix
from aero_track.domain.config import TilingConfig
from aero_track.domain.types import Detections


def test_iou_matrix_basic() -> None:
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-9)
    assert iou_matrix(a, np.zeros((0, 4))).shape == (1, 0)


def test_nms_keeps_best_and_is_class_aware() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [100, 100, 110, 110], [1, 1, 11, 11]], float)
    scores = np.array([0.9, 0.8, 0.7, 0.85])
    keep = nms(boxes, scores, 0.5)
    assert set(keep.tolist()) == {0, 2}
    assert keep[0] == 0  # sorted by score
    # box 3 (class 1) is not suppressed by the class-0 boxes that overlap it.
    cls = np.array([0, 0, 0, 1])
    keep_c = nms(boxes, scores, 0.5, cls)
    assert set(keep_c.tolist()) == {0, 2, 3}


def test_nms_matches_naive_reference_on_random_data() -> None:
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 200, (300, 2))
    wh = rng.uniform(5, 40, (300, 2))
    boxes = np.hstack([xy, xy + wh])
    scores = rng.uniform(0, 1, 300)
    keep = nms(boxes, scores, 0.4)

    order = np.argsort(-scores)
    ref: list[int] = []
    ious = iou_matrix(boxes, boxes)
    for i in order:
        if all(ious[i, j] <= 0.4 for j in ref):
            ref.append(int(i))
    assert keep.tolist() == ref


def test_nms_empty_and_max_keep() -> None:
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.5).size == 0
    boxes = np.array([[0, 0, 5, 5], [10, 10, 15, 15], [20, 20, 25, 25]], float)
    assert len(nms(boxes, np.array([0.3, 0.9, 0.5]), 0.5, max_keep=2)) == 2


def test_wbf_merges_cluster_to_score_weighted_box() -> None:
    dets = Detections(
        np.array([[0, 0, 10, 10], [2, 0, 12, 10], [100, 100, 110, 110]], np.float32),
        np.array([0.8, 0.4, 0.6], np.float32),
        np.array([1, 1, 1], np.int32),
    )
    out = weighted_boxes_fusion(dets, iou_thr=0.5)
    assert len(out) == 2
    merged = out.boxes[np.argmin(out.boxes[:, 0])]
    np.testing.assert_allclose(
        merged, [(0 * 0.8 + 2 * 0.4) / 1.2, 0, (10 * 0.8 + 12 * 0.4) / 1.2, 10], atol=1e-4
    )
    assert np.isclose(out.scores[np.argmin(out.boxes[:, 0])], 0.6)  # avg(0.8, 0.4)


def test_wbf_conf_types_and_class_separation() -> None:
    dets = Detections(
        np.array([[0, 0, 10, 10], [1, 0, 11, 10], [0, 0, 10, 10]], np.float32),
        np.array([0.9, 0.5, 0.7], np.float32),
        np.array([0, 0, 1], np.int32),
    )
    out_max = weighted_boxes_fusion(dets, 0.5, conf_type="max")
    assert len(out_max) == 2  # classes never merge
    np.testing.assert_allclose(sorted(out_max.scores.tolist()), [0.7, 0.9], atol=1e-6)
    out_pen = weighted_boxes_fusion(dets, 0.5, conf_type="box_and_model_avg", n_sources=2)
    # class-1 box seen once by 2 sources -> halved; class-0 seen twice -> unpenalised avg 0.7
    np.testing.assert_allclose(sorted(out_pen.scores.tolist()), [0.35, 0.7], atol=1e-6)
    assert len(weighted_boxes_fusion(dets, 0.5, skip_thr=0.6)) == 2
    assert len(weighted_boxes_fusion(Detections.empty())) == 0


def test_fusion_strategies_and_factory() -> None:
    dets = Detections(
        np.array([[0, 0, 10, 10], [1, 1, 11, 11]], np.float32),
        np.array([0.9, 0.8], np.float32),
        np.array([0, 0], np.int32),
    )
    assert len(NMSFusion(0.5).fuse(dets)) == 1
    assert len(WBFFusion(0.5).fuse(dets)) == 1
    assert isinstance(make_fusion(TilingConfig(fusion="wbf")), WBFFusion)
    assert isinstance(make_fusion(TilingConfig(fusion="nms")), NMSFusion)
    assert len(NMSFusion().fuse(Detections.empty())) == 0
