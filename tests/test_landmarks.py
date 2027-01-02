import pytest

from src.features.landmarks import FACE, LEFT_HAND, RIGHT_HAND, select_points

FACE_IDS = [1, 2, 4, 5, 6, 14, 17, 33, 55, 61, 63, 65, 66, 70, 78, 84, 87, 88, 91, 95, 105, 107, 133, 144,
            146, 153, 158, 160, 178, 181, 263, 285, 291, 293, 295, 296, 300, 308, 314, 317, 318, 321, 324,
            334, 336, 362, 373, 375, 380, 385, 387, 402, 405]
UPPER_BODY = list(range(23))


def test_default_selection_is_upper_body_both_hands_and_full_face():
    idx, blocks = select_points(UPPER_BODY, "all", FACE_IDS)
    assert len(idx) == 23 + 21 + 21 + 53
    assert blocks == {"pose": slice(0, 23), "left_hand": slice(23, 44), "right_hand": slice(44, 65), "face": slice(65, 118)}
    assert list(idx[blocks["left_hand"]]) == list(LEFT_HAND)
    assert list(idx[blocks["right_hand"]]) == list(RIGHT_HAND)
    assert list(idx[blocks["face"]]) == list(FACE)
    assert not set(range(23, 33)) & set(idx.tolist())   # hips and legs dropped


def test_face_none_drops_the_face_block():
    idx, blocks = select_points(UPPER_BODY, "none", FACE_IDS)
    assert len(idx) == 65
    assert "face" not in blocks


def test_face_subset_uses_mediapipe_mesh_ids():
    idx, blocks = select_points(UPPER_BODY, [61, 291, 1], FACE_IDS)
    assert list(idx[blocks["face"]]) == [75 + FACE_IDS.index(61), 75 + FACE_IDS.index(291), 75 + FACE_IDS.index(1)]


@pytest.mark.parametrize("pose, face", [([0, 33], "all"), ([0, 0], "all"), (UPPER_BODY, [999]), (UPPER_BODY, [61, 61])])
def test_invalid_selection_raises(pose, face):
    with pytest.raises(ValueError):
        select_points(pose, face, FACE_IDS)
