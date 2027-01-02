import pytest
import torch

from src.models.frontend import LandmarkFrontend
from src.training.config import load_train_config
from src.training.evaluate import sequence_loss

# 3 pose points + two 21-point hands, like the real layout but smaller
BLOCKS = {"pose": slice(0, 3), "left_hand": slice(3, 24), "right_hand": slice(24, 45)}
N_POINTS = 45


def fake_batch(lengths=(9, 4), n_coords=3):
    T = max(lengths)
    frame_mask = torch.arange(T)[None] < torch.tensor(lengths)[:, None]
    landmark_mask = frame_mask[..., None].expand(-1, -1, N_POINTS).clone()
    landmarks = torch.randn(len(lengths), T, N_POINTS, n_coords) * landmark_mask[..., None]
    return landmarks, landmark_mask, frame_mask


def make_frontend(**kw):
    return LandmarkFrontend(BLOCKS, num_coords=3, d_model=16, part_dim=8, **kw).eval()


def test_frontend_shortens_time_4x_and_keeps_correct_mask():
    x, mask = make_frontend(conv_layers=2)(*fake_batch(lengths=(9, 4)))
    assert x.shape == (2, 3, 16)                       # ceil(ceil(9 / 2) / 2) = 3
    assert mask.sum(dim=1).tolist() == [3, 1]          # 9 -> 5 -> 3, 4 -> 2 -> 1
    assert not x[~mask].any()


def test_frontend_output_ignores_padding():
    frontend = make_frontend()
    lm, lm_mask, f_mask = fake_batch(lengths=(4,))
    out_short, _ = frontend(lm, lm_mask, f_mask)
    pad = lambda t: torch.cat([t, torch.zeros(1, 8, *t.shape[2:], dtype=t.dtype)], dim=1)  # noqa: E731
    out_padded, mask = frontend(pad(lm), pad(lm_mask), pad(f_mask))
    torch.testing.assert_close(out_padded[mask], out_short[0])


def test_feature_switches_change_the_input_size():
    full, plain = make_frontend(), make_frontend(motion=False, hand_shape=False)
    # pose: 3*3 + 3 (+ 3*3 motion); each hand: 21*3 + 21 (+ 21*3 motion + 21*3 shape)
    assert full.parts["pose"][0].in_features == 21 and plain.parts["pose"][0].in_features == 12
    assert full.parts["left_hand"][0].in_features == 210 and plain.parts["left_hand"][0].in_features == 84


def test_hand_shape_ignores_hand_position_and_size():
    frontend = make_frontend()
    hand = torch.randn(1, 2, 21, 3)
    seen = torch.ones(1, 2, 21, dtype=torch.bool)
    a = frontend.part_features("left_hand", hand, seen)[..., -63:]
    b = frontend.part_features("left_hand", hand * 3 + 5, seen)[..., -63:]
    torch.testing.assert_close(a, b)


def test_motion_is_zero_for_a_still_body_and_for_missing_points():
    frontend = make_frontend(hand_shape=False)
    still = torch.randn(1, 1, 3, 3).expand(1, 4, 3, 3)
    seen = torch.ones(1, 4, 3, dtype=torch.bool)
    assert not frontend.part_features("pose", still, seen)[..., -9:].any()
    moving = torch.randn(1, 4, 3, 3)
    seen[0, 2] = False
    motion = frontend.part_features("pose", moving, seen)[..., -9:]
    assert not motion[0, 2].any() and not motion[0, 3].any() and motion[0, 1].any()


def test_out_scale_sets_the_output_size():
    x, mask = make_frontend(out_scale=20.0)(*fake_batch(lengths=(8,)))
    assert float(x[mask].pow(2).mean().sqrt()) == pytest.approx(20.0, rel=0.05)


def test_loss_skips_padding_labels():
    logits = torch.randn(1, 3, 10)
    labels = torch.tensor([[4, 2, -100]])
    assert sequence_loss(logits, labels) == pytest.approx(float(sequence_loss(logits[:, :2], labels[:, :2])))


def test_train_config_loads_and_matches_tokenizer():
    from src.data import load_data_config

    cfg = load_train_config()
    assert cfg.model.pretrained == load_data_config(cfg.data_config).text.tokenizer


def test_optimizer_gives_the_frontend_its_own_learning_rate():
    from src.training.train import build_optimizer

    model = torch.nn.Module()
    model.frontend = make_frontend()
    model.t5 = torch.nn.Linear(4, 4)
    opt = build_optimizer(model, lr=1e-4, frontend_lr=1e-3, weight_decay=0.01)
    frontend_ids = {id(p) for p in model.frontend.parameters()}
    for group in opt.param_groups:
        expected = 1e-3 if id(group["params"][0]) in frontend_ids else 1e-4
        assert group["lr"] == expected
        assert all((id(p) in frontend_ids) == (expected == 1e-3) for p in group["params"])


@pytest.fixture(scope="module")
def translator():
    from src.models import SignTranslator

    try:
        return SignTranslator(BLOCKS, num_coords=3, pretrained="t5-small").eval()
    except OSError:
        pytest.skip("t5-small weights are not cached and cannot be downloaded")


def test_translator_starts_at_t5_word_vector_size(translator):
    assert float(translator.frontend.out_scale) == pytest.approx(23.2, abs=0.5)


def test_translator_forward_backward_and_generate(translator):
    batch = fake_batch(lengths=(12, 6))
    labels = torch.tensor([[100, 200, 1], [300, 1, -100]])
    logits = translator(*batch, labels=labels)
    assert logits.shape == (2, 3, translator.t5.config.vocab_size)
    sequence_loss(logits, labels).backward()
    assert translator.frontend.parts["pose"][0].weight.grad.abs().sum() > 0
    ids = translator.generate(*batch, max_new_tokens=5)
    assert ids.shape[0] == 2 and ids.shape[1] <= 6
