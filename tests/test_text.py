import pytest
import torch

from src.data.collate import collate_landmarks
from src.text import IGNORE_INDEX, TextTokenizer, clean_text

from test_collate import item

BROKEN = "you\u2019re".encode("utf-8").decode("latin-1")  # how the dataset stores some apostrophes


def test_clean_text_repairs_broken_apostrophes():
    assert clean_text(f"If {BROKEN} here.") == "If you're here."


def test_clean_text_keeps_good_text_and_collapses_spaces():
    assert clean_text("  Caf\u00e9  is   Open! ") == "Caf\u00e9 is Open!"
    assert clean_text("\u201cHi\u201d\u2026") == '"Hi"...'


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return TextTokenizer("t5-small", max_tokens=128)
    except OSError:
        pytest.skip("t5-small tokenizer is not cached and cannot be downloaded")


def test_round_trip(tokenizer):
    sentences = ["Just keep moving open space.", "And what I'm talking about is this, OK?"]
    assert tokenizer.decode(tokenizer.encode_batch(sentences)) == sentences


def test_labels_are_padded_with_ignore_index_and_end_with_eos(tokenizer):
    labels = tokenizer.encode_batch(["Hi.", "This is a much longer sentence than the first one."])
    assert labels.dtype == torch.long
    short, long = labels
    n = int((short != IGNORE_INDEX).sum())
    assert n < len(long)
    assert short[n - 1] == tokenizer.eos_id == long[-1]
    assert (short[n:] == IGNORE_INDEX).all()


def test_long_sentences_are_cut_and_keep_eos():
    small = TextTokenizer("t5-small", max_tokens=8)
    labels = small.encode_batch(["one two three four five six seven eight nine ten eleven twelve"])
    assert labels.shape == (1, 8)
    assert labels[0, -1] == small.eos_id


def test_collate_adds_labels_only_when_given_a_tokenizer(tokenizer):
    items = [item(4, "a"), item(7, "b")]
    assert "labels" not in collate_landmarks(items)
    batch = collate_landmarks(items, tokenizer)
    assert batch["labels"].shape[0] == 2
    assert tokenizer.decode(batch["labels"]) == batch["sentences"]


def test_clean_text_removes_speaker_labels():
    assert clean_text("JOE PARSONS: Uh-huh.") == "Uh-huh."
    assert clean_text("DR. SUSAN JEWELL: Hello.") == "Hello."
    assert clean_text("JOHN R. JUNGER: Watercolor painting is fun.") == "Watercolor painting is fun."
    assert clean_text("I was reviewing it... JOE PARSONS: Uh-huh.") == "I was reviewing it... Uh-huh."
    assert clean_text("Man: Ugh.. Woman: It's already.. Man: But no.") == "Ugh.. It's already.. But no."


def test_clean_text_keeps_real_text_that_looks_like_a_label():
    assert clean_text("One: you don't get lactic acid buildup.") == "One: you don't get lactic acid buildup."
    assert clean_text("I use the NBA: it works.") == "I use the NBA: it works."
    assert clean_text("Okay.") == "Okay."


def test_clean_text_removes_video_notes_and_fixes_lost_apostrophes():
    assert clean_text("(demo) If you're to the side, (video demo) kick.") == "If you're to the side, kick."
    assert clean_text("You can flip it over (flip the cage over) here.") == "You can flip it over (flip the cage over) here."
    assert clean_text("it?s quicker and you?re done, isn't it? sure") == "it's quicker and you're done, isn't it? sure"
