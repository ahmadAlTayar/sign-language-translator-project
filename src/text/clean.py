"""Light repair of the English sentences. The stored metadata is never modified."""

from __future__ import annotations

import re

# Curly quotes and similar are mapped to the plain keyboard characters.
_PLAIN = str.maketrans({"‘": "'", "’": "'", "´": "'", "“": '"', "”": '"', "…": "..."})

# Speaker labels from the transcripts ("JOE PARSONS: Uh-huh.", "DR. SUSAN JEWELL: Hello.", "Woman: Yeah.").
# The signer does not sign them. They are removed at the start of the text or after the end of a sentence.
# Title-case labels are listed explicitly because "One:" and "Occupation:" also occur as real text.
_SPEAKER = re.compile(
    r"(?:^|(?<=[.?!] ))(?:(?:[A-Z][A-Z.'\-]*\s){0,4}[A-Z][A-Z.'\-]+|Man|Woman|David|Teri):\s*"
)
# Notes about the video, not spoken or signed content.
_STAGE = re.compile(r"\s*\((?:video demo|demo|demonstrates|laughing|hand motions?)\)", re.IGNORECASE)
# "it?s", "you?re": a lost apostrophe that became a question mark.
_LOST_APOSTROPHE = re.compile(r"(?<=[A-Za-z])\?(?=(?:s|re|t|m|ll|ve|d)\b)")


def clean_text(text: str) -> str:
    """Repair broken characters, drop speaker labels and video notes, collapse spaces.

    Case and punctuation are kept. If cleaning would leave nothing, the repaired text is returned
    without the label removal, so no sample ends up with an empty target.
    """
    if not text.isascii():
        # 195 sentences hold UTF-8 bytes that were read as Latin-1 (an apostrophe shows up as
        # three junk characters). Reversing that mistake restores the original text.
        try:
            text = text.encode("latin-1").decode("utf-8")
        except UnicodeError:
            pass
    text = _LOST_APOSTROPHE.sub("'", text.translate(_PLAIN))
    stripped = " ".join(_STAGE.sub("", _SPEAKER.sub("", text)).split())
    return stripped if stripped else " ".join(text.split())
