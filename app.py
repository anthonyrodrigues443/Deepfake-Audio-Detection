"""A small page around the detector: give it a clip, and it says person or machine.

    streamlit run app.py

It runs the same code as the command line, so both give the same verdict:

    python -m src.robust.check clip.wav
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np
import streamlit as st
from av.error import FFmpegError

from src.robust.downloads import FILES, place, whole
from src.robust.sound import RATE, decode, level

MODELS = ("xls-r-300m", "speecht5_hifigan", "vocos-mel-24khz")
KINDS = ["wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "webm", "mp4"]


@st.cache_resource(show_spinner="Loading the speech model. This takes a moment, once.")
def detector() -> Callable[[np.ndarray], float]:
    """The imports are in here because they are slow, and the page should show before they are done."""
    from src.robust.check import score
    from src.robust.features import Listener

    return partial(score, Listener())


@st.cache_data(show_spinner="Listening...", max_entries=20)
def listen(clip: bytes) -> tuple[float, float] | None:
    """The score, and the seconds of speech without the pauses. None if there is nothing to hear."""
    try:
        sound = decode(clip)
    except (FFmpegError, IndexError, ValueError):  # not a sound file, a video without sound, an empty recording
        return None
    seconds = len(level(sound)) / RATE
    if np.abs(sound).max() < 1e-4 or seconds < 0.1:
        return None
    return detector()(sound), seconds


def judge(clip: bytes) -> None:
    heard = listen(clip)
    if heard is None:
        st.warning("I hear no speech in this file, so there is no verdict.")
        return
    score, seconds = heard
    st.header(f"This sounds like a {'machine' if score > 0 else 'person'}")
    st.markdown(f"Score **{score:+.2f}**. Above 0 means machine. It is not a percentage or a chance. "
                "The closer it is to 0, the more often the detector is wrong.")
    if seconds < 2:
        st.warning(f"This clip has only {seconds:.1f} seconds of speech without the pauses. Do not rely on this verdict.")


st.set_page_config(page_title="Person or machine?")
st.title("Is this voice a person or a machine?")

missing = [name for name in MODELS if not all(whole(place(name, file), size, None) for file, size, _ in FILES[name][2])]
if missing:
    gigabytes = sum(size for name in missing for _, size, _ in FILES[name][2]) / 1e9
    st.error(f"The detector needs its model files first ({gigabytes:.1f} GB, once). Run this, then reload the page.")
    st.code(f"python -m src.robust.downloads {' '.join(missing)}", language="bash")
    st.stop()
detector()

upload, record = st.tabs(["Upload a clip", "Record yourself"])
with upload:
    if file := st.file_uploader("Give it at least two seconds of speech", type=KINDS):
        st.audio(file, format=file.type)
        judge(file.getvalue())
with record:
    if recording := st.audio_input("Speak for at least two seconds"):
        judge(recording.getvalue())

st.subheader("Before you trust it")
st.markdown("""
- It needs at least two seconds of speech, and it listens to 15 seconds at most.
- It still misses about 1 in 4 AI voice swaps in one outside test.
- In the other one, it was wrong on 15% of the real clips of two seconds or less.
- I have not tested it on phone calls or on any language but English. Neither test has voice tools from 2024 or later.
- A verdict is not proof against anyone.
""")

st.subheader("How it did on clips it had never heard")
st.markdown("""
| Outside test | Clips | Fakes caught | Real voices left alone | Balanced accuracy |
|---|---:|---:|---:|---:|
| In-the-Wild, internet clips | 3,973 | 98.2% | 95.2% | 96.7% |
| DEEP-VOICE, AI voice swaps | 5,053 | 73.3% | 98.2% | 85.8% |
""")
st.caption("Balanced accuracy is the average of the two columns before it, and 50% is guessing. I froze the detector before I ran "
           "either test. The [README](https://github.com/anthonyrodrigues443/Deepfake-Audio-Detection#readme) has the rest.")
