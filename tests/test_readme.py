"""The README's numbers about the new detector, worked out again from its saved files. Also the links and a few rules.

The numbers about the older models are checked in test_clean_eval.py. The 22 of 78 systems were counted on the public
list in December 2026, so no test here can check them.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJ = Path(__file__).resolve().parents[1]
ROBUST = PROJ / "results" / "robust"
README = (PROJ / "README.md").read_text(encoding="utf-8")
PAGES = ["README.md", "models/model_card.md", "results/EXPERIMENT_LOG.md", *(f"reports/{p.name}" for p in (PROJ / "reports").glob("*.md"))]


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(ROBUST / f"{name}.csv")


def saved(name: str) -> dict:
    return json.loads((ROBUST / f"{name}.json").read_text(encoding="utf-8"))


class Scored:
    """One outside test, counted from its clips. A score above 0 means fake."""

    def __init__(self, name: str):
        self.clips = table(f"{name}_clips")
        self.fake, self.called_fake = self.clips["fake"] == 1, self.clips["score"] > 0
        self.caught = 100 * self.called_fake[self.fake].mean()
        self.left_alone = 100 * (~self.called_fake)[~self.fake].mean()
        self.balanced = (self.caught + self.left_alone) / 2
        self.right = 100 * (self.called_fake == self.fake).mean()
        self.report, self.old_rule = saved(name), saved("old_rule")[name]


WILD, DEEP = Scored("unseen"), Scored("third")


def test_first_table():
    for start, test in (("| [In-the-Wild](", WILD), ("| [DEEP-VOICE](", DEEP)):
        row = next(line for line in README.splitlines() if line.startswith(start))
        assert row.endswith(f"| {len(test.clips):,} | {test.old_rule['balanced accuracy %']:.1f}% | **{test.balanced:.1f}%** |")
        assert round(test.balanced, 1) == test.report["balanced accuracy %"]
    assert f"part 1 of 8: internet clips of {WILD.clips['recording'].nunique()} public figures" in README
    assert "test-00000-of-00008.parquet" in (PROJ / "src" / "robust" / "score.py").read_text(encoding="utf-8")
    errors = [test.report["equal error rate %"] for test in (WILD, DEEP)]
    assert f"Its equal error rate is {errors[0]:.1f}% and {errors[1]:.1f}%." in README
    assert "about 1 in 4 of the DEEP-VOICE fakes" in README and round(100 / (100 - DEEP.caught)) == 4


def test_the_saved_detector_is_the_one_that_was_scored():
    detector = hashlib.sha256((ROBUST / "detector.npz").read_bytes()).hexdigest()
    assert detector.startswith(WILD.report["detector"]) and detector.startswith(DEEP.report["detector"])


def test_more_scores():
    rows = {"Fakes caught": "caught", "Real voices left alone": "left_alone", "Plain share right": "right"}
    for name, score in rows.items():
        assert f"| {name} | {getattr(WILD, score):.1f}% | {getattr(DEEP, score):.1f}% |" in README
    ranges = [test.report["95% range of balanced accuracy"] for test in (WILD, DEEP)]
    assert "| Balanced accuracy, 95% range | {}% to {}% | {}% to {}% |".format(*ranges[0], *ranges[1]) in README


def test_example_output():
    two = WILD.clips.set_index("clip").loc[["2121.wav", "990.wav"]]
    assert "These are clips 2121 and 990 of In-the-Wild, both Barack Obama:" in README
    assert two["fake"].tolist() == [0, 1] and set(two["recording"]) == {"Barack Obama"}
    real, fake = two["score"]
    assert f"person   {real:+.2f}  real.flac\nmachine  {fake:+.2f}  fake.flac\n" in README


def test_what_the_detector_hears():
    pytest.importorskip("av")
    from src.robust.features import windows
    from src.robust.sound import HIGH_HZ, LOW_HZ, RATE

    assert f"Each file becomes {RATE // 1000} kHz mono, keeps {LOW_HZ} to {HIGH_HZ:,} Hz" in README
    hour = np.zeros(3600 * RATE, dtype=np.float32)
    assert f"It listens to {sum(map(len, windows(hour))) // RATE} seconds at most" in README


def test_download_sizes():
    pytest.importorskip("av")
    from src.robust.downloads import FILES

    def size(*names: str) -> float:
        return sum(bytes_ for name in names for _, bytes_, _ in FILES[name][2]) / 1e9

    commands = re.findall(r"src\.robust\.downloads ([\w. -]+?)\s+# ([\d.]+) GB", README)
    assert len(commands) == 2
    for names, gigabytes in commands:
        assert float(gigabytes) == round(size(*names.split()), 1)
    assert f"({size(*FILES):.1f} GB, about 2 hours)" in README


def test_how_it_works():
    one_signal = table("giveaways").set_index("clips")["right with one cut"]
    first, twins = one_signal.loc["first dataset, roughened"], one_signal.loc["real clips and their twins, roughened"]
    assert (f"the best of {len(first)} simple signals gets {first.max():.0f}% balanced accuracy on my first dataset, "
            f"but only {twins.max():.0f}% on real clips and their twins.") in README
    used = pd.DataFrame(saved("recipe")["training clips"]).T["clips"]
    kinds = used.groupby(used.index.str.split().str[0]).agg(["sum", "size"])
    tools = sorted(kind.removeprefix("tool ") for kind in used.index if kind.startswith("tool "))
    assert (f"with {kinds['sum']['real']} real clips, their {kinds['sum']['twin']:,} twins and {kinds['sum']['tool']} clips "
            f"from {', '.join(tools[:-1])} and {tools[-1]}.") in README
    assert len(tools) == 5 and "with all five" in README


def test_real_voices_change_more_when_remade():
    change = pd.read_csv(PROJ / "results" / "change_when_remade.csv")
    assert len(change) == 4 and (change["real_middle"] > change["fake_middle"]).all()
    assert (change["real_changes_more_in_pairs_percent"] > 60).all()
    assert "real voices tend to change more." in README


def test_what_made_the_difference():
    t = table("ablation").set_index(["dataset", "training", "view"])["balanced accuracy %"]
    rows = {"My first dataset": "first dataset only",
            "Plus real voices from LibriSpeech": "and real LibriSpeech voices",
            "Plus a fake twin of every real clip": "and fake twins"}
    plain = README.replace("**", "")
    for name, training in rows.items():
        assert f"| {name} | {t['unseen', training, 'alone']:.1f}% | {t['third', training, 'alone']:.1f}% |" in plain
    assert f"| Plus the check against itself | {WILD.balanced:.1f}% | {DEEP.balanced:.1f}% |" in plain


def test_how_i_tested_the_new_one():
    exams = table("exams")
    count = len(exams[["family", "left_out"]].drop_duplicates())
    assert f"I compared {len(table('search'))} settings on {count} exams from training data." in README
    assert all(saved("doubts")[name]["copies"]["best wave match between the 300 most alike clips here and in training"] < 0.5
               for name in ("unseen", "third")) and "I looked for copies and found none." in README
    old_and_new = saved("freeze_check")["code at the freeze against today's code"]
    assert old_and_new["clips whose verdict changes"] == 0
    assert f"One code fix in between changed none of the {old_and_new['clips']} verdicts I checked." in README
    commit = re.search(r'FREEZE = "(\w+)"', (PROJ / "src" / "robust" / "freeze_check.py").read_text(encoding="utf-8")).group(1)
    assert f"([`{commit}`](https://github.com/anthonyrodrigues443/Deepfake-Audio-Detection/commit/{commit}))" in README


def test_the_second_dataset_holds_no_fakes():
    pairs = table("second_dataset_pairs")
    assert len(pairs) == pairs["fake"].nunique() == pairs["real"].nunique() == 50
    assert pairs["wave match"].min() > 0.9 and (pairs["louder by, dB"] > 0).mean() > 0.5
    assert 'The 50 "fakes" in my second dataset from May are its own 50 real clips, most of them louder.' in README


def test_copies_in_deep_voice():
    copies = saved("third_dataset_copies")
    assert (f"DEEP-VOICE has {copies['plain copies of a real clip (0.9 or more)']} such copies too. Without them its score is still "
            f"{copies['without the copies']['balanced accuracy %']}%.") in README
    assert copies["without the copies"]["balanced accuracy %"] == round(DEEP.balanced, 1)


def test_limits():
    voice = DEEP.called_fake[DEEP.fake].groupby(DEEP.clips["turned into"]).mean() * 100
    assert (f"DEEP-VOICE has only {DEEP.clips['recording'].nunique()} people, so its score is rough. The detector catches "
            f"{voice['trump']:.0f}% of the fakes in Trump's voice, but {voice['ryan']:.0f}% in Ryan Gosling's.") in README
    assert voice.idxmin() == "trump" and voice.idxmax() == "ryan"
    malcolm = WILD.called_fake[~WILD.fake & (WILD.clips["recording"] == "Malcolm X")]
    assert f"It flagged {malcolm.sum()} of {len(malcolm)} real clips of Malcolm X." in README
    clean = table("exams").query("sound == 'clean'").groupby("family")["right"].mean()
    assert (f"In my own exams, on clean clips, it got {clean['new tool']:.0f}% balanced accuracy with one speech tool left out of "
            f"training, but {clean['new dataset']:.0f}% with all five and the rest of my first dataset left out.") in README
    assert (f"Calling every DEEP-VOICE clip a fake would get {100 * DEEP.fake.mean():.1f}% right, more than my {DEEP.right:.1f}%, "
            "but only 50% balanced accuracy.") in README
    one_signal = [max(max(treated.values()) for treated in saved("doubts")[name]["one simple signal, best cut, right %"].values())
                  for name in ("unseen", "third")]
    assert (f"the best simple signal gets {one_signal[0]:.0f}% balanced accuracy on In-the-Wild and {one_signal[1]:.0f}% on "
            "DEEP-VOICE.") in README
    assert f"beat my {WILD.report['equal error rate %']:.1f}% equal error rate in December 2026" in README


def test_short_clips():
    t = pd.read_csv(PROJ / "results" / "short_clips.csv")
    assert t[["real", "fakes"]].sum().tolist() == [(~WILD.fake).sum(), WILD.fake.sum()]
    assert t[["real_called_fake", "fakes_caught"]].sum().tolist() == [
        WILD.called_fake[~WILD.fake].sum(), WILD.called_fake[WILD.fake].sum()]
    short, longer = t.itertuples()
    assert f"it flags {100 * short.real_called_fake / short.real:.0f}% of the real In-the-Wild clips of two seconds or less." in README
    assert (f"It flagged {short.real_called_fake} of {short.real} real In-the-Wild clips of two seconds or less, but "
            f"{longer.real_called_fake} of {longer.real:,} longer ones.") in README


def test_model_card_says_how_much_the_quiet_pauses_give_away():
    raw = table("giveaways").query("clips == 'first dataset, raw'").set_index("signal")["right with one cut"]
    assert f"one cut on that alone gets {raw['background level']:.0f}% balanced accuracy" in (PROJ / PAGES[1]).read_text(encoding="utf-8")


def test_the_two_measures_are_never_mixed():
    for test in (WILD, DEEP):
        assert f"{test.balanced:.1f}% right" not in README


def test_no_score_of_the_second_dataset():
    assert "Hemg" not in README
    assert "Every score on the second dataset is void." in README


@pytest.mark.parametrize("name", PAGES)
def test_links_lead_somewhere(name):
    page = PROJ / name
    text = page.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'src="([^"]+)"', text)
    for link in links:
        if link.startswith(("http://", "https://")):
            continue
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        assert target.exists(), link
        if anchor:
            titles = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), flags=re.M)
            assert anchor in {re.sub(r"[^\w\- ]", "", t).strip().lower().replace(" ", "-") for t in titles}, link
