"""Tests for src/clean_eval.py: every clip counts once, and the pages give the saved scores of the older models."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.build_headline_dashboard import build_experiment_log, load_all
from src.clean_eval import (arr, cross_validated_scores, different_clips, draw_chart, files, first_models, hand_built,
                            logistic, recordings, same_step, signals, single_cut)
from src.eer import compute_eer

PROJ = Path(__file__).resolve().parents[1]


def page(name: str) -> str:
    return (PROJ / name).read_text(encoding="utf-8")


def saved(name: str) -> pd.DataFrame:
    return pd.read_csv(PROJ / "results" / f"{name}.csv")


README, CARD, LOG = map(page, ("README.md", "models/model_card.md", "results/EXPERIMENT_LOG.md"))
FIRST = saved("clean_eval_first_models").set_index(["model", "scored_on"])
SAME, STEP = saved("clean_eval").set_index("model"), saved("clean_eval_same_step")
FINAL, FINAL_WHOLE = SAME.loc["Frozen wav2vec2 + logistic head"], SAME.loc["Frozen wav2vec2, recordings kept whole"]
BEFORE = FIRST.loc[("Random forest", "test clips")]
AFTER = FIRST.loc[("Random forest", "test clips after the same step")]
AGAIN = FIRST.loc[("Random forest, same step for both", "test clips after the same step")]
LOGISTIC = FIRST.loc[("Logistic regression", "test clips after the same step")]


def test_copies_are_dropped_and_order_is_kept():
    X = np.array([[3, 1], [1, 2], [3, 1], [2, 5], [1, 2]])
    X_new, y_new = different_clips(X, np.array([1, 0, 1, 1, 0]))
    assert X_new.tolist() == [[3, 1], [1, 2], [2, 5]]
    assert y_new.tolist() == [1, 0, 1]


def test_classes_that_separate_cleanly_score_zero():
    y = np.repeat([0, 1], 20)
    X = 10 * y[:, None] + np.random.default_rng(0).normal(size=(40, 3))
    for seed in range(2):
        score = cross_validated_scores(logistic, X, y, seed)
        assert compute_eer(y, score)[0] == 0 and roc_auc_score(y, score) == 1


class SeenInTraining:
    """Scores a clip 1 if a clip of its group was in the training data."""

    def fit(self, X, y):
        self.groups = X[:, 0]
        return self

    def predict_proba(self, X):
        return np.c_[np.zeros(len(X)), np.isin(X[:, 0], self.groups)]


def test_a_group_is_never_split():
    group = np.repeat(np.arange(20), 5)
    X, y = group[:, None], group % 2
    assert cross_validated_scores(SeenInTraining, X, y, seed=0).any()
    assert not cross_validated_scores(SeenInTraining, X, y, seed=0, groups=group).any()


def test_the_cut_is_half_way_between_two_clips():
    assert single_cut(np.array([1, 2, 4, 5]), np.array([1, 1, 0, 0])) == (1.0, 3.0)


def test_same_step_table_is_made_from_the_csv():
    pd.testing.assert_frame_equal(same_step().round(4), STEP, check_dtype=False)


def test_chart_can_be_drawn_from_the_saved_files(tmp_path):
    draw_chart(tmp_path / "chart.png")
    assert (tmp_path / "chart.png").stat().st_size > 10_000


def test_first_models_still_give_the_headline():
    """A newer scikit-learn draws the forest's clips in another way, so each count may move as far as other seeds move it."""
    again = first_models().set_index(["model", "scored_on"])
    assert list(again.index) == list(FIRST.index)
    assert (again["right"] >= FIRST["right_low"] - 2).all() and (again["right"] <= FIRST["right_high"] + 2).all()


def test_readme_top_gives_the_perfect_score_and_how_it_broke():
    assert BEFORE.right == BEFORE.clips and BEFORE.fakes_caught == BEFORE.fakes
    assert f"It got all {BEFORE.right:.0f} test clips right." in README
    rates = files().groupby("label")["sample_rate"].unique()
    assert rates["real"].tolist() == [44100] and rates["AI"].tolist() == [16000]
    assert "Every real clip in the data was a 44.1 kHz file and every AI clip was a 16 kHz file" in README
    missed = f"missed {AFTER.fakes - AFTER.fakes_caught:.0f} of {AFTER.fakes:.0f}"
    assert f"the same model {missed}, up from 0." in README
    assert f"the model, a random forest, {missed}." in README
    assert FIRST.right[("Logistic regression", "test clips")] == BEFORE.clips
    assert f"My other perfect model, a logistic regression, missed {LOGISTIC.fakes - LOGISTIC.fakes_caught:.0f}." in README


def test_readme_steps_to_the_false_score():
    assert f"I took out {(files()['copy'] == 'yes').sum()} copies and looked at what the model used." in README
    X, y, _ = hand_built()
    share, cut = single_cut(X[:, signals()[0].index("spec_contrast6_mean")], y)
    before, after = STEP.iloc[0], STEP.iloc[1]
    assert before.cut == round(cut, 1)
    assert before.ai - before.ai_on_real_side + before.real_on_real_side == round(share * len(y))
    assert (f"One cut on one signal, spectral contrast just below 8 kHz, sorts {round(share * len(y)):,} of the {len(y):,} "
            "clips that are left.") in README
    assert f"one signal for {len(y):,} clips." in README
    assert f"After, {after.ai_on_real_side} of the {after.ai} AI clips are on the real side too." in README
    assert f"the forest still got {AGAIN.right:.0f} of {AGAIN.clips:.0f} right." in README


def test_final_model_had_trained_on_some_of_its_first_test_clips():
    train, test = arr("phase4_w2v2_train.npy"), arr("phase4_w2v2_test.npy")
    seen = sum((train == clip).all(axis=1).any() for clip in test)
    assert (f"I reported a {FINAL.first_reported:.2f}% equal error rate for my older model, but {seen} of its {len(test)} "
            f"test clips were also in training. It is {FINAL.eer:.1f}%, or {FINAL_WHOLE.eer:.1f}% when no recording is split "
            "between the two.") in README
    assert f"the model had trained on {seen} of its {len(test)} test clips" in CARD


def test_model_card_gives_the_saved_scores():
    for where, r in (("each clip once", FINAL), ("recordings kept whole", FINAL_WHOLE)):
        assert f"| Its own dataset, {where} | {r.clips:.0f} | {r.eer:.1f}% | {r.roc_auc:.3f} | {r.accuracy:.1f}% |" in CARD
    left = SAME.loc["Random forest, recordings kept whole, same step for both"]
    assert f"a random forest still gets {left.accuracy:.0f}% right" in CARD


def test_model_card_gives_the_scores_on_the_outside_tests():
    pytest.importorskip("av")
    from src.robust.score import spread

    clips, caught = saved("older_model_outside"), []
    for dataset, name in (("In-the-Wild", "unseen"), ("DEEP-VOICE", "third")):
        old, new = clips[clips["dataset"] == dataset].reset_index(drop=True), saved(f"robust/{name}_clips")
        assert old["clip"].equals(new["clip"]) and old["fake"].equals(new["fake"])
        fake = new["fake"] == 1
        (hit, left_alone, balanced), (_, _, balanced_now) = [
            (100 * called[fake].mean(), 100 * (~called)[~fake].mean(), 50 * (called[fake].mean() + (~called)[~fake].mean()))
            for called in (old["fake_probability"] >= 0.5, new["score"] > 0)]
        low, high = spread(new.assign(score=old["fake_probability"] - 0.5))
        assert (f"| {dataset} | {len(old):,} | {hit:.1f}% | {left_alone:.1f}% | {balanced:.1f}% | {low}% to {high}% | "
                f"{balanced_now:.1f}% |") in CARD
        caught.append(hit)
    assert "It catches {:.0f}% of the fakes in one outside test and {:.0f}% in another.".format(*caught) in CARD


def test_model_card_says_where_the_clips_come_from():
    clips, source = files(), recordings()
    real, different = clips["label"] == "real", clips["copy"] == "no"
    assert f"{(real & different).sum()} real clips and {(~real & different).sum()} AI clips" in CARD
    assert f"cut from {len(set(source[real]))} YouTube recordings" in CARD
    tool = clips["file"].str[:2]
    assert set(tool[~real & different]) == {"po", "el", "hg", "hu", "lv"}
    assert f"all {(tool == 'sp').sum()} of those clips are copies" in CARD


def test_reports_give_the_corrected_scores():
    for day in (4, 5, 6, 7):
        report = next((PROJ / "reports").glob(f"day{day}_*.md")).read_text(encoding="utf-8")
        assert f"is {FINAL.eer:.1f}%, not {FINAL.first_reported:.2f}%, and {FINAL_WHOLE.eer:.1f}% when each recording" in report
    day1 = page("reports/day1_phase1_report.md")
    assert f"the random forest still gets {SAME.accuracy['Random forest, all 303 signals']:.1f}% right" in day1
    assert f"the forest still gets {AGAIN.right:.0f} of the {AGAIN.clips:.0f} right" in day1


def test_experiment_log_is_made_from_the_saved_files():
    assert build_experiment_log(load_all()) == LOG
