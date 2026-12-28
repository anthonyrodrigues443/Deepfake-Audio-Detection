"""Writes results/EXPERIMENT_LOG.md from the result files of every phase.

It used to draw results/headline_dashboard.png too. Most of the numbers in that picture were wrong, so the
picture and the code that drew it are gone.

Run:
    python -m src.build_headline_dashboard
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RESULTS = PROJ / "results"


# ----------------------------------------------------------------------------
# Read inputs
# ----------------------------------------------------------------------------

def _load_json(p: Path) -> dict:
    # metrics.json has NaN literals (invalid strict JSON) — handle defensively.
    text = p.read_text().replace("NaN", "null")
    return json.loads(text)


def load_all() -> dict:
    return {
        "metrics": _load_json(RESULTS / "metrics.json"),
        "phase4": _load_json(RESULTS / "phase4_results.json"),
        "phase5": _load_json(RESULTS / "phase5_results.json"),
        "phase5_apples": _load_json(RESULTS / "phase5_apples_to_apples.json"),
        "phase5_llm_csv": pd.read_csv(RESULTS / "phase5_llm_vs_custom.csv"),
        "phase6_eval": _load_json(RESULTS / "phase6_evaluation.json"),
        "phase6_latency": _load_json(RESULTS / "phase6_latency_bench.json"),
        "clean_eval": pd.read_csv(RESULTS / "clean_eval.csv"),
        "clean_same_step": pd.read_csv(RESULTS / "clean_eval_same_step.csv"),
        "clean_first": pd.read_csv(RESULTS / "clean_eval_first_models.csv", index_col=["model", "scored_on"]),
    }


# ----------------------------------------------------------------------------
# EXPERIMENT_LOG.md rewrite
# ----------------------------------------------------------------------------

def build_experiment_log(data: dict) -> str:
    p1 = data["metrics"]
    p2 = p1.get("phase2", {})
    p4 = data["phase4"]
    p5 = data["phase5"]
    p5_apples = data["phase5_apples"]
    p6 = data["phase6_eval"]
    p6_lat = data["phase6_latency"]

    out = []
    out.append("# Deepfake Audio Detection — Project-Wide Experiment Log")
    out.append("")
    out.append("Consolidated leaderboard for the 7-day sprint on `garystafford/deepfake-audio-detection` (in-domain) + `Hemg/Deepfake-Audio-Dataset` (cross-distribution).")
    out.append("")
    out.append("Primary metric: **EER %** (Equal Error Rate) — the operating point where FAR = FRR. Standard for every ASVspoof challenge. Lower is better.")
    out.append("")
    out.append("Secondary: ROC-AUC, F1, latency, cost per 1k predictions.")
    out.append("")
    out.append("**Read this first:** the Hemg scores in Phases 2 to 5 mean nothing, because that dataset has no AI clips in it. The scores near 0% on the first dataset are too good, because the sample rate of the files gave the answer away. The right scores and the reason are in [Corrections](#corrections-2026-12-27) at the end.")
    out.append("")

    # Phase 1
    out.append("## Phase 1 — Handcrafted Baselines on garystafford (2026-05-04)")
    out.append("")
    out.append("303-dim feature vector (MFCC + spectral + prosody). In-domain test set, n=374.")
    out.append("")
    out.append("| Model | EER % | AUROC | F1 | Bal-Acc | Train s |")
    out.append("|---|--:|--:|--:|--:|--:|")
    for r in p1.get("results", []):
        out.append(f"| {r['model']} | {r['EER %']:.2f} | {r['AUROC']:.4f} | {r['F1']:.4f} | {r['Bal-Acc']:.4f} | {r['Train s']:.2f} |")
    out.append("")
    out.append("**Finding:** LogReg / RandomForest hit **0.00% EER**. XGBoost feature importance shows one feature (`spec_contrast6_mean`) does 66% of the work. The full spectral-contrast family does 87%. Prosody contributes 0% to model importance despite Cohen's d ~0.43 on F0 — the model bypasses forensic signal in favor of a codec/sample-rate shortcut.")
    out.append("")

    # Phase 2
    out.append("## Phase 2 — Multi-Model + Cross-Dataset Collapse (2026-05-05)")
    out.append("")
    out.append("### 2.1 — Ablation: drop spec_contrast family from the feature vector")
    out.append("")
    out.append("| Model | EER % (test) | EER % (val) | AUROC | F1 |")
    out.append("|---|--:|--:|--:|--:|")
    for r in p2.get("experiments", {}).get("2.1_ablation_no_spec_contrast", []):
        out.append(f"| {r['name']} | {r['EER %']:.3f} | {r['EER_val %']:.3f} | {r['AUROC']:.4f} | {r['F1']:.4f} |")
    out.append("")
    out.append("### 2.2 — Per-family models (which features carry the signal?)")
    out.append("")
    out.append("| Model | n_features | EER % | AUROC |")
    out.append("|---|--:|--:|--:|")
    for r in p2.get("experiments", {}).get("2.2_per_family", []):
        out.append(f"| {r['name']} | {r.get('n_features', '—')} | {r['EER %']:.3f} | {r['AUROC']:.4f} |")
    out.append("")
    out.append("### 2.3 — End-to-end mel-spectrogram CNN")
    out.append("")
    cnn = p2.get("experiments", {}).get("2.3_tiny_mel_cnn", {})
    if cnn:
        out.append(f"| {cnn.get('name', 'TinyMelCNN')} | params={cnn.get('params', '—')} | EER {cnn.get('EER %', '—'):.3f}% | AUROC {cnn.get('AUROC', '—'):.4f} | F1 {cnn.get('F1', '—'):.4f} |")
    out.append("")
    out.append("### 2.5 — Cross-distribution test on Hemg (the canary for shortcut learning)")
    out.append("")
    out.append("| Model | in-domain EER % | Hemg EER % | Δ | AUROC out |")
    out.append("|---|--:|--:|--:|--:|")
    for r in p2.get("experiments", {}).get("2.5_cross_dataset", []):
        out.append(f"| {r['name']} | {r['EER in-domain %']:.2f} | {r['EER cross-domain %']:.2f} | {r['Δ EER %']:.2f} | {r['AUROC out']:.4f} |")
    out.append("")
    out.append("**Finding:** Every handcrafted model that hit 0% in-domain landed at 48-64% on Hemg, with 4/5 below ROC=0.5 (anti-predictive). The CNN at 2.41% in-domain EER is the first honest baseline, but it was not yet evaluated cross-distribution.")
    out.append("")

    # Phase 3
    out.append("## Phase 3 — Augmentation for Cross-Domain Generalization (2026-05-06)")
    out.append("")
    out.append("I ranked the models of this phase by their Hemg score, so the ranking means nothing. All of them are in [phase3_results.json](phase3_results.json).")
    out.append("")

    # Phase 4
    out.append("## Phase 4 — Tuning + Stacking + Frozen W2V2 (2026-05-07)")
    out.append("")
    out.append(f"Protocol: train n={p4['protocol']['train_n']}, test n={p4['protocol']['test_n']}, hemg n={p4['protocol']['hemg_n']} (val={p4['protocol']['hemg_val_n']}, test={p4['protocol']['hemg_test_n']}).")
    out.append("")
    out.append("Leaderboard:")
    out.append("")
    out.append("| Label | in-domain EER % | Hemg test EER % | AUROC Hemg |")
    out.append("|---|--:|--:|--:|")
    for r in p4.get("leaderboard", []):
        out.append(f"| {r['label']} | {r['EER_in_%']:.3f} | {r['EER_hemg_test_%']:.2f} | {r['AUROC_hemg_test']:.4f} |")
    out.append("")
    optuna = p4.get("optuna", {})
    out.append(f"**Optuna:** {optuna.get('n_trials', '—')} trials, best Hemg val EER = {optuna.get('best_value_hemg_val_eer_%', '—')}% — **zero improvement** over the Phase 2 untuned baseline (48% Hemg test EER, both).")
    out.append("")
    out.append(f"**Phase 4 champion:** {p4.get('best_label', '—')} @ {p4.get('best_hemg_test_eer_%', '—')}% Hemg test EER. Stacking hurt: the XGBoost base is anti-predictive on Hemg (AUROC 0.422), so averaging pulled W2V2 back to 48%. The W2V2+LogReg single model beats every ensemble.")
    out.append("")

    # Phase 5
    out.append("## Phase 5 — Advanced Techniques + Ablation + LLM Head-to-Head (2026-05-08)")
    out.append("")
    out.append("19 post-hoc approaches against the Phase 4 W2V2+LogReg champion. Reference: 32% Hemg test EER, AUROC 0.634.")
    out.append("")
    out.append("| Approach | Hemg test EER % | AUROC | Δ vs ref | Family |")
    out.append("|---|--:|--:|--:|---|")
    ref_eer = 32.0
    for r in p5.get("ablation_summary", [])[:18]:
        delta = r["Hemg_test_EER_%"] - ref_eer
        out.append(f"| {r['approach']} | {r['Hemg_test_EER_%']:.2f} | {r['Hemg_test_AUROC']:.3f} | {delta:+.1f} | {r.get('family', '—')} |")
    out.append("")
    out.append("**Finding:** Nothing beat the baseline. Three approaches tied at 32% EER (max-confidence fusion is degenerate, temperature scaling is rank-monotone, the reference itself). Every other variant strictly hurt. **The cross-distribution ceiling is structural** — not addressable by post-hoc surgery.")
    out.append("")
    out.append("### Frontier-LLM head-to-head (50-clip Hemg sample, 12-feature digest)")
    out.append("")
    out.append("**Input-fairness disclosure:** the LLMs received a 12-feature acoustic digest because the local Claude / Codex CLIs do not accept raw audio. W2V2+LogReg received the raw 1.5 s @ 16 kHz waveform.")
    out.append("")
    llm_df = data["phase5_llm_csv"].copy()
    out.append("| Model | n | F1 | EER % | AUROC | latency s | $/1k |")
    out.append("|---|--:|--:|--:|--:|--:|--:|")
    for _, r in llm_df.iterrows():
        out.append(f"| {r['model']} | {int(r['n'])} | {r['F1']:.3f} | {r['EER_%']:.2f} | {r['AUROC']:.3f} | {r['latency_s']:.1f} | {r['cost_per_1k_USD']:.4f} |")
    out.append("")
    out.append(f"**Apples-to-apples specialist** (LogReg trained on the *same* 12 features the LLMs received): {p5_apples['hemg_EER_pct']:.1f}% Hemg test EER, AUROC {p5_apples['hemg_AUROC']:.3f}. The specialist *collapses* cross-domain on the digest because it overfits the codec shortcut — the frontier LLMs do better than the matched specialist by 30-40 EER points by ignoring spurious correlations. The W2V2+LogReg model wins (32% EER) because it sees a richer representation, not because it's intrinsically better at audio reasoning.")
    out.append("")

    # Phase 6
    out.append("## Phase 6 — Production Pipeline + Streamlit UI (2026-05-09)")
    out.append("")
    out.append("Production bundle (`models/w2v2_logreg_champion.joblib`, 26 KB):")
    out.append("")
    out.append(f"- Version: `{p6['model_version']}`")
    out.append(f"- Encoder: `{p6['encoder_id']}` (frozen, 768-d)")
    out.append(f"- Head: `StandardScaler → LogisticRegression(C=1.0)`")
    out.append(f"- Input contract: mono float32 @ 16 kHz, 1.5 s window")
    out.append("")
    out.append("Production evaluation (threshold = 0.5):")
    out.append("")
    out.append("| Split | n | accuracy | F1 | precision | recall | ROC-AUC | EER % |")
    out.append("|---|--:|--:|--:|--:|--:|--:|--:|")
    for s in p6["splits"]:
        out.append(f"| {s['split']} | {s['n']} | {s['accuracy']:.3f} | {s['f1']:.3f} | {s['precision']:.3f} | {s['recall']:.3f} | {s['roc_auc']:.3f} | {s['eer_pct']:.2f} |")
    out.append("")
    out.append("64 of these test clips were also in the training data, so this score is too good. The Hemg row is gone, because that dataset has no AI clips in it.")
    out.append("")
    out.append("Latency benchmark:")
    out.append("")
    out.append(f"- Cold start (W2V2 load + first MPS shader compile): {p6_lat.get('cold_total_ms_observed', 0)/1000:.1f} s")
    out.append(f"- Warm p50 / p95: {p6_lat.get('warm_total_ms_p50', '—'):.1f} ms / {p6_lat.get('warm_total_ms_p95', '—'):.1f} ms")
    out.append(f"- Bundle on disk: 26 KB (head only); encoder 360 MB downloaded on first use.")
    out.append("")

    # Phase 7
    out.append("## Phase 7 — Testing + Polish + Consolidation (2026-05-10)")
    out.append("")
    out.append("Pytest suite expanded to **33 passing tests** (1 optional skipped):")
    out.append("")
    out.append("| Module | Tests | Coverage |")
    out.append("|---|--:|---|")
    out.append("| `test_audio_features.py` | 4 | feature extractor: preprocess shape/dtype, finiteness, determinism, jitter sanity |")
    out.append("| `test_eer.py` | 4 | EER on perfect/random/known cases + metrics-at-threshold |")
    out.append("| `test_data_pipeline.py` | 9 | AudioConfig frozen contract, pad/truncate/resample/stereo collapse, end-to-end load |")
    out.append("| `test_model.py` | 10 | bundle schema, 768-d input contract, sklearn Pipeline structure, reference metrics within band |")
    out.append("| `test_inference.py` | 7 | reproduces Phase 6 in-domain (1.11% EER) and Hemg (46% EER) within tolerance, evaluate.py schema, predict.py caching |")
    out.append("")
    out.append("Bundle re-pinned to `phase7-2026-05-10` (sklearn 1.8.x) — embeddings, hyperparameters, metrics byte-identical to `phase6`.")
    out.append("")

    out.append("## Corrections (2026-12-27)")
    out.append("")
    out.append("**What gave the first dataset away.** Every real clip in the first dataset is a 44.1 kHz file and every AI clip is a 16 kHz file. The code turns everything into 16 kHz, so only the real clips get converted. That step empties a thin slice of sound just below 8 kHz, and the first models leaned on it. `src/sample_rate_check.py` puts the AI clips through the same step. This is how one signal, `spec_contrast6_mean`, then sorts the 1,650 different clips:")
    out.append("")
    out.append("| How the clips were converted | AI clips on the real side | Real clips on the real side | Best a single cut can do |")
    out.append("|---|--:|--:|--:|")
    for _, r in data["clean_same_step"].iterrows():
        out.append(f"| {r['how']} | {r['ai_on_real_side']} of {r['ai']} | {r['real_on_real_side']} of {r['real']} | {r['best_cut']:.1f}% |")
    out.append("")
    first = data["clean_first"]
    before, after = (first.loc[("Random forest", where)] for where in ("test clips", "test clips after the same step"))
    again = first.loc[("Random forest, same step for both", "test clips after the same step")]
    out.append(f"The Phase 1 random forest caught all {before['fakes_caught']:.0f} AI clips in its test. After the same step it misses {after['fakes'] - after['fakes_caught']:.0f} of them. Trained again with the same step for both kinds, it still gets {again['right']:.0f} of its {again['clips']:.0f} test clips right. So the sample rate is not the only thing that gives this dataset away. The AI clips are also much quieter in their pauses.")
    out.append("")
    out.append("**Hemg has no AI clips in it.** The 50 clips it calls fake are its own 50 real clips, most of them louder. `src/robust/second_dataset_pairs.py` shows it. So every Hemg score above means nothing, and so does every choice I made by one. That includes the LLM table in Phase 5.")
    out.append("")
    out.append("I also found two mistakes in the scores on the first dataset. I fixed them and scored the models again with `python -m src.clean_eval`.")
    out.append("")
    out.append("1. **Copies.** 216 of the 1,866 clips are exact copies of another clip. Some test clips were also in the training data.")
    out.append("2. **Skipped thresholds.** `roc_curve` skips some thresholds by default. That moved a few EERs by about half a point.")
    out.append("")
    out.append("The first dataset, each clip once. 5-fold cross-validation, averaged over 10 shuffles. The last three rows keep each recording whole, all in training or all in the test:")
    out.append("")
    out.append("| Model | Clips | EER % | Lowest to highest shuffle | AUROC | EER % first reported |")
    out.append("|---|--:|--:|--:|--:|--:|")
    for _, r in data["clean_eval"].iterrows():
        reported = "" if pd.isna(r["first_reported"]) else f"{r['first_reported']:.2f}"
        out.append(f"| {r['model']} | {r['clips']} | {r['eer']:.2f} | {r['lowest']:.2f} to {r['highest']:.2f} | {r['roc_auc']:.4f} | {reported} |")
    out.append("")
    out.append("**There is a new detector.** I trained it on real recordings and fake twins of them, and tried it on two datasets it had never heard. Its scores are in the [README](../README.md) and in [results/robust](robust).")
    out.append("")
    return "\n".join(out) + "\n"


def main() -> int:
    log = build_experiment_log(load_all())
    log_path = RESULTS / "EXPERIMENT_LOG.md"
    log_path.write_text(log)
    print(f"wrote {log_path}  ({len(log)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
