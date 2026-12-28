# Model card: the older model (May 2026)

This card is about my older model. `python -m src.predict` runs it, after `python -m src.train` has made its file. To check a clip, use the new detector instead, with `python -m src.robust.check clip.wav` or the app (`streamlit run app.py`). The [README](../README.md) says how well that one does and where it fails.

The older model tries to tell if the voice in a short clip is real or AI. It does well on the dataset it was trained on, but not on other recordings. It catches 44% of the fakes in one outside test and 12% in another.

## What it is

- `facebook/wav2vec2-base`, a speech model that I did not retrain. Its output is averaged into 768 numbers per clip.
- A `StandardScaler` and a logistic regression (`C=1.0`) read those numbers. That is the only part I trained. It has 768 weights and one bias.
- The trained part is saved as `models/w2v2_logreg_champion.joblib`, about 26 KB. The file is not in the repo. `python -m src.train` makes it from the saved features.
- It takes mono sound at 16 kHz and only uses the first 1.5 seconds. Shorter clips are filled up with silence.
- It gives a number from 0 to 1. Higher means more likely AI.

I picked this model in May 2026 by its error on a second dataset. That dataset has no AI clips in it, so the choice means nothing. The app ran on this model until December 2026. Now it runs the new detector.

## Scores

| Tested on | Clips | EER | ROC-AUC | Right |
|---|---:|---:|---:|---:|
| Its own dataset, each clip once | 606 | 2.2% | 0.995 | 97.8% |
| Its own dataset, recordings kept whole | 606 | 4.2% | 0.989 | 95.6% |

EER is the error rate at the cut-off where the model misses AI clips as often as it blames real ones. Lower is better, and 50% is guessing.

Both rows use 5-fold cross-validation, averaged over 10 shuffles. Many clips are cut from the same recording. The second row keeps each recording whole, all in training or all in the test, so it is the fairer number. `python -m src.clean_eval` makes both.

The saved file is a little different. It is trained on the 500 clips I picked in May, and some of those are copies.

In December 2026 I also ran that file on the two outside tests of the new detector, the way the app ran it:

| Outside test | Clips | Fakes caught | Real voices left alone | Balanced accuracy | 95% range | New detector |
|---|---:|---:|---:|---:|---:|---:|
| In-the-Wild | 3,973 | 44.0% | 89.3% | 66.7% | 57.6% to 75.2% | 96.7% |
| DEEP-VOICE | 5,053 | 11.5% | 96.3% | 53.9% | 51.4% to 56.8% | 85.8% |

Balanced accuracy is the average of the two columns before it, and 50% is guessing. The last column is the balanced accuracy of the new detector on the same clips. `python -m scripts.older_model_outside` makes this table.

## Training data

- The clips come from [garystafford/deepfake-audio-detection](https://huggingface.co/datasets/garystafford/deepfake-audio-detection). It has 1,866 clips in English, 933 real and 933 AI.
- 216 of them are exact copies of another clip. Without copies there are 930 real clips and 720 AI clips.
- All the real clips were cut from 14 YouTube recordings. The AI clips came from Amazon Polly, ElevenLabs, Kokoro, Hume and Luvvoice. The dataset names Speechify too, but all 211 of those clips are copies of other AI clips.
- Every real clip is a 44.1 kHz file and every AI clip is a 16 kHz file. I turn everything into 16 kHz, so only the real clips get converted. That step empties a thin slice of sound just below 8 kHz. My first models leaned on it, and the [README](../README.md#how-i-found-the-false-score) shows the test.
- In May I picked 500 training clips and 180 test clips from the same rows. 57 test clips were the very same rows, and 7 more were exact copies. So the model had trained on 64 of its 180 test clips. The 1.11% EER I first reported comes from that test.

In May I also tested on [Hemg/Deepfake-Audio-Dataset](https://huggingface.co/datasets/Hemg/Deepfake-Audio-Dataset). Every score from there is void. Its 50 "fakes" are its own 50 real clips, most of them louder. `src/robust/second_dataset_pairs.py` shows it.

## What it must not be used for

- Do not use it to decide if a real recording is fake.
- Do not use it as evidence, in court or anywhere else.
- Do not use it for any decision about a person, such as blocking a caller or checking who someone is.

It is fine for learning. It shows how easy a good score on one dataset can be.

## Limits

- I do not know what this model listens for. It was trained on the same files as my first models, and I have not tested if it leans on the sample rate too.
- The sample rate is not the only thing that gives this dataset away. With the same step for both kinds and each recording kept whole, a random forest still gets 94% right. One part of it is the loudness. The AI clips are much quieter in their pauses, and one cut on that alone gets 88% balanced accuracy.
- It only hears the first 1.5 seconds. For longer clips you would have to cut them up and score each part.
- It was only trained on English.
- I have not tested what happens when someone tries to fool it on purpose.

## The LLM comparison

In May I said this model beats Claude Opus. That claim is void, because all the clips I compared them on came from the second dataset.

## Speed

I measured this in May 2026 on a Mac with Apple Silicon.

| | |
|---|--:|
| First clip, with loading wav2vec2 | about 6.1 s |
| Every clip after that, middle value | 15.2 ms |
| Every clip after that, 95th percentile | 17.1 ms |
| wav2vec2 download, first time only | about 360 MB |

## Versions

- `phase6-2026-05-09`: the first saved model.
- `phase7-2026-05-10`: the same model, saved again with a newer scikit-learn.
- December 2026: the model did not change, but its scores did. I took the copies out, used every threshold and dropped the second dataset.

## Contact

Open an issue at <https://github.com/anthonyrodrigues443/Deepfake-Audio-Detection/issues>.
