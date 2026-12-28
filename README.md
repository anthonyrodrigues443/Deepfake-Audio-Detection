# Deepfake Audio Detection

**Is this voice a real person or a machine?** Give it an audio file and it tells you.

**My first model was perfect, and that was the problem.** It got all 374 test clips right. So I looked for what it had really learned. Every real clip in the data was a 44.1 kHz file and every AI clip was a 16 kHz file, and the model leaned on that. When I saved the AI test clips at 44.1 kHz too, the same model missed 120 of 187, up from 0.

**So I made a fake twin of every real recording.** Same person, same words, same room, re-made by a vocoder, the last step of a voice generator. Between the two, the only thing left to learn is the trace of the machine.

| Test clips it had never heard | Count | Old shortcut | This detector |
|---|---:|---:|---:|
| [In-the-Wild](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild), part 1 of 8: internet clips of 53 public figures | 3,973 | 56.7% | **96.7%** |
| [DEEP-VOICE](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/DeepVoice), one person's voice turned into another's | 5,053 | 39.4% | **85.8%** |

These are balanced accuracy: the average of the share of fakes caught and the share of real voices left alone. 50% is guessing. I froze the detector before I ran either test. Its equal error rate is 3.1% and 5.4%. The old shortcut is one cut on the signal my first models leaned on.

**Limits.** It misses about 1 in 4 of the DEEP-VOICE fakes, and it flags 15% of the real In-the-Wild clips of two seconds or less. Neither test has voice tools from 2024 or later. [All limits](#limits)

## Try it

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
python -m src.robust.downloads xls-r-300m speecht5_hifigan vocos-mel-24khz   # 1.4 GB, once
python -m src.robust.check clip.wav
streamlit run app.py   # the same check in your browser
```

Above 0 means machine. These are clips 2121 and 990 of In-the-Wild, both Barack Obama:

```
person   -1.02  real.flac
machine  +0.55  fake.flac
```

Give it at least two seconds of speech. It listens to 15 seconds at most. A silent file comes out as `machine` on the command line, and the app gives it no verdict.

## How it works

1. **The same treatment for every clip.** Each file becomes 16 kHz mono, keeps 80 to 7,000 Hz, gets the same loudness and loses its long pauses. That takes the sample-rate clue away.
2. **Fake twins.** Two small vocoders, HiFi-GAN and UnivNet, re-make every real training clip. Others do this too ([Wang and Yamagishi](https://arxiv.org/abs/2309.06014), [Garg and others](https://arxiv.org/abs/2502.05674)). With noise and compression added, the best of 77 simple signals gets 76% balanced accuracy on my first dataset, but only 58% on real clips and their twins.
3. **A check against itself.** Every new clip is re-made too, by HiFi-GAN and Vocos. The detector looks at how much it changes, and real voices tend to change more.

A ready-made speech model, [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m), turns the clip and its two copies into numbers. I only trained a small linear head on top, with 834 real clips, their 1,668 twins and 468 clips from Amazon Polly, ElevenLabs, Hume, Kokoro and Luvvoice.

## What made the difference

| This speech model, trained on | In-the-Wild | DEEP-VOICE |
|---|---:|---:|
| My first dataset | 68.5% | 63.6% |
| Plus real voices from LibriSpeech | 63.2% | 54.8% |
| **Plus a fake twin of every real clip** | **94.7%** | **84.9%** |
| Plus the check against itself | 96.7% | 85.8% |

Balanced accuracy again. On each test I scored the last row, the finished detector, first.

## How I found the false score

1. I took out 216 copies and looked at what the model used. One cut on one signal, spectral contrast just below 8 kHz, sorts 1,646 of the 1,650 clips that are left.
2. My code turns everything into 16 kHz, so only the real clips got converted. That empties a thin slice of sound just below 8 kHz.
3. I gave the AI clips the same step. Almost all of them landed on the real side of that cut, and the model, a random forest, missed 120 of 187. My other perfect model, a logistic regression, missed 41.
4. Trained again with the same step for both kinds, the forest still got 366 of 374 right. There were more clues. The AI clips are also much quieter in their pauses.

![Two bar charts of one signal for 1,650 clips. Before, AI clips and real clips are on two sides of the cut. After, 716 of the 720 AI clips are on the real side too.](results/clean_eval.png)

## How I tested the new one

- **Frozen first.** I compared 400 settings on 37 exams from training data. I committed the detector and its cut-off ([`7f810c6`](https://github.com/anthonyrodrigues443/Deepfake-Audio-Detection/commit/7f810c6)) before I scored either test. One code fix in between changed none of the 64 verdicts I checked.
- **No test clip in training.** I looked for copies and found none.
- **One dataset thrown out.** The 50 "fakes" in my second dataset from May are its own 50 real clips, most of them louder. DEEP-VOICE has 14 such copies too. Without them its score is still 85.8%.

| More scores | In-the-Wild | DEEP-VOICE |
|---|---:|---:|
| Fakes caught | 98.2% | 73.3% |
| Real voices left alone | 95.2% | 98.2% |
| Balanced accuracy, 95% range | 95.2% to 97.7% | 80.4% to 90.2% |
| Plain share right | 96.3% | 76.4% |

## Limits

- **Few voices.** DEEP-VOICE has only 8 people, so its score is rough. The detector catches 42% of the fakes in Trump's voice, but 96% in Ryan Gosling's.
- **Short clips.** It flagged 97 of 647 real In-the-Wild clips of two seconds or less, but 24 of 1,866 longer ones.
- **Some old recordings.** It flagged 12 of 20 real clips of Malcolm X.
- **Voice tools from 2024 on.** In my own exams, on clean clips, it got 94% balanced accuracy with one speech tool left out of training, but 68% with all five and the rest of my first dataset left out.
- **Plain share right.** Calling every DEEP-VOICE clip a fake would get 87.6% right, more than my 76.4%, but only 50% balanced accuracy.
- **Easy clues in the tests.** With the answers in hand, the best simple signal gets 88% balanced accuracy on In-the-Wild and 80% on DEEP-VOICE.
- **Compared with others.** 22 of 78 systems on the [public list](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild/tree/main/submissions) for In-the-Wild beat my 3.1% equal error rate in December 2026, on all 8 parts.
- **Not tested.** Phone calls, and any language but English.

Do not use a verdict as proof against anyone.

## What I corrected from May

- I reported a 1.11% equal error rate for my older model, but 64 of its 180 test clips were also in training. It is 2.2%, or 4.2% when no recording is split between the two.
- Every score on the second dataset is void.
- The notebooks, my daily log in `reports/` and the old files in `results/` still show the old scores. The right ones are in [results/clean_eval.csv](results/clean_eval.csv).

## Check my numbers

```bash
python -m src.robust.downloads garystafford in-the-wild deep-voice   # 1.4 GB
python -m src.robust.score unseen third        # both tests, under an hour on an M5 Mac
python -m src.robust.old_rule                  # the old shortcut
python -m src.clean_eval                       # the older models
python -m src.train                            # makes the older model, which its tests need
pytest tests/                                  # checks this page and the app too
```

`python -m src.robust.rebuild --train` trains the detector again (3.4 GB, about 2 hours). The file lists its downloads. I only ran it step by step. The scripts for the other numbers are in `src/robust/` and `scripts/`.

**Training data:** [garystafford/deepfake-audio-detection](https://huggingface.co/datasets/garystafford/deepfake-audio-detection) and [LibriSpeech](https://www.openslr.org/12), both CC BY 4.0.
