---
name: models
description: Read this file before you change or add a model, give the user a choice of models, or change a model revision, the features, the voice detector, the cut of long speech or the beam search.
metadata:
  type: project
---

## The models

- The acoustic model is `speech-uk/w2v-bert-v6`, pinned by `acoustic.MODEL_REVISION`. The author publishes better checkpoints in the same repository. The CPU runs `onnx/model.int8.onnx`, and a GPU runs `model.safetensors` in PyTorch with bf16. The author measured the same accuracy for both. No ONNX file for a GPU exists.
- The voice detector is `speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en`, pinned by `detector.DETECTOR_REVISION`. A retrained detector moves the ends of the speech. It runs on the CPU in both images.
- The language model is the word 4-gram KenLM `lm-wiki` of the model repository, with 64 beams. The weight, the word bonus and the unknown-word score are not the values of the author (0.4, 0 and -10). On a recorded meeting, those values lost 14 words of 100, and the values of `decoder.py` lose 8. Greedy decoding also loses 8 there, but it is clearly worse on the files below: 6.7 / 9.6 / 8.4.
- The code of the author's Space has no license, so this project does not copy it. `decoder.py` adapts `lm/decode_lm.py` of the model repository, which has the Apache-2.0 license. Keep that notice in its docstring and the file `LICENSES/Apache-2.0.txt`.

## The settings of the beam search belong to one model

- `LANGUAGE_WEIGHT`, `WORD_BONUS` and `UNKNOWN_WORD_SCORE` of `decoder.py` fit only `speech-uk/w2v-bert-v6` with the language model `lm-wiki`. If you replace one of these two models, or take a new checkpoint, tune the three values again.
- Tune the values on read speech and on live speech. A weight that is too strong lowers the error rate of read speech, but it drops short words of live speech. The 90 FLEURS files do not show this fault. A recorded meeting shows it.
- If the server gets a choice of models, keep these values for each model apart. The choice of a model selects its own weight, word bonus and unknown-word score. No common constant and no common environment variable holds one value for all models. Do not give a new model the values of another model.
- The other values that fit one model follow the same rule: the longest span of speech, the features, the word pieces and the languages.

## Accuracy

- Judge a change by the word error rate, not by equal texts. The int8 model is very sensitive: noise of 0.00001 in the features changed the text in 25 of 51 runs, and the error rate stayed the same.
- The reference is 90 files with sentences of the FLEURS test set: 30 Ukrainian, 30 Russian, and 30 with one sentence of each language. The word error rate in percent, as uk / ru / mixed:
  - this server on the CPU: 4.5 / 7.1 / 6.0
  - this server on a GPU: 4.5 / 6.8 / 5.9
  - the app of the author on the CPU: 5.1 / 7.0 / 6.3
- A difference below 1 point is noise with 90 files.
- `features.py` replaces the package `asr_features`, which exists only for Linux on x86-64 and not on PyPI. The largest difference on real speech was 0.00003. On a pure tone it is larger (0.002), because `asr_features` calculates the almost empty bands with less precision.
- `detector.py` gave the same spans of speech as the code of the author in 91 of 91 files.
- A clip longer than 45 s loses accuracy, because the model learned from shorter clips. So the detector cuts speech at 30 s in its quietest half second.
- A Russian sentence can come out in Ukrainian spelling. This is an error of the model.
