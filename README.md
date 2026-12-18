# Arabic banking intent classifier

Detects what a customer wants (one of 77 banking intents, such as "card arrival" or "exchange rate")
from a short message in Modern Standard Arabic or a dialect, and measures how much accuracy is lost
when the dialect was not in the training data.

Two models share one interface:

- **TF-IDF baseline**: character n-grams (2 to 5) with logistic regression.
- **AraBERT**: `aubmindlab/bert-base-arabertv02` fine-tuned with a plain PyTorch training loop.

A FastAPI service serves either model.

## Results

Accuracy on the ArBanking77 test sets. Training used the Modern Standard Arabic (MSA) and Palestinian
training file, so Saudi, Moroccan and Tunisian are dialects the models never saw.

| Model | MSA | Palestinian | Saudi | Moroccan | Tunisian | seen mean | unseen mean |
|---|---|---|---|---|---|---|---|
| TF-IDF baseline | 0.884 | 0.857 | 0.744 | 0.620 | 0.452 | 0.871 | 0.605 |
| AraBERT | 0.912 | 0.886 | 0.833 | 0.768 | 0.606 | 0.899 | 0.736 |

What this shows:

- Both models lose accuracy on dialects they did not train on. AraBERT loses about 16 points on
  average (0.899 to 0.736) and the baseline about 27, so the pretrained model transfers better.
- The loss grows with distance from the training dialects: Saudi (Gulf) is closest, Moroccan and
  Tunisian (Maghrebi) are furthest.
- Full numbers, macro F1 and the most confused intent pairs per dialect are in
  `results/metrics.json`. The training summary is in `results/training_summary.txt`
  (validation accuracy 0.878 after epoch 1, 0.925 after epoch 2).

Read these numbers carefully:

- One training run with one random seed, so differences of a point or two are not meaningful.
- The Tunisian test file has 999 messages and only 27 of the 77 intents.
- The dataset was made by translating and localising English Banking77 queries into each dialect.
  These are not messages from real customers, so real-world accuracy would likely be lower.
- The dataset authors report F1 of about 0.92 (MSA) and 0.90 (Palestinian) for their AraBERT
  model. Those are their own figures from their own setup. Mine are accuracy from the run above and
  are not a replication of theirs.

## Run it

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Training and evaluation work on a CPU;
the AraBERT run took about 100 minutes on 8 CPU cores, and evaluating both models on all five test sets about 9 minutes.

```bash
uv sync
uv run python scripts/download_data.py          # fetches the CSV files into data/
uv run arintent train-baseline                  # about 1 minute
uv run arintent train-bert --epochs 2           # downloads the base model on first use
uv run arintent evaluate                        # writes results/metrics.json and results/results.md
uv run arintent predict --model models/bert "وين بطاقتي لهسا ما وصلت"
uv run arintent serve --model models/bert       # http://127.0.0.1:8000/docs
```

API:

```bash
curl -X POST localhost:8000/predict -H "content-type: application/json" \
  -d '{"text": "بدي اعرف سعر الصرف"}'
# {"intent": "...", "confidence": 0.97, "top": [{"intent": "...", "confidence": 0.97}, ...]}
```

`GET /health` reports the model's intent count. `POST /predict/batch` takes up to 64 texts. Empty or
over-500-character input returns 422.

## Tests

```bash
uv run pytest
```

20 tests cover Arabic text normalisation, dataset loading and its error messages, the baseline, saving
and loading both model types, per-dialect evaluation, the API's validation, and the fine-tuning loop
(on a tiny BERT built in the test, so no download is needed).

## Design choices

- **Why a baseline.** Character n-grams are strong for dialect spelling variation and train in a
  minute. A transformer has to beat it to justify its cost.
- **Normalisation.** Diacritics, tatweel and digit forms are removed for both models. Only the
  baseline also merges letter variants, because the pretrained tokenizer expects the original letters.
- **Plain PyTorch loop** instead of a trainer class, with AdamW, linear warmup and decay, gradient
  clipping and no weight decay on biases and LayerNorm.
- **The dataset is not in this repository.** It is CC BY-SA 4.0, so a script downloads it from the
  authors' repository.

## Limits

- Banking domain only, 77 fixed intents, no "none of these" class, so every message gets an intent.
- Confidence scores are raw softmax outputs and are not calibrated.
- Evaluated only on the translated test sets above.
- No GPU training, no hyperparameter search, a single seed.

## Data and credit

ArBanking77, Sina Lab, Birzeit University, CC BY-SA 4.0:
[github.com/SinaLab/ArBanking77](https://github.com/SinaLab/ArBanking77). Jarrar, Abu Ayyash,
Hammouda, Khalilia, "ArBanking77: Intent Detection Neural Model and a New Dataset in Modern and
Dialectical Arabic", ArabicNLP 2023. Base model: AraBERT v02 by AUB MIND Lab.
