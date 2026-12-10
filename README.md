# Movie Review Sentiment Classification

Stage 1 of Assignment 2. 

Labels are `0 = negative` and `1 = positive`.

The model learns a 32-number embedding for each word, averages the embeddings in a review,
and passes the result through 16 ReLU units and a two-class output layer.
This uses the word embeddings from Lecture 8 and feedforward networks from Lecture 5.
The vocabulary contains 8,000 entries, including `<unk>` for unfamiliar words.
No pretrained model download or GPU is needed.

The saved model was trained for 20 epochs. It predicts positive when the positive-class
probability is at least 0.90, otherwise it predicts negative. Both settings were selected
using held-out predictions from the training data.

## Files

| File | Purpose |
| --- | --- |
| `stage1_notebook.ipynb` | S1–S6 explanations, training code, validation results, and public evaluation. |
| `requirements.txt` | Python dependencies. |
| `model_checkpoint/model.py` | Tokenization, neural architecture, checkpoint loader, and prediction command. |
| `model_checkpoint/model.pt` | Learned weights, vocabulary, threshold, training settings, and validation results. |
| `public_test_predictions.csv` | Exactly `id,predicted_label`, in the original public-test order. |
| `train.csv`, `public_test.csv` | Original supplied data, unchanged. |

## How `model.py` works

The model turns a review's words into small lists of numbers called word embeddings.
During training, it adjusts these numbers and the classifier's weights using reviews with known
positive or negative labels. This teaches it patterns associated with each sentiment.

To predict a new review, it looks up the learned embeddings and averages them into one vector
representing the review. A small neural network uses that vector to estimate a positive-review
probability. A value of at least 0.90 produces a positive label (`1`); a lower value produces a
negative label (`0`). Unfamiliar words use a shared `<unk>` embedding.

The notebook handles training and validation. Running `model.py` from the terminal loads the
saved model from `model.pt`, reads the input reviews, and writes their predicted labels to a CSV.
Averaging keeps the model simple, but it loses word order and can miss phrases such as negation.

## Run the notebook

Use Python 3.11 or newer. From the repository folder on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook stage1_notebook.ipynb
```


Run the notebook cells in order. It loads the included checkpoint by default, displays the
recorded training-only validation results, and regenerates public predictions without retraining.
The exact training versions are pinned in `requirements.txt`; the notebook tools use version ranges.

## Predict without retraining

Using the same Python environment:

```powershell
.\.venv\Scripts\python.exe -m model_checkpoint.model public_test.csv public_test_predictions.csv
```

The input only needs `id` and `text` columns; labels are not needed for prediction.
The saved vocabulary, neural weights, and 0.90 threshold are loaded together from `model.pt`.
For Stage 2, the command can use `hidden_test.csv` and `hidden_test_predictions.csv`.
Keep both checkpoint files and use the exact Stage 1 model. Do not retrain or modify it after the deadline.

## Training

The notebook contains the complete training pipeline. Class-weighted cross-entropy handles
the 180-positive/60-negative training split. Five-fold stratified validation uses only `train.csv`
to select the number of epochs and decision threshold. Each fold builds its own vocabulary.
Words absent from that vocabulary map to a learned `<unk>` entry.

Training uses Adam, learning rate 0.003, batch size 16, L2 weight decay 0.0001, and seed 42.
Each negative example has loss weight 2 and each positive example has weight 2/3.
The validation score is balanced accuracy: the average recall of the two classes.

To reproduce training, set this variable before starting Jupyter:

```powershell
$env:TRAIN_STAGE1 = "1"
.\.venv\Scripts\python.exe -m notebook stage1_notebook.ipynb
```


Retraining overwrites the checkpoint. For normal evaluation, close that Jupyter session,
clear the variable (`Remove-Item Env:TRAIN_STAGE1` on Windows), and launch a new session.
Seed 42 is fixed. The checkpoint records the package versions used for training.

## Results

| Metric | Result |
| --- | --- |
| Training-only validation balanced accuracy | 76.11% |
| Selected training duration | 20 epochs |
| Selected positive decision threshold | 0.90 |
| Public accuracy | 74.00% (296/400) |
| Public negative recall | 85.00% (170/200) |
| Public positive recall | 63.00% (126/200) |

The model still makes more errors on positive reviews. Averaging word embeddings loses word order
and can confuse negative plot details with a negative opinion.

Public results are used for evaluation and error discussion only. They do not select training
settings. Validation balanced accuracy is a development score used for selection, not an independent test.

Both files in `model_checkpoint/` are needed: `model.py` defines the model and preprocessing,
while `model.pt` stores its learned state and settings.

