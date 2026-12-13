# Sentiment Classification with Neural Language Models

Assignment 2 for AI/ML in Cybersecurity at George Mason University. 

Gian Fernandez

This project classifies movie reviews as negative (`0`) or positive (`1`)
using learned word embeddings and a small neural network. Stage 1 develops and saves
the classifier. Stage 2 evaluates that unchanged model on the released hidden test set.

## Directory

| Location | Contents |
| --- | --- |
| [`csv files/`](csv%20files/) | Training and test datasets, plus public and hidden prediction CSVs. |
| [`jupyter notebooks/`](jupyter%20notebooks/) | [Stage 1 notebook](jupyter%20notebooks/stage1_notebook.ipynb) and [Stage 2 notebook](jupyter%20notebooks/stage2_notebook.ipynb). |
| [`model_checkpoint/`](model_checkpoint/) | [Model code](model_checkpoint/model.py) and [saved checkpoint](model_checkpoint/model.pt). |
| Repository root | This README, [dependencies](requirements.txt), and [assignment instructions](assignment2_instructions.md). |

## Project files

| File | Purpose |
| --- | --- |
| `train.csv` | 240 training reviews: 60 negative and 180 positive. |
| `public_test.csv` | 400 evaluation reviews: 200 negative and 200 positive. |
| `hidden_test.csv` | 600 hidden evaluation reviews: 300 negative and 300 positive. |
| `model_checkpoint/model.py` | Text preprocessing, model architecture, checkpoint loading, and prediction command. |
| `model_checkpoint/model.pt` | Saved weights, vocabulary, decision threshold, and training metadata. |
| `public_test_predictions.csv` | Public predictions with exactly `id,predicted_label`. |
| `stage1_notebook.ipynb` | Embedding model training code, saved validation results, public evaluation, and reflection. |
| `stage2_notebook.ipynb` | Hidden test accuracy, confusion matrix, public comparison, reflection, and AI-use disclosure. |
| `hidden_test_predictions.csv` | Hidden predictions with exactly `id,predicted_label`, in the input row order. |
| `requirements.txt` | Python dependencies. |
| `assignment2_instructions.md` | Assignment requirements and submission rules. |

## How the saved model works

The model splits a review into lowercase words and converts them to vocabulary IDs.
Each word has a learned embedding containing 32 numbers. `EmbeddingBag` averages
the embeddings within each review, and a neural network with 16 ReLU hidden units
produces two sentiment scores. Softmax converts these scores to class probabilities.

The vocabulary has 8,000 entries, including `<unk>` at ID `0` for unfamiliar words.
An empty review or a review with no tokens also uses ID `0`.
The saved decision threshold is **0.90**: a review is positive when its positive-class
probability is at least 0.90; otherwise, it is negative.

`model.py` defines the architecture and prediction logic. `model.pt` supplies the
learned weights, vocabulary, and threshold. Both files are required for prediction.

## Setup

The saved model was verified with Python 3.11.4 on Windows. Run the following
PowerShell commands from the repository folder, using Python 3.11 to create the environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `.venv` is already configured, skip its creation and use its Python executable
for the remaining commands. Activating the environment is optional because these
commands specify its interpreter directly. The folder name is `.venv`, including the leading dot.

## Generate predictions

Load the saved checkpoint and generate the public prediction file:

```powershell
.\.venv\Scripts\python.exe -m model_checkpoint.model public_test.csv public_test_predictions.csv
```

This command overwrites the named output CSV without changing the checkpoint.
The input must contain `id` and `text` columns. Labels are not required for prediction,
and other input columns are ignored. The output preserves the input row order and contains:

```csv
id,predicted_label
```

Each predicted label is either `0` or `1`.

## Verified public test results

Running the prediction command with the included checkpoint reproduces
`public_test_predictions.csv` and gives these results:

| Metric | Result |
| --- | --- |
| Accuracy | 74.00% (296/400) |
| Balanced accuracy | 74.00% |
| Negative recall | 85.00% (170/200) |
| Positive recall | 63.00% (126/200) |

Rows in the confusion matrix are actual labels; columns are predicted labels.

| Actual sentiment | Predicted negative | Predicted positive |
| --- | --- | --- |
| Negative | 170 | 30 |
| Positive | 74 | 126 |

The model misses more positive reviews than negative reviews. Averaging word
embeddings loses word order, which limits its ability to interpret negation and
distinguish mixed opinions within a review.

## Recorded training settings

The included checkpoint records the following settings and development score:

| Setting | Saved value |
| --- | --- |
| Embedding dimension | 32 |
| Hidden units | 16 |
| Trainable parameters | 256,562 |
| Epochs | 20 |
| Batch size | 16 |
| Learning rate | 0.003 |
| Weight decay | 0.0001 |
| Random seed | 42 |
| Positive decision threshold | 0.90 |
| Selected validation balanced accuracy | 76.11% |

The validation score is a recorded development result used for selecting settings,
not an independent test score. Public test results are for evaluation; the assignment
prohibits using them to select models, thresholds, or training settings.

## Run the Stage 1 notebook

Launch Jupyter from the repository folder using the same environment:

```powershell
.\.venv\Scripts\python.exe -m notebook stage1_notebook.ipynb
```

Select the `.venv` Python interpreter if your notebook editor asks for a kernel,
then run the cells in order. By default, the notebook loads `model.pt`, displays
its recorded validation results and loss curve, verifies checkpoint loading,
and regenerates the public predictions and evaluation figures. It uses the same
preprocessing, architecture, and saved threshold as the prediction command.

The training code uses Adam and class-weighted cross-entropy. The negative and
positive weights are 2 and 2/3, respectively. Five stratified folds compare epoch
counts of 5, 10, 20, 30, and 40 and thresholds from 0.10 to 0.90 in steps of 0.05.
Each fold fits its own vocabulary using only its fitting reviews. Selection uses
balanced accuracy on the combined held-out predictions from `train.csv`.
The final fit uses all 240 training reviews after settings are selected.

The training branch is for Stage 1 development before the deadline. Do not run it
for Stage 2, since it overwrites the submitted checkpoint. To run it before that deadline:

```powershell
$env:TRAIN_STAGE1 = "1"
.\.venv\Scripts\python.exe -m notebook stage1_notebook.ipynb
```

Training overwrites `model_checkpoint/model.pt`. The included checkpoint does not
need retraining to generate predictions. For normal evaluation, close the training
Jupyter session and clear the variable before launching a new session:

```powershell
Remove-Item Env:TRAIN_STAGE1 -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m notebook stage1_notebook.ipynb
```

## Stage 2: Hidden Test Evaluation

Stage 2 uses the exact Stage 1 checkpoint, vocabulary, and **0.90** positive-class
threshold. Only review text is passed to the classifier. Hidden labels are used for
scoring after predictions are generated. No retraining, fine-tuning, vocabulary
fitting, or threshold adjustment is performed.

The hidden set contains 600 reviews and has no overlap with the training or public
sets by ID or exact review text. The unchanged model produces these results:

| Metric | Public test | Hidden test | Hidden minus public |
| --- | --- | --- | --- |
| Correct reviews | 296/400 | 451/600 | Different set sizes |
| Accuracy | 74.00% | 75.17% | +1.17 percentage points |
| Balanced accuracy | 74.00% | 75.17% | +1.17 percentage points |
| Negative recall | 85.00% | 80.33% | -4.67 percentage points |
| Positive recall | 63.00% | 70.00% | +7.00 percentage points |

Hidden confusion matrix, with actual labels as rows and predicted labels as columns:

| Actual sentiment | Predicted negative | Predicted positive |
| --- | --- | --- |
| Negative | 241 | 59 |
| Positive | 90 | 210 |

The hidden accuracy is slightly higher, while positive reviews remain the harder
class. The two test sets contain different reviews; these results do not represent
a change or improvement to the model.

### Run the Stage 2 notebook

From the repository folder, using the existing Stage 1 environment:

```powershell
.\.venv\Scripts\python.exe -m notebook stage2_notebook.ipynb
```

Run all cells in order. The notebook checks the Stage 1 file fingerprints, generates
the hidden predictions, reports accuracy and class metrics, plots the confusion
matrix, and compares the results with the public set. It also verifies that public
predictions match the Stage 1 prediction file and that the protected files remain unchanged.
No additional packages are required.

To generate only the hidden prediction CSV:

```powershell
.\.venv\Scripts\python.exe -m model_checkpoint.model hidden_test.csv hidden_test_predictions.csv
```

Both routes produce the same 600 predictions. The output has exactly the columns
`id,predicted_label`, labels restricted to `0` and `1`, and the original input row order.
The Stage 1 notebook and files in `model_checkpoint/` must remain unchanged after
the Stage 1 deadline.
