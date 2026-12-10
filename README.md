# Late-fusion graph models for next-visit abdominal findings — training and inference code

This repository contains the training and inference code for the six models compared in the study:
predicting the presence of 22 abdominal findings (e.g. fatty liver, renal cyst) at a patient's next health check-up
from the visits before it. Each visit contributes three kinds of information: check-up measurements, a lifestyle
questionnaire, and the findings recorded at that visit.

The patient data cannot be shared, so the repository contains code only. The data preprocessing (feature encoding and
graph construction) is not part of this repository; the code starts from a prepared data bundle whose format is
described below.

## Models

| Key | Model | Input | Seeds |
| --- | --- | --- | --- |
| `locf` | LOCF (last observation carried forward) | most recently assessed status of each finding | rule, no training |
| `lr` | Logistic regression (L2, C = 0.1, balanced class weights) | tabular features | 1 (deterministic) |
| `lightgbm` | LightGBM (300 trees, 15 leaves, depth 4, lr 0.05) | tabular features | 3 |
| `xgboost` | XGBoost (300 rounds, depth 4, eta 0.05) | tabular features | 3 |
| `gcn` | Graph convolutional fusion (GCN layers, mean pooling of visit nodes, no temporal information) | three graphs per sample | 3 |
| `gat` | Temporal graph attention fusion (GAT layers, time-decayed attention pooling of visit nodes) | three graphs per sample | 3 |

Tabular models fit one binary model per finding. Graph models encode the three graphs of a sample
(check-up, questionnaire, findings) with separate GNN encoders, pool the visit nodes of each graph, fuse the three
vectors with a learned gate (a missing modality gets weight 0) and predict all 22 findings with one multi-label head.
Reported results are the average of the predicted probabilities over the seeds (20260807, 20260808, 20260809).

Graph training recipe (both graph models): hidden size 64, 2 GNN layers, 4 attention heads (GAT), dropout 0.3,
AdamW (lr 1e-3, weight decay 1e-4), batch size 64, at most 50 epochs, early stopping on the validation loss
(patience 10), 2 warm-up epochs then cosine decay to 0.1 x lr, gradient clipping 1.0, masked BCE loss with per-finding
positive weight #negative / #positive clipped to [0.5, 10]. Details are in `src/graph_train.py` and `src/graph_model.py`.

## Installation

Python 3.10. The versions used for the reported runs are pinned in `requirements.txt`.

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data format

A data bundle is a directory with five files. `N` = number of samples, `T` = number of findings (22).
One sample is one prediction pair: the input is every visit of a patient up to an anchor visit, the target is the
findings at the following visit.

| File | Content |
| --- | --- |
| `samples.csv` | one row per sample: `sample_index` (0..N-1), `patient_index` (patient identifier), `split` (`train` / `validation` / `test`, split by patient), `is_final_visit` (1 if the target visit is the patient's last visit) |
| `labels.npz` | `y` (N, T) float32, 1 = finding present at the target visit; `mask` (N, T) float32, 1 = label available (only these cells enter the loss and the evaluation); `prev_state` (N, T) int8, status at the anchor visit, i.e. the last input visit (0 negative, >= 1 positive, < 0 unknown); `last_observed` (N, T) int8, most recently assessed status among the input visits (1 positive, 0 negative, -1 never assessed); `blocks` (T,) finding names |
| `flat_features.npy` | (N, F) float64 tabular features: the per-visit feature vector of the last input visit, the mean of the per-visit vectors over the input visits, the number of input visits, and one constant-zero column. The per-visit vector holds standardised measurements, questionnaire codes, missingness indicators, the findings status of that visit, and two time columns (years before the last input visit, visit position). |
| `graphs.pkl` | list of N dicts, one per sample: `{modality: {"state", "is_visit", "delta_t", "visit_pos", "edge_index", "present"}}` for the modalities `health`, `questionnaire`, `pathology`. `state` (n,) int64 vocabulary id of each node (0 = padding), `is_visit` (n,) float32 1 for visit nodes, `delta_t` (n,) float32 years from the node's visit to the last input visit, `visit_pos` (n,) int64 visit position, `edge_index` (2, E) int64 local node indices, `present` bool whether the modality is observed |
| `meta.json` | `{"vocab_sizes": {"health": ..., "questionnaire": ..., "pathology": ...}, ...}` |

No input carries information about the date of the target visit: all time values are measured back from the last
input visit. Keep `flat_features.npy` in float64; the reported tree models were trained on float64 inputs, and a float32
copy changes LightGBM's split points.

## Usage

```bash
# train one model (writes outputs/<model>/seed<seed>/{model.pt | model.joblib, predictions.npy, train_log.json})
python train.py --model gat --seed 20260807 --data path/to/bundle --out outputs --device cuda:0
python train.py --model xgboost --seed 20260807 --data path/to/bundle --out outputs
python train.py --model lr --data path/to/bundle --out outputs
python train.py --model locf --data path/to/bundle --out outputs

# inference with a saved model
python predict.py --checkpoint outputs/gat/seed20260807/model.pt --data path/to/bundle --out pred_gat.npy

# evaluation: macro AUROC on the final visit of each test patient (seeds averaged per model)
python evaluate.py --data path/to/bundle --pred-dir outputs --save outputs/results

# everything (all models, all seeds, then evaluation)
bash run_all.sh path/to/bundle outputs
```

Training uses the `train` split only; the `validation` split is used for early stopping of the graph models
(the tabular models use fixed hyper-parameters and ignore it). Predictions are written for every sample.

`evaluate.py` reports macro AUROC in three layers: all final-visit test pairs, pairs negative for the finding at the
anchor visit (`prev_neg`), and pairs positive at the anchor visit (`prev_pos`). Macro AUROC is the unweighted mean of
the per-finding AUROCs over the findings that have at least one positive and one negative pair in the layer.

For k-fold cross-validation, prepare one bundle per fold (with that fold's `split` column and preprocessing fitted on
that fold's training patients) and run the same commands on each bundle.

## Report annotation

The findings used as model inputs and targets were extracted from the free-text abdominal ultrasound and CT reports
with a large language model. The `annotation/` folder documents that step:

| File | Content |
| --- | --- |
| `annotation/annotation_prompt_v3.2.md` | the annotation prompt (version 3.2): assertion and negation rules, modality isolation, synonyms, output coding and severity tiers for 33 labels, and the output JSON schema |
| `annotation/annotation_definition_crosswalk.csv` | one row per label: synonyms and allowed attributes, output coding, severity tiers, coded attributes, and whether the label is one of the 22 prediction targets (`prediction_subset`) |

The prompt is the version used in the study with two kinds of edits for publication: the patient and visit identifiers
in the output example are placeholders, and example sentences that were quoted from individual reports were rewritten
(sizes, locations, sides and dates changed). Each rewritten example illustrates the same rule as the original. No other
text was changed.

## Reproducibility

Macro AUROC on the test split (final visit of each of 1,781 test patients; seeds averaged), as reported and as
obtained by re-running this repository from scratch on the same data bundle:

| Model | All (reported / rerun) | Previously negative (reported / rerun) | Previously positive (reported / rerun) |
| --- | --- | --- | --- |
| LOCF | 0.7638 / 0.7638 | 0.5000 / 0.5000 | 0.5000 / 0.5000 |
| Logistic regression | 0.8058 / 0.8058 | 0.6175 / 0.6175 | 0.5505 / 0.5505 |
| LightGBM | 0.8205 / 0.8206 | 0.6328 / 0.6327 | 0.5455 / 0.5455 |
| XGBoost | 0.8293 / 0.8293 | 0.6646 / 0.6646 | 0.6043 / 0.6043 |
| Graph convolutional fusion | 0.8289 / 0.8288 | 0.6655 / 0.6660 | 0.6448 / 0.6519 |
| Temporal graph attention fusion | 0.8461 / 0.8463 | 0.6932 / 0.6933 | 0.6328 / 0.6480 |

What is and is not bit-reproducible:

- XGBoost and LOCF reproduce the reported predictions exactly.
- Logistic regression predictions depend on the number of BLAS threads (largest difference 0.016 in a single probability,
  no change in AUROC at four decimals).
- LightGBM with several threads (`n_jobs=8`) is not bit-reproducible for findings with very few positive cases; the
  differences stay in those findings and change macro AUROC by at most 0.0001.
- The graph models are not bit-reproducible on GPU, because the scatter / index-add operations used for message passing
  and pooling are non-deterministic on CUDA, so two runs with the same seed can take different training paths
  (different early-stopping epochs). On CPU the training is deterministic. Expect differences of a few 1e-4 in the
  all-findings macro AUROC and up to about 0.015 in the previously-positive layer, which has few cases per finding.
  Loading a saved checkpoint and running `predict.py` reproduces its predictions to within 1e-6.

Run time on one NVIDIA A100 (three runs sharing a GPU): 3.5 to 8 minutes per graph-model run; under one minute per
tabular-model seed on CPU.

## Layout

```
train.py            train one model, write the model file and predictions
predict.py          inference with a saved model file
evaluate.py         macro AUROC (final visit, three layers)
run_all.sh          all models and seeds, then evaluation
src/data.py         data bundle loading
src/graph_model.py  graph models and batching
src/graph_train.py  graph training loop and recipe
src/tabular.py      LOCF, logistic regression, LightGBM, XGBoost
annotation/         report annotation prompt and label definition table
```
