# GenDollar

[![Tests](https://github.com/vili179/gendollar-analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/vili179/gendollar-analysis/actions/workflows/tests.yml)

GenDollar predicts whether a person earns more than $50K, using 45,222 records from the 1994 US census. For women, the first model, a logistic regression, was 91% accurate. It still missed 60% of the women who earn that much.

It was then compared with two other models, gradient boosting and a small PyTorch network. Both found 49% of those women instead of 40%. For boosting, the recommended model, most of the gain came from predicting >50K for more women, not from ranking them better.

![Women's model on the test set: accuracy 91.4%, always guessing the lower class 88.6%, recall for high earners 40.4%](docs/women-results.svg)

## Results

| Group | Test rows | Accuracy | Always guess <=50K | Recall for >50K | ROC AUC |
|---|---:|---:|---:|---:|---:|
| All | 9,045 | 82.7% | 75.2% | 55.8% | 0.882 |
| Women | 2,939 | 91.4% | 88.6% | 40.4% | 0.911 |
| Men | 6,106 | 78.9% | 68.8% | 58.9% | 0.854 |

**Accuracy hides the problem.** Only 11% of women in the test set earn more than $50K. A model that always guesses the lower class already scores 88.6%.

**The women's model ranks people well but flags too few of them.** It has a higher ROC AUC than the men's model and a lower recall. Few women score above the default 0.5 cutoff.

**Adding `sex` barely changed the combined model.** It moved accuracy by 0.04 percentage points, or 4 predictions out of 9,045. The `relationship` feature already includes Husband and Wife, so it reveals sex for many rows.

## Model comparison

Logistic regression adds up the effect of each feature and cannot learn how features interact. This comparison tests two models that can.

| Group | Model | Accuracy | Precision | Recall for >50K | ROC AUC |
|---|---|---:|---:|---:|---:|
| Women | Logistic regression | 91.4% | 71.8% | 40.4% | 0.911 |
| Women | Gradient boosting | 91.9% | 70.8% | 49.4% | 0.920 |
| Women | PyTorch MLP | 92.0% | 71.3% | 49.4% | 0.920 |
| Men | Logistic regression | 78.9% | 69.1% | 58.9% | 0.854 |
| Men | Gradient boosting | 79.7% | 69.6% | 62.0% | 0.863 |
| Men | PyTorch MLP | 79.5% | 70.4% | 59.7% | 0.863 |

**Gradient boosting is the recommended model.** It scores about 0.01 higher than logistic regression on ROC AUC. PyTorch scores about the same as boosting, and boosting is simpler to train. The cost is explainability: logistic regression gives one weight per input, and boosting does not.

**Boosting still misses 169 of the 334 women who earn more than $50K.** It found 30 more of them than logistic regression did, with 15 more false alarms.

**Most of that recall gain comes from the cutoff.** Boosting predicts >50K for 233 women, and logistic regression does so for 188. When logistic regression also flags 233 women, its recall rises from 40.4% to 46.7%. Boosting's better ranking adds the remaining 2.7 percentage points, with a 95% interval of 0.3 to 6.1. The next step is to choose a cutoff on validation data instead of using 0.5.

All three models use the same split and preprocessing. Each gets five candidate settings, chosen by 5-fold cross-validation on the training rows. The 0.5 cutoff was fixed in advance. Boosting and PyTorch scores are the mean of five seeds. [The full results](results/model_comparison.md) include 95% intervals and the standard deviation across seeds.

## The label bug

The 2024 version reported 62.1% accuracy for women and 52.0% for men. Both scores were worse than always guessing the lower class.

The source data writes each label in two ways, such as `<=50K` and `<=50K.` with a period. The separate models used the uncleaned column, so they were trained on four classes instead of two. With clean labels, the accuracies are 91.4% and 78.9%.

The notebook now stops if it finds anything other than two labels before the final evaluation. The final evaluation reports a baseline next to each accuracy score, which would have exposed the bug in 2024.

## Method

1. We dropped rows with missing values and removed three columns. `fnlwgt` is a survey weight. `capital-gain` and `capital-loss` are part of income, so they would partly give away the label.
2. Numeric features are scaled and categorical features are one-hot encoded.
3. A 5-fold grid search picks the regularization strength.
4. Each group uses its own stratified 80/20 split. The final models exclude `sex`.

## Run it

Open [the notebook in Google Colab](https://colab.research.google.com/github/vili179/gendollar-analysis/blob/main/GenDollar.ipynb) and select **Runtime > Run all**. The first cell installs `ucimlrepo`, which downloads the data. No API key is needed.

To rerun the model comparison, use Python 3.13:

```bash
pip install -r requirements.txt
python compare_models.py
pytest
```

The script stops if logistic regression no longer matches the results table above.

| File | Contents |
|---|---|
| `GenDollar.ipynb` | The team's 2024 analysis, with the December 2026 corrections |
| `compare_models.py` | Tuning, scoring and intervals for the three models |
| `torch_mlp.py` | The PyTorch network, usable in a scikit-learn pipeline |
| `results/` | Generated scores, as Markdown and JSON |
| `tests/` | Tests for the comparison code |

## Credits

Jiarui (Vili) Dai, Susan, Aurora, and Emma built this project for the Fall 2024 Data Dive. Vili cleaned the data, then built and compared the separate models for women and men. Teammates did the rest, including the combined model, the charts, the slides and the speech.

In December 2026, after the team project ended, Vili corrected the label bug and added the model comparison.

The data comes from Becker and Kohavi (1996), [Adult](https://doi.org/10.24432/C5XW20)
