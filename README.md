# GenDollar

A logistic regression model was 91% accurate at predicting which women earn more than $50K. It still missed 60% of the women who do.

This project measures that gap on 45,222 records from the 1994 Adult Census dataset.

![Women's model on the test set: accuracy 91.4%, always guessing the lower class 88.6%, recall for high earners 40.4%](docs/women-results.svg)

## Results

| Group | Test rows | Accuracy | Always guess <=50K | Recall for >50K | ROC AUC |
|---|---:|---:|---:|---:|---:|
| All | 9,045 | 0.827 | 0.752 | 0.558 | 0.882 |
| Women | 2,939 | 0.914 | 0.886 | 0.404 | 0.911 |
| Men | 6,106 | 0.789 | 0.688 | 0.589 | 0.854 |

**Accuracy hides the problem.** Only 11% of women in the test set earn more than $50K. A model that always guesses the lower class already scores 88.6%.

**The threshold is the next thing to test.** The women's model has the higher ROC AUC but the lower recall. It ranks people well, then the default 0.5 cutoff rejects most high earners.

**Adding `sex` barely changed the combined model.** It moved accuracy by 0.04 percentage points, or 4 predictions out of 9,045. The `relationship` feature already includes Husband and Wife, so it reveals sex for many rows.

## Model comparison

Logistic regression adds up the effect of each feature and cannot learn how features interact. This comparison tests two models that can. Logistic regression stays as the baseline because its weights are easy to explain.

| Group | Model | Accuracy | Precision | Recall for >50K | ROC AUC |
|---|---|---:|---:|---:|---:|
| Women | Logistic regression | 0.914 | 0.718 | 0.404 | 0.911 |
| Women | Gradient boosting | 0.919 | 0.708 | 0.494 | 0.920 |
| Women | PyTorch MLP | 0.920 | 0.713 | 0.494 | 0.920 |
| Men | Logistic regression | 0.789 | 0.691 | 0.589 | 0.854 |
| Men | Gradient boosting | 0.797 | 0.696 | 0.620 | 0.863 |
| Men | PyTorch MLP | 0.795 | 0.704 | 0.597 | 0.863 |

**Gradient boosting is the recommended model.** It scores about 0.01 higher than logistic regression on ROC AUC. PyTorch scores about the same as boosting, and boosting is simpler to train.

**Boosting still misses 169 of the 334 women who earn more than $50K.** It found 30 more of them than logistic regression did, with 15 more false alarms.

**Most of that recall gain comes from the cutoff.** Boosting predicts >50K for 233 women, and logistic regression does so for 188. When logistic regression also flags 233 women, its recall rises from 0.404 to 0.467. The better ranking adds the last 0.027.

All three models use the same split and preprocessing. Each gets five candidate settings, chosen by 5-fold cross-validation on the training rows. The 0.5 cutoff was fixed in advance. Boosting and PyTorch scores are the mean of five seeds. [The full results](results/model_comparison.md) include 95% intervals and the standard deviation across seeds.

## The label bug

The 2024 version reported 62.1% accuracy for women and 52.0% for men. Both scores were worse than always guessing the lower class.

The source data writes each label in two ways, such as `<=50K` and `<=50K.` with a period. The separate models used the uncleaned column and learned four classes instead of two.

The notebook now stops if it finds anything other than two labels before the final evaluation. The final evaluation reports a baseline next to each accuracy score, which would have exposed the bug in 2024.

## Method

1. We dropped rows with missing values and removed `fnlwgt`, `capital-gain`, and `capital-loss`.
2. Numeric features are scaled and categorical features are one-hot encoded.
3. A 5-fold grid search picks the regularization strength.
4. Each group uses its own stratified 80/20 split. The final models exclude `sex`.

## Run it

Open the notebook in Google Colab and select **Runtime > Run all**. The first cell installs `ucimlrepo`, which downloads the data. No API key is needed.

To rerun the model comparison, use Python 3.13:

```bash
pip install -r requirements.txt
python compare_models.py
pytest
```

The script stops if logistic regression no longer matches the results table above.

## Limits

The data is observational and dates from 1994. The results describe how these models behave, not why incomes differ.

## Credits

Jiarui (Vili) Dai, Susan, Aurora, and Emma built this project for the Fall 2024 Data Dive. Vili Dai corrected the analysis in December 2026.

Vili Dai added the model comparison in December 2026, after the team project ended, with assistance from Claude. Vili chose the models and metrics, and asked for the seed and data-leakage checks. Susan, Aurora, and Emma did not work on this part.

The data comes from Becker and Kohavi (1996), [Adult](https://doi.org/10.24432/C5XW20)
