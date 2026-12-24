# GenDollar

A logistic regression model was 91% accurate at predicting which women earn more than $50K. It still missed 60% of the women who do.

This project measures that gap on 45,222 records from the 1994 Adult Census dataset.

## Results

| Group | Test rows | Accuracy | Always guess <=50K | Recall for >50K | ROC AUC |
|---|---:|---:|---:|---:|---:|
| All | 9,045 | 0.827 | 0.752 | 0.558 | 0.882 |
| Women | 2,939 | 0.914 | 0.886 | 0.404 | 0.911 |
| Men | 6,106 | 0.789 | 0.688 | 0.589 | 0.854 |

**Accuracy hides the problem.** Only 11% of women in the test set earn more than $50K. A model that always guesses the lower class already scores 88.6%.

**The threshold is the next thing to test.** The women's model has the higher ROC AUC but the lower recall. It ranks people well, then the default 0.5 cutoff rejects most high earners.

**Adding `sex` barely changed the combined model.** It moved accuracy by 0.04 percentage points, or 4 predictions out of 9,045. The `relationship` feature already includes Husband and Wife, so it reveals sex for many rows.

## The label bug

The 2024 version reported 62.1% accuracy for women and 52.0% for men. Both scores were worse than always guessing the lower class.

The source data writes each label in two ways, such as `<=50K` and `<=50K.` with a period. The separate models used the uncleaned column and learned four classes instead of two.

The notebook now stops if it finds anything other than two labels before the final evaluation. It reports a baseline next to every accuracy score, which would have exposed the bug in 2024.

## Method

1. We dropped rows with missing values and removed `fnlwgt`, `capital-gain`, and `capital-loss`.
2. Numeric features are scaled and categorical features are one-hot encoded.
3. A 5-fold grid search picks the regularization strength.
4. Each group uses its own stratified 80/20 split. The final models exclude `sex`.

## Run it

Open the notebook in Google Colab and select **Runtime > Run all**. The first cell installs `ucimlrepo`, which downloads the data. No API key is needed.

## Limits

The data is observational and dates from 1994. The results describe how these models behave, not why incomes differ.

## Credits

Jiarui (Vili) Dai, Susan, Aurora, and Emma built this project for the Fall 2024 Data Dive. Vili Dai corrected the analysis in December 2026.

The data comes from Becker and Kohavi (1996), [Adult](https://doi.org/10)
