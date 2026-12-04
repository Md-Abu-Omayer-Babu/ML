# CSE 426: Machine Learning Lab

Short, self-contained Python solutions for all 20 laboratory problems.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python setup_data.py
```

If your system already has the packages, you can skip the virtual environment.

`setup_data.py` creates the `data/` and `outputs/` folders. Run it once.

## Run an experiment

Run from the project root so the relative paths work:

```bash
python experiments/exp01_csv_write.py
```

Plots are saved to `outputs/` (no windows pop up).

## Experiments

| No. | File | Topic |
|:---:|---|---|
| 01 | `exp01_csv_write.py` | Create and write a CSV with `csv` and Pandas |
| 02 | `exp02_central_tendency.py` | Mean, median, mode, variance, standard deviation |
| 03 | `exp03_basic_libraries.py` | Statistics, math, NumPy, SciPy |
| 04 | `exp04_pandas_matplotlib.py` | Pandas and Matplotlib basics |
| 05 | `exp05_inspect_dataset.py` | Exploring and inspecting a dataset |
| 06 | `exp06_missing_data.py` | Missing data management and cleaning |
| 07 | `exp07_text_features.py` | Text feature engineering for SMS spam |
| 08 | `exp08_correlation.py` | Correlation-based feature selection |
| 09 | `exp09_chi_square.py` | Chi-square feature selection |
| 10 | `exp10_mutual_info.py` | Mutual information feature selection |
| 11 | `exp11_minmax_scaling.py` | Min-Max normalization |
| 12 | `exp12_train_test_split.py` | Train-test data splitting |
| 13 | `exp13_split_ratios.py` | Impact of split ratios on performance |
| 14 | `exp14_salary_regression.py` | Simple linear regression: salary |
| 15 | `exp15_house_price.py` | Linear regression: house price |
| 16 | `exp16_student_score.py` | Multiple regression: exam score |
| 17 | `exp17_pass_fail.py` | Binary classification: pass/fail |
| 18 | `exp18_heart_disease.py` | Logistic regression: heart disease |
| 19 | `exp19_naive_bayes_spam.py` | Naïve Bayes: SMS spam |
| 20 | `exp20_pipeline_compare.py` | Full pipeline and model comparison |
# ML
