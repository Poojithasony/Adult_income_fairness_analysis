# Adult Census Income – Machine Learning & Fairness Analysis

An applied machine learning project investigating algorithmic fairness in income classification using the Adult Census Income dataset. This project compares classification models, evaluates demographic disparities across sex and race, and applies Fairlearn mitigation techniques to examine the trade-offs between predictive performance and fairness.

## Project Overview

Machine learning models can produce different prediction outcomes across demographic groups. This project investigates these differences using the Adult Census Income dataset, with a focus on responsible AI and algorithmic fairness.

Three classification approaches were compared, followed by a detailed fairness evaluation of the baseline Logistic Regression model. Fairness mitigation was applied separately to sex and race to examine how reducing demographic disparities can affect prediction outcomes.

## Project Objectives

- Explore, clean and prepare the Adult Census Income dataset.
- Compare Dummy Classifier, Logistic Regression and Random Forest models.
- Evaluate predictive performance using accuracy, precision, recall, F1-score and ROC-AUC.
- Apply five-fold cross-validation to assess model consistency.
- Investigate demographic disparities across sex and race.
- Evaluate fairness using Equalized Odds, selection rates, TPR, FPR and Disparate Impact Ratio.
- Apply Fairlearn's ExponentiatedGradient mitigation with EqualizedOdds constraints.
- Examine intersectional fairness across selected sex and race groups.
- Analyse uncertainty using bootstrap confidence intervals and threshold sensitivity analysis.
- Discuss responsible AI considerations and practical limitations.

## Tools & Technologies

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Fairness Evaluation:** Fairlearn
- **Visualisation:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook, Google Colab

## Methodology

1. **Data Preparation:** Data cleaning, duplicate removal, missing-value handling and exploratory data analysis.
2. **Model Development:** Training and comparison of Dummy Classifier, Logistic Regression and Random Forest.
3. **Model Evaluation:** Test-set performance evaluation and five-fold cross-validation.
4. **Fairness Assessment:** Group-level analysis across sex and race using demographic fairness metrics.
5. **Bias Mitigation:** Applying ExponentiatedGradient with EqualizedOdds constraints separately for sex and race.
6. **Further Analysis:** Intersectional evaluation, bootstrap confidence intervals and classification threshold sensitivity.
7. **Interpretation:** Comparing performance and fairness trade-offs and discussing responsible use.

## Key Results & Findings

### Predictive Performance

The baseline Logistic Regression model achieved:

| Metric | Result |
|---|---:|
| Accuracy | 85.00% |
| Precision | 73.34% |
| Recall | 59.31% |
| F1-score | 0.6559 |
| ROC-AUC | 0.8981 |

Random Forest achieved a similar test-set F1-score of 0.6561, while five-fold cross-validation showed a higher mean F1-score for Random Forest.

### Fairness Analysis

- The baseline model showed demographic disparities across sex and race.
- Sex-based mitigation reduced the Equalized Odds Difference for sex from 0.076 to 0.048.
- It also reduced the race Equalized Odds Difference from 0.238 to 0.193.
- Race-based mitigation reduced the sex difference but increased the race difference to 0.381.
- Intersectional analysis revealed additional differences in prediction outcomes across selected demographic groups.

### Main Insight

Reducing one fairness disparity does not necessarily improve all group-level outcomes or preserve predictive performance. Fairness evaluation requires multiple metrics and careful consideration of the consequences of classification errors.

## Dataset

The project uses the Adult Census Income dataset, containing demographic and socioeconomic attributes for income classification.

Dataset sources:

- [UCI Machine Learning Repository – Adult](https://doi.org/10.24432/C5XW20)
- [Kaggle – Adult Census Income](https://www.kaggle.com/datasets/uciml/adult-census-income)

Target variable: Income category (<=50K or >50K).

## Limitations

- The dataset represents historical socioeconomic conditions and may reflect existing inequalities.
- Excluding sensitive attributes from model predictors does not guarantee fair predictions.
- Some demographic and intersectional groups have relatively small test samples, making their estimates less stable.
- Extensive hyperparameter tuning and statistical significance testing were not performed.
- Bootstrap confidence intervals are based on the observed test sample and do not capture model retraining uncertainty.
- Threshold sensitivity was explored using the held-out test set; a separate validation set would be preferable for selecting a final threshold.
- Findings are specific to this dataset, model configuration and evaluation split and should not be generalised without further validation.

This project is an educational fairness analysis and does not establish that the models are suitable for real-world consequential decisions.

## How to Run

1. Clone or download this repository.
2. Open the notebook using Jupyter Notebook or Google Colab.
3. Download the Adult Census Income dataset from one of the sources listed above.
4. Follow the notebook's data-loading instructions.
5. Install the required Python libraries if they are not already available.
6. Execute the notebook cells in sequence.

## Project Purpose

This project demonstrates practical experience in data preparation, machine learning, model evaluation, fairness assessment and responsible AI. It explores how technical model performance and demographic fairness can be evaluated together when developing data-driven systems.
