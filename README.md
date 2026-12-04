# Loan-prediction-project
End-to-end loan prediction project featuring data cleaning, rigorous Shapiro-Wilk normality testing, non-normal distribution handling, and machine learning models.
# Who gets approved for a home loan? Evidence from 614 loan applications

**RM402E – Statistics & Data Analysis · Project (November 2026)**

**Group members:**  
https://github.com/bouchramandri-rsb/Loan-Prediction-Project
https://github.com/kenza-el/loan-prediction-project
https://github.com/rabbaniissam500-a11y/Loan-prediction-project
https://github.com/Hiba2-laa/loan-prediction-project
## Research question
> Which applicant characteristics and financial indicators are associated with home loan approval, and how accurately can we predict loan status from them?

## Dataset
**Loan Prediction Problem Dataset** – 614 home loan applications from Dream Housing Finance company across urban, semiurban, and rural areas, 13 columns.

- Source: Analytics Vidhya / Kaggle Loan Prediction Dataset (`Loan prediction.csv`)
- Target: `Loan_Status` (`Y` = Loan approved, `N` = Loan not approved)
- Main variables: applicant income (`ApplicantIncome`), coapplicant income (`CoapplicantIncome`), loan amount in thousands (`LoanAmount`), loan term in months (`Loan_Amount_Term`), credit history (`Credit_History`: 1 = meets guidelines, 0 = does not), gender, marital status, dependents, education, self-employment status, and property area.

## Repository content
| File | Description |
|---|---|
| `Loan_Prediction_Analysis.ipynb` | The Google Colab notebook containing the full report (code, outputs, statistical commentary, and conclusions) |
| `Loan prediction.csv` | The raw dataset (614 rows × 13 columns) |
| `README.md` | This file |

## Methodology
1. **Data cleaning** – inspection of missing values and imputation using mode for categorical variables (`Gender`, `Married`, `Dependents`, `Self_Employed`, `Credit_History`, `Loan_Amount_Term`) and mean for numerical variables (`LoanAmount`).
2. **Exploratory data analysis (EDA)** – target distribution (`Loan_Status`) and visual inspection of numerical and categorical features.
3. **Normality evaluation** – individual Shapiro-Wilk tests on all four continuous numerical variables (`LoanAmount`, `ApplicantIncome`, `CoapplicantIncome`, `Loan_Amount_Term`). Because all four variables are non-normal ($p < 0.05$), normal distribution models and probability functions (`norm.sf`, `norm.cdf`) are explicitly omitted.
4. **Non-parametric hypothesis testing** – Mann-Whitney U tests to compare distributions across approval groups without assuming normality.
5. **Prediction & modeling** – supervised classification using Logistic Regression and Random Forest, evaluated with accuracy, classification metrics, and confusion matrices.

## Main results
- **Normality testing:** All four continuous variables fail the Shapiro-Wilk normality test ($p < 0.05$):
  - `LoanAmount`: $p \approx 1.04 \times 10^{-28}$ (right-skewed)
  - `ApplicantIncome`: $p \approx 4.81 \times 10^{-39}$ (heavily right-skewed)
  - `CoapplicantIncome`: $p < 0.05$
  - `Loan_Amount_Term`: $p < 0.05$
  - *Methodological takeaway:* Always test normality before applying normal probability laws; forcing `sf` or `cdf` onto skewed financial data produces invalid results.
- **Key predictors:** `Credit_History` is overwhelmingly the strongest driver of loan approval, whereas demographic attributes show minimal direct association.
- **Model comparison:** Machine learning models effectively predict loan outcomes, with `Credit_History` serving as the primary feature importance driver.

**Conclusion:** Loan approval is strongly driven by credit history and financial stability rather than demographic attributes, and non-parametric statistical methods are essential when analyzing skewed financial distributions.

## How to run
1. Open the `.ipynb` notebook in Google Colab (via **File > Upload notebook**, or directly from GitHub).
2. Run the cells; when prompted for file upload, select `Loan prediction.csv`.
3. Click **Runtime > Run all**.

Libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn` (all pre-installed in Google Colab).

## Limitations and ethics
The dataset contains 614 historical loan records from a single housing finance provider with limited geographic scope. Because financial metrics are right-skewed and non-normal, parametric probability approaches were correctly excluded in favor of robust non-parametric handling. Demographic attributes like gender and marital status are protected characteristics: this repository serves strictly as an academic exercise in statistical data analysis and machine learning, not as an operational credit-scoring or automated lending system.

## Reference
Analytics Vidhya. (2016). *Loan Prediction Practice Problem*. Kaggle / Analytics Vidhya online platform.
