# Submission Checklist — Group Project

**Course:** Fundamentals of Data Analytics · **Presentation:** Dec 3 · **Duration:** ~13 minutes

## Group members (FILL IN the full names and student IDs)

| # | Full name | Student ID |
|---|-----------|------------|
| 1 | ________________________ | ______________ |
| 2 | ________________________ | ______________ |
| 3 | ________________________ | ______________ |
| 4 | ________________________ | ______________ |

> ⚠️ All four names + IDs must appear in the submission. One member submits everything.

## Dataset URL (submit this)

https://www.kaggle.com/datasets/houdlillianmaltiti/social-media-and-stress-patterns

## Files to submit — WITHOUT zipping (do NOT combine into one ZIP)

| # | Required file | Where it is |
|---|---------------|-------------|
| 1 | **PowerPoint presentation** | `presentation/Social_Media_Stress_Presentation.pptx` (22 slides, 13 min, speaker notes included) |
| 2 | **Dataset URL** | (link above — also in the README) |
| 3 | **Modified data file(s)** | `data/processed/social_media_stress_clean.csv` (500 rows) · `data/processed/social_media_stress_augmented.csv` (1,500 rows) |
| 4 | **Code in text/notebook format** | `notebooks/01_preprocessing.ipynb` · `02_eda.ipynb` · `03_decision_tree.ipynb` · `04_regression_modeling.ipynb` + `scripts/*.py` |
| 5 | **README — instructions to perform the analysis** | `README.md` |

## Presentation checklist (per the instructor's email)

- [ ] ~13 minutes total ✓ (22 slides; speaker notes split the time **equally: 3:15 per member**)
- [ ] Overview + data visualization ✓ (slides 4–12)
- [ ] Models with **screenshots of training data, test data, and model outcomes** ✓ (slides 13 & 18)
- [ ] Summary of findings and predictions ✓ (slides 19–20)
- [ ] Code available in text/notebook format ✓ (notebooks + scripts)
- [ ] **Every member presents** and knows the ENTIRE project — questions can go to anyone
  - Prep docs: `~/Downloads/Viva_Questions_Answers.docx` (60 Q&A) · `~/Downloads/Code_Cheatsheet_Viva.docx`

## How to run the analysis (quick repeat)

```bash
git clone https://github.com/jaismine19/social-media-stress-analysis.git
cd social-media-stress-analysis
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/preprocess.py     # cleaning
python3 scripts/augment_data.py   # 1,500 rows
python3 scripts/eda.py            # EDA charts
python3 scripts/decision_tree.py  # model 1
python3 scripts/regression.py     # model 2
```
