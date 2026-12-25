# Interactive Hypothesis Testing Simulator

A Streamlit teaching application for undergraduate students who are studying statistics. The application provides step-by-step statistical results, mathematical formulas, test statistics, degrees of freedom, critical values, p-values, graphical representations and interpretations.

## Included procedures
- One-sample and two-sample Z tests for means (population SD known)
- One- and two-sample Z tests for proportions
- One-sample t, pooled independent t, Welch independent t, paired t
- Chi-square goodness-of-fit, independence, homogeneity, and single-population variance

## About the Project
Hypothesis testing is one of the fundamental topics in Statistics. However, students often find it challenging to connect the theoretical concepts with the actual calculations and interpretation of statistical results.
Understanding hypothesis testing involves more than obtaining a test statistic. Students need to understand:
The Hypothesis Testing Simulator was developed to bring these elements together in an interactive learning environment.
Students can enter their own observations or required summary statistics, select the appropriate testing procedure, and explore the results using both the critical-value and p-value approaches.
The application also uses graphical representations to illustrate probability distributions, observed test statistics and rejection regions.

## Statistical notes and limitations
- The pooled two-proportion Z test implemented here is the standard null test of p1 = p2. A nonzero hypothesized difference is not accepted by this pooled procedure.
- Two-sample mean Z tests require known population standard deviations.
- The chi-square variance test requires a normally distributed population.
- Chi-square independence and homogeneity use the same contingency-table calculation but answer different research questions.
- Chi-square goodness-of-fit accepts observed and expected frequency lists; expected frequencies must sum to the observed total.
- The app provides assumptions and warnings, but students/instructors remain responsible for judging study design and sampling conditions.

## Developer
### Zakir Hussain
Government College of Management Sciences, Dir Upper.
Khyber Pakhtunkhwa, Pakistan.
Developed as an educational initiative to support the teaching and learning of Statistics through interactive computational tools.

## License
This project is available for educational and learning purposes. A formal open-source license can be added to the repository if redistribution and reuse permissions are to be specified.

## Run locally
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a GitHub account and a new **public** repository.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select the repository, branch, and `app.py`.
5. Deploy. Streamlit will provide a public URL that can be shared with students.
6. After updates are pushed to GitHub, the deployed app will normally rebuild automatically.

No API key or secret is required. Do not upload student-identifiable or confidential data to a public demo app.
