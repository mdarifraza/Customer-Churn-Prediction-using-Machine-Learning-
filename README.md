# Customer Churn Prediction

## Problem
Find telecom customers likely to leave, so a retention team can contact them first.
Data: IBM Telco Customer Churn, 7,043 rows, 26.5% churn.

## Architecture
```mermaid
flowchart LR
  CSV[Raw CSV] --> C[Clean + validate] --> T[Train pipeline] --> M[(model.joblib)]
  T --> F[(MLflow)]
  M --> API[FastAPI]
  UI[Streamlit] -->|HTTP| API
  API --> R[RAG: TF-IDF retrieval over retention playbook]
  R -.->|optional| L[Groq LLM]
```

## System design
- **Training (offline):** clean, split 60/20/20, preprocessing inside the pipeline, 5-fold search, pick by CV PR-AUC, tune threshold on validation, report on test.
- **Serving (online):** request, Pydantic validation, saved pipeline, probability, threshold, risk level, SHAP reasons.
- **Data flow:** the same pipeline object does training and prediction, so there is no train/serve mismatch.

## RAG: retention advice (basic)
After a prediction, `/advice` finds the matching sections of `data/knowledge/retention_playbook.md` and returns them as tips.
1. **Query:** the model's churn-driving reasons (SHAP) plus the customer's profile (contract, internet, payment, tenure, charges) plus the user's question.
2. **Retrieve:** TF-IDF + cosine similarity over playbook sections, top 3. No embedding model, so it runs on a small laptop.
3. **Generate (optional):** if `GROQ_API_KEY` is set, an LLM writes a short answer using only those sections. Without a key you get the raw tips. The LLM call is untested in this repo, so try it with your own key.

The playbook is **sample content**. Replace it with real policies before showing it as company advice. Numbers (probability, reasons) always come from the ML model, never from the LLM.

## EDA insights
- Churn by contract: month-to-month 42.7%, one year 11.3%, two year 2.8%.
- Fiber optic 41.9% vs DSL 19.0%. Electronic check 45.3%. No tech support 41.6% vs 15.2% with it.
- TotalCharges is right skewed (0.96), so Yeo-Johnson is applied. These are associations, not proven causes.

## Results
| Model | CV PR-AUC |
|---|---|
| Dummy | 0.265 |
| **Logistic Regression** | **0.677** |
| XGBoost | 0.675 |
| Random Forest | 0.672 |

The three real models are very close; the simplest one was selected.

| Test set | Precision | Recall | F1 | Missed | False alarms |
|---|---|---|---|---|---|
| Threshold 0.34 | 0.454 | 0.901 | 0.604 | 37 | 405 |
| Threshold 0.50 | 0.514 | 0.765 | 0.615 | 88 | 270 |

ROC-AUC 0.846, PR-AUC 0.661. With assumed costs (missed churner 500, wasted offer 100), test cost is 59,000 at 0.34 vs 71,000 at 0.50.

## Design decisions
- Class weights instead of SMOTE: simpler, no synthetic rows.
- Outliers: box plots show no clear extreme values in numeric columns, so none were removed.
- Feature selection: only customerID dropped; regularisation handles the rest.
- Ordinal encoding not used: Contract is one-hot so the model is free to learn each level.

## Limitations
- Costs are assumed. Single snapshot, no time-based validation.
- Class weighting means scores are not calibrated probabilities.
- RAG uses keyword (TF-IDF) matching, so it misses synonyms. Upgrade path: embeddings + a vector store. Even low-risk customers can get tips.
- No authentication, monitoring or drift detection. No check that service fields agree with each other.

## Scaling plan
Load balancer with several API copies, model registry, auth, batch scoring job, drift monitoring, scheduled retraining.

## Run
```
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m src.train             # retrain (also run if the model fails to load)
python -m pytest -q
uvicorn api.main:app --reload   # terminal 1
streamlit run app/streamlit_app.py   # terminal 2
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Use Python 3.12. Optional LLM: set `GROQ_API_KEY` (and `GROQ_MODEL` if the default model is retired) before starting the API. Docker: `docker compose up --build`. AWS: see AWS_DEPLOY.md.

## Interview questions
1. **What is churn?** A customer leaving the service.
2. **Why not accuracy?** Predicting "No" for all gives about 73% and finds nobody.
3. **Precision vs recall?** Precision: how many flagged really leave. Recall: how many leavers we catch.
4. **Why is recall higher priority?** A missed churner is assumed to cost 5x a wasted offer.
5. **Why PR-AUC for selection?** It focuses on the minority class.
6. **What is ROC-AUC?** Chance a random churner ranks above a random non-churner.
7. **Why threshold 0.34?** It gave the lowest cost on validation data.
8. **Why not tune it on test?** The test score would be optimistic.
9. **What is data leakage?** Information from validation or test influencing training.
10. **How did you prevent it?** Split first; all fitted transforms live inside the pipeline.
11. **Why stratify?** To keep the churn ratio the same in each split.
12. **Why cross-validation?** A more stable estimate than one split.
13. **Why RandomizedSearchCV?** Cheaper than a full grid on a small laptop.
14. **Why did Logistic Regression win?** Its CV score was highest, though only slightly; the signal looks mostly additive.
15. **What does C do?** Smaller C means stronger regularisation.
16. **Random Forest vs XGBoost?** Parallel independent trees vs trees built to fix earlier errors.
17. **How did you handle imbalance?** class_weight="balanced" and scale_pos_weight.
18. **Why not SMOTE?** Not needed here; if used, only on training folds.
19. **How were blank TotalCharges handled?** They are new customers with tenure 0, so set to 0.
20. **Why Yeo-Johnson over log?** It handles zeros and learns its own strength.
21. **Which models need scaling?** Logistic Regression; trees do not.
22. **Why handle_unknown="ignore"?** An unseen category will not crash prediction.
23. **What features did you create?** Average charge per month and number of add-on services.
24. **What is SHAP?** It splits a prediction into each feature's contribution. Here in log-odds, not percentage points.
25. **Does SHAP prove cause?** No, it explains the model only.
26. **Why FastAPI and Streamlit separately?** Other clients, like a chatbot, can reuse the API.
27. **What does Pydantic do?** Rejects invalid input with a 422 error.
28. **What does MLflow store?** Parameters and CV score of each run.
29. **What does CI/CD do here?** Tests and builds the image on each push; optionally deploys.
30. **How would you detect drift?** Compare live feature distributions and, once labels arrive, live recall.

### RAG questions
31. **What is RAG?** Retrieve relevant documents first, then let a model answer using them.
32. **Why RAG here, not just ML?** The model says who may leave; RAG says what to do, using policy text that changes without retraining.
33. **Why TF-IDF, not embeddings?** The playbook is small and keyword rich; it is fast, free and explainable. Embeddings would handle synonyms better.
34. **How do you stop the LLM inventing offers?** Prompt says use only the retrieved text, low temperature, and it works without the LLM too.
35. **Where do the numbers come from?** From the ML model, never the LLM.
36. **How would you evaluate the retrieval?** Make a small set of customers with expected playbook sections and measure hit rate at top 3.
