
# Smart Support Ticket Classifier API

## Project
Vijay Software Solutions Pvt Ltd

## Day 3 - Baseline ML Training and Prediction

### Objective
To train a machine learning model using processed support ticket
data and predict the category of new support tickets through FastAPI.

### Technologies
- Python 3
- FastAPI
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- Pickle
- JSON

### Project Structure

VJ-Assist-AI/
- app.py
- preprocess.py
- train_model.py
- test_predict.py
- sample_requests.json
- README.md
- data/
  - raw_tickets.csv
  - processed_tickets.csv
- model/
  - predict.py
- artifacts/
  - trained_model.pkl
  - vectorizer.pkl

### Step 1: Install dependencies

python -m pip install fastapi uvicorn pandas numpy scikit-learn joblib

### Step 2: Generate processed dataset

python preprocess.py

### Step 3: Train ML model

python train_model.py

This creates:
- artifacts/trained_model.pkl
- artifacts/vectorizer.pkl

### Step 4: Start FastAPI

uvicorn app:app --reload --host 0.0.0.0 --port 8000

### Step 5: Open API documentation

http://localhost:8000/docs

### Step 6: Available endpoints

GET /
GET /tickets/preview
POST /predict

### Step 7: Test predictions

python test_predict.py

### Error Handling
- Empty ticket text: HTTP 400
- Missing request field: HTTP 422
- Missing model artifacts: HTTP 503

### Model
TF-IDF text vectorization with Multinomial Naive Bayes classification.

### Training Dataset
Processed support ticket dataset generated during Day 2.

### Day 3 Deliverable
A baseline machine learning model with reusable local artifacts
and a FastAPI endpoint for support ticket category prediction.

## Day 4 - Model Evaluation and Experiment Tracking

### Objective
To evaluate the trained machine learning model, track experiments, and improve the prediction API with confidence scores and manual review.

### Features Implemented
- Model accuracy, macro precision, macro recall and macro F1 evaluation.
- Per-class classification metrics.
- Confusion matrix generation.
- Evaluation results saved in reports/metrics_latest.json.
- Confusion matrix saved in reports/confusion_matrix.json.
- Training experiment history saved in reports/experiments.json.
- Prediction confidence score.
- Manual review flag when confidence is below 0.60.
- Three support ticket prediction API tests.
- Experiment comparison using compare_runs.py.

### Model Evaluation Results
- Accuracy: 40%
- Macro Precision: 0.10
- Macro Recall: 0.25
- Macro F1 Score: 0.1429
- Algorithm: Multinomial Naive Bayes
- Dataset Size: 25 tickets

Note: The evaluation uses a small dataset with seven categories. More training data is needed to improve model performance.

### Day 4 Project Files
- evaluation.py
- compare_runs.py
- train_model.py
- app.py
- model/predict.py
- reports/metrics_latest.json
- reports/confusion_matrix.json
- reports/experiments.json

### Day 4 Execution Steps

1. Train the model:
   python train_model.py

2. Compare training experiments:
   python compare_runs.py

3. Start the API:
   uvicorn app:app --host 0.0.0.0 --port 8000

4. Open API documentation:
   http://localhost:8000/docs

5. Test predictions using POST /predict.

### Day 4 Deliverable
An evaluated machine learning model with experiment tracking, confusion matrix reporting, prediction confidence scores, and manual review support.

# Day 5 - Explainable Predictions and Analysis Dashboard

## Objective
To improve the Smart Support Ticket Classifier API by adding explainable predictions, reviewer feedback, confidence-based manual review, and an analysis dashboard.

## Features Implemented

1. Explainable predictions using important words and features.
2. Prediction confidence calculation.
3. Configurable manual review threshold (60%).
4. Feedback collection using POST /feedback.
5. Feedback storage in CSV format.
6. Analysis of classification performance.
7. Identification of misclassified tickets.
8. Identification of low-confidence predictions.
9. Analysis summary API.
10. HTML dashboard for visualizing model performance.

## API Endpoints

| Method | Endpoint | Description |
| POST | /predict | Predict ticket category |
| POST | /feedback | Save reviewer feedback |
| GET | /analysis/summary | Display analysis summary |
| GET | /dashboard | Display visual dashboard |
| GET | /tickets/preview | Preview processed tickets |

## Analysis Results

- Total tickets: 25
- Training tickets: 20
- Testing tickets: 5
- Overall accuracy: 40%
- Misclassified tickets: 3
- Low-confidence tickets: 5
- Feedback records: 3
- Manual review threshold: 60%

## Testing

Five ticket prediction requests were tested successfully.
All five API requests returned HTTP 200.
The analysis summary endpoint and dashboard were also tested.

## Technologies Used

- Python
- FastAPI
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- HTML and CSS
- CSV and JSON

## Conclusion

Day 5 implementation was completed successfully.
The system now supports explainable predictions, reviewer feedback,
confidence-based manual review, model evaluation, and a visual dashboard.

The current model accuracy indicates that additional balanced
training data and model improvement are needed.
