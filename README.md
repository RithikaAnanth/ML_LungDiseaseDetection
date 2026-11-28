# Lung Disease Detection Using Machine Learning

## Project Overview
This project is a Machine Learning-based application that classifies chest X-ray images into three categories:
- Normal
- Pneumonia
- COVID-19

It uses image processing and feature extraction techniques along with three Machine Learning algorithms to predict lung diseases.

## Tech Stack
- **Frontend:** React.js, TypeScript, Vite
- **Backend:** Python, Flask
- **Image Processing:** OpenCV, NumPy
- **Feature Extraction:** GLCM, LBP, HOG
- **Machine Learning:** Scikit-learn
- **Model Storage:** Joblib / Pickle

## Machine Learning Models
Three Machine Learning algorithms are used:

1. Support Vector Machine (SVM) with RBF Kernel
2. Random Forest Classifier
3. K-Nearest Neighbors (KNN)

## Feature Extraction
The following techniques are used to extract meaningful features from chest X-ray images:

- **GLCM:** Extracts texture information.
- **LBP:** Captures local texture patterns.
- **HOG:** Extracts edge and shape information.

The extracted features are combined and provided as input to the trained ML models.

## Project Workflow
1. User uploads a chest X-ray image through the React frontend.
2. The image is sent to the Flask backend through a REST API.
3. The image is preprocessed using OpenCV.
4. Features are extracted using GLCM, LBP and HOG.
5. The extracted features are scaled and passed to the three trained ML models.
6. Each model generates its prediction and class scores.
7. The application calculates average class probabilities across available models.
8. Individual model predictions and aggregated results are displayed on the frontend.

## Project Structure

```text
ML_LungDiseaseDetection/
│
├── backend/
│   ├── app.py
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vite.config.ts
│
├── model/
│   ├── svm_model.pkl
│   ├── rf_model.pkl
│   ├── knn_model.pkl
│   └── scaler.pkl
│
└── testimages/
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/RithikaAnanth/ML_LungDiseaseDetection.git

cd ML_LungDiseaseDetection
```

### 2. Run the Backend

```bash
cd backend

pip install -r requirements.txt

python app.py
```

The Flask backend runs on:

`http://localhost:5000`

### 3. Run the Frontend

Open another terminal:

```bash
cd frontend

npm install

npm run dev
```

Open the local URL displayed by Vite in your browser.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks backend status |
| POST | `/predict` | Accepts an X-ray image and returns predictions |

## Future Enhancements
- Implement user authentication and authorization.
- Add image upload validation and security.
- Store prediction history using a database.
- Explore deep learning techniques such as CNNs.
- Deploy the application on a cloud platform.

## Note
This project is developed for educational purposes and is not intended to replace professional medical diagnosis.
