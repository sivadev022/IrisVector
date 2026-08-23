# 🩺 IrisVector

<p align="center">
  <img src="assets/hero.png" alt="IrisVector" width="100%" />
</p>

<h1 align="center">IrisVector</h1>

<p align="center">
  <strong>AI-Powered Multi-Disease Risk Prediction Platform</strong>
</p>

<p align="center">
  A modern machine-learning web application that analyzes clinical input data and provides predictive health insights across multiple disease models.
</p>

<p align="center">
  <a href="#-features">Features</a> •
  <a href="#-supported-predictions">Predictions</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-how-it-works">How It Works</a> •
  <a href="#-installation">Installation</a>
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge\&logo=python\&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-F7931E?style=for-the-badge\&logo=scikit-learn\&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?style=for-the-badge\&logo=flask\&logoColor=white)
![HTML](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge\&logo=html5\&logoColor=white)
![CSS](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge\&logo=css3\&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge\&logo=javascript\&logoColor=black)

</p>

---

## 🧠 About IrisVector

**IrisVector** is a machine-learning based health-tech application designed to demonstrate how predictive models can be integrated into an interactive web platform.

The application accepts relevant clinical parameters, processes the input through trained machine-learning models, and presents the resulting prediction through a clean and user-friendly interface.

The goal is to combine:

> **Machine Learning + Web Development + Data Science + Human-Centered UI**

into one practical application.

---

## ✨ Features

### 🧬 Multi-Disease Prediction

IrisVector brings multiple predictive models together under one platform.

### 📊 Intelligent Prediction

Clinical parameters are processed through trained machine-learning models to generate model predictions.

### 🎨 Modern Health-Tech Interface

Designed with a clean, professional interface focused on:

* Clear information hierarchy
* Responsive layouts
* Modern cards
* Smooth animations
* Visual disease categories
* Intuitive prediction forms
* Mobile-friendly experience

### ⚡ Fast Interaction

Users can enter patient-related parameters and receive model output without navigating through complicated workflows.

### 🧩 Modular Architecture

Each prediction model can be maintained and improved independently, making the project easier to extend.

---

# 🏥 Supported Predictions

| Disease                | Model                  | Input Type            |
| ---------------------- | ---------------------- | --------------------- |
| 🩸 Diabetes            | Machine Learning Model | Clinical parameters   |
| ❤️ Heart Disease       | Machine Learning Model | Clinical parameters   |
| 🧠 Parkinson's Disease | Machine Learning Model | Clinical parameters   |
| 🫀 Liver Disease       | Machine Learning Model | Clinical parameters   |
| 🫘 Kidney Disease      | Machine Learning Model | Clinical parameters   |
| 🎗️ Breast Cancer      | Machine Learning Model | Diagnostic parameters |

> The exact model algorithms and datasets may differ between prediction modules.

---

# 🔬 Machine Learning Pipeline

IrisVector follows a typical machine-learning workflow:

```text
                    ┌──────────────────┐
                    │   Clinical Data  │
                    └────────┬─────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ Data Preprocessing  │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ Feature Engineering │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ Model Prediction    │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ Prediction Result   │
                  └─────────────────────┘
```

### Typical workflow

1. Collect and prepare dataset
2. Perform exploratory data analysis
3. Handle missing/invalid values
4. Preprocess features
5. Split training and testing data
6. Train machine-learning models
7. Evaluate model performance
8. Serialize trained model
9. Integrate model with web application
10. Generate prediction from user input

---

# 🖥️ Application Structure

```text
IrisVector
│
├── assets/
│   ├── hero.jpg
│   ├── diabetes.jpg
│   ├── heart.jpg
│   ├── parkinsons.jpg
│   ├── liver.jpg
│   ├── kidney.jpg
│   └── breast-cancer.jpg
│
├── models/
│   ├── diabetes_model.pkl
│   ├── heart_model.pkl
│   ├── parkinsons_model.pkl
│   ├── liver_model.pkl
│   ├── kidney_model.pkl
│   └── breast_cancer_model.pkl
│
├── templates/
│   └── ...
│
├── static/
│   ├── css/
│   ├── js/
│   └── ...
│
├── app.py
├── requirements.txt
└── README.md
```

> Adjust the structure above to match the actual files in your repository.

---

# 🛠️ Tech Stack

## Programming

* Python
* JavaScript
* HTML5
* CSS3

## Machine Learning

* Scikit-learn
* NumPy
* Pandas
* Matplotlib
* Seaborn

## Web

* Flask
* HTML
* CSS
* JavaScript

## Model Deployment

* Pickle / Joblib
* REST-style prediction endpoints
* Flask backend

---

# 🎯 Why IrisVector?

Many machine-learning projects stop after model training.

IrisVector focuses on the complete journey:

```text
Dataset
   ↓
Data Analysis
   ↓
Feature Engineering
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Model Serialization
   ↓
Backend Integration
   ↓
Interactive Web Interface
   ↓
Prediction
```

This makes IrisVector more than a standalone ML notebook — it demonstrates how a machine-learning model can become part of an actual software product.

---

# 🚀 Getting Started

## 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/IrisVector.git
```

```bash
cd IrisVector
```

## 2. Create a virtual environment

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Run the application

```bash
python app.py
```

## 5. Open in your browser

```text
http://127.0.0.1:5000
```

---

# 📸 Screenshots

## 🏠 Landing Page

<p align="center">
  <img src="assets/hero.png" alt="IrisVector Homepage" width="90%" />
</p>

## 🩸 Diabetes Prediction

<p align="center">
  <img src="assets/diabetes.png" alt="Diabetes Prediction" width="45%" />
</p>

## ❤️ Heart Disease Prediction

<p align="center">
  <img src="assets/heart.png" alt="Heart Disease Prediction" width="45%" />
</p>

## 🧠 Parkinson's Prediction

<p align="center">
  <img src="assets/parkinson.png" alt="Parkinson's Prediction" width="45%" />
</p>

---

# 📈 Future Improvements

IrisVector is designed to evolve beyond basic prediction.

### 🔮 Planned Features

* [ ] Model confidence visualization
* [ ] Explainable AI with SHAP
* [ ] Model comparison dashboard
* [ ] Patient prediction history
* [ ] User authentication
* [ ] PostgreSQL integration
* [ ] REST API for prediction services
* [ ] Docker deployment
* [ ] Cloud deployment
* [ ] Model monitoring
* [ ] Automated ML pipeline
* [ ] Improved accessibility
* [ ] Advanced analytics dashboard

---

# 🧪 Model Evaluation

The machine-learning models can be evaluated using metrics appropriate to their task.

### Classification Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC
* Confusion Matrix

### Model Analysis

IrisVector can also be extended with:

* Feature importance
* SHAP explanations
* Cross-validation
* Hyperparameter tuning
* Learning curves
* Validation curves

---

# 🔐 Responsible AI & Medical Disclaimer

**IrisVector is an educational and experimental machine-learning project.**

The predictions generated by this application are **not medical diagnoses** and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

Always consult a qualified healthcare professional for medical decisions.

---

# 👨‍💻 Developer

<p align="center">

<strong>Siva Rama Krishna Medekunda</strong>

<br>

AI/ML Engineer • Java Full Stack Developer • Machine Learning Enthusiast

<br><br>

<a href="https://github.com/sivadev022">
<img src="https://img.shields.io/badge/GitHub-sivadev022-181717?style=for-the-badge&logo=github&logoColor=white"/>
</a>

<a href="https://www.linkedin.com/in/siva-rama-krishna-medekunda-180ab831a/">
<img src="https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white"/>
</a>

<a href="mailto:siva.dev022@gmail.com">
<img src="https://img.shields.io/badge/Email-Contact-EA4335?style=for-the-badge&logo=gmail&logoColor=white"/>
</a>

</p>

---

<p align="center">

### 🚀 Turning Machine Learning Into Real-World Applications

**Built with Python • Machine Learning • Flask • HTML • CSS • JavaScript**

</p>

<p align="center">
  ⭐ If you found IrisVector interesting, consider giving the repository a star!
</p>
