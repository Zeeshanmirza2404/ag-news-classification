# 📰 NewsPulse – AG News Classification

An end-to-end Natural Language Processing (NLP) project that classifies news headlines and articles into four categories using Machine Learning and deploys the trained model through an interactive Streamlit application.

## 🚀 Live Application

**Try NewsPulse:** [Open NewsPulse – Streamlit App](https://newspulse-ag-news.streamlit.app/)

## 📸 Application Preview

![NewsPulse Application Preview1](Screenshots/screenshot1.png)
![NewsPulse Application Preview2](Screenshots/screenshot2.png)

## 📌 Project Overview

NewsPulse is a text classification application built using the AG News dataset. It predicts the category of a given news headline or article.

The model classifies news into four categories:

- 🌍 World
- 🏆 Sports
- 📈 Business
- 💻 Sci/Tech

## 🎯 Project Objectives

- Understand and preprocess textual data.
- Convert text into numerical features.
- Implement Bag of Words and TF-IDF vectorization.
- Train a Multinomial Naive Bayes classifier.
- Evaluate and compare model performance.
- Build an interactive Streamlit application.
- Deploy the application online.

## 📂 Dataset

**Dataset:** AG News Classification Dataset

| Dataset | Records |
|---|---:|
| Training | 120,000 |
| Testing | 7,600 |
| Total | 127,600 |

The dataset contains two main columns:

- `text` – News headline and description.
- `label` – Corresponding news category (0–3).

## ⚙️ Project Workflow

1. **Dataset Understanding:** Inspected dataset shape, columns, missing values, duplicates and class distribution.
2. **Text Preprocessing:** Applied lowercasing, URL removal, HTML tag removal, punctuation removal and whitespace normalization.
3. **Text Vectorization:** Implemented and compared CountVectorizer (Bag of Words) and TfidfVectorizer.
4. **Model Building:** Trained Multinomial Naive Bayes using both vectorization techniques.
5. **Model Evaluation:** Evaluated models using accuracy, precision, recall, F1-score and confusion matrices.
6. **Model Selection:** Selected the better-performing pipeline and exported it using Joblib.
7. **Application Development:** Built an interactive Streamlit application.
8. **Deployment:** Published the application using Streamlit Community Cloud.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Regular Expressions
- Matplotlib
- Seaborn
- Scikit-learn
- CountVectorizer
- TF-IDF
- Multinomial Naive Bayes
- Joblib
- Streamlit

## 📊 Model Evaluation

Two text vectorization techniques were compared using the same Multinomial Naive Bayes classifier.

| Model | Vectorization |
|---|---|
| Model 1 | Bag of Words |
| Model 2 | TF-IDF |

The final model was selected based on evaluation results, including accuracy, precision, recall and F1-score.

## 💻 Run Locally

Clone the repository:

```bash
git clone https://github.com/Zeeshanmirza2404/ag-news-classification.git
```

Navigate to the project directory:

```bash
cd ag-news-classification
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
ag-news-classification/
│
├── NLP_model.ipynb
├── app.py
├── requirements.txt
├── ag_news_model.pkl
├── README.md
│
└── assets/
    └── news-pulse-preview.png
```

## 🌟 Application Features

- Interactive news text input.
- Sample news examples.
- Automatic news category prediction.
- Category probability visualization.
- Model information section.
- Project information section.
- Clean, responsive news-themed interface.

## 🔮 Future Improvements

- Experiment with additional NLP techniques.
- Improve classification performance.
- Support longer news articles.
- Explore deep learning-based text classification.
- Add more interactive visualizations.

---

⭐ If you find this project interesting, consider giving the repository a star!
