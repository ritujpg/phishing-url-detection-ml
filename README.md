# Phishing URL Detection Using Machine Learning

A machine learning-based project that detects whether a URL is **Phishing or Legitimate** using URL-based features and a Decision Tree classifier.

## Features
- Extracts features from URLs.
- Analyzes suspicious URL patterns.
- Classifies URLs as Phishing or Legitimate.
- Displays prediction results and phishing probability.

## Technologies Used
- Python
- Pandas & NumPy
- Scikit-learn
- Decision Tree Classifier
- Matplotlib

## Dataset
- Dataset: `phishing_features.csv`
- Total Records: 160,064
- Features: 13 URL-based features, including URL length, HTTPS, IP address presence, suspicious words, number of subdirectories and entropy.

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/phishing-url-detection-ml.git
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib
   ```

3. Run the Python script:
   ```bash
   python main.py
   ```

## Machine Learning Model
The project uses a **Decision Tree Classifier** to analyze URL features and predict whether a URL is potentially malicious or legitimate.

## Objective
To demonstrate how machine learning can help identify phishing URLs and improve cybersecurity awareness.
