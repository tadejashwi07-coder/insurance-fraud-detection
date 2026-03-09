# Insurance Fraud Detection

A machine learning project to detect fraudulent insurance claims using various algorithms. Built with Python, scikit-learn, and Flask for a web interface.

## Features

- **Multiple ML Models**: Decision Tree, Random Forest, KNN, Logistic Regression, Naive Bayes, SVM
- **Web App**: User-friendly Flask interface for real-time predictions
- **Data Preprocessing**: Automated cleaning and encoding
- **Model Evaluation**: Accuracy, classification reports, and probability scores

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/insurance-fraud-detection.git
   cd insurance-fraud-detection
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirement.txt
   ```

4. **Run the app**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

## Usage

### Web Interface
- Fill in claim details (age, policy number, incident severity, etc.)
- Click "Check Fraud" to get prediction (Fraudulent/Legitimate) with probability.

### API Endpoint
Send POST requests to `/predict` with JSON data:
```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"age":35, "policy_number":123456, "incident_severity":"Major Damage", "authorities_contacted":"Police", "total_claim_amount":50000}' \
  http://127.0.0.1:5000/predict
```

### Training Models
Run `python main.py` to train and evaluate all models on the dataset.

## Dataset

- Source: Insurance claims data (CSV format)
- Features: 39 columns including demographics, incident details, claim amounts
- Target: `fraud_reported` (0 = Legitimate, 1 = Fraudulent)

## Model Performance

| Model              | Accuracy |
|--------------------|----------|
| Random Forest      | 75.5%    |
| Decision Tree      | 74.0%    |
| KNN                | 70.0%    |
| Logistic Regression| 73.0%    |
| Naive Bayes        | 64.5%    |
| SVM                | 72.5%    |

## Project Structure

```
insurance-fraud-detection/
├── app.py                 # Flask web app
├── main.py                # Model training & evaluation
├── requirement.txt        # Dependencies
├── data/
│   └── insurance_claims.csv
├── src/
│   ├── preprocessing.py   # Data cleaning
│   ├── random_forest.py   # Model definitions
│   └── ...
├── templates/
│   ├── home.html          # Form page
│   └── result.html        # Result page
└── notebooks/
    └── eda.ipynb          # Exploratory analysis
```

## Contributing

1. Fork the repo
2. Create a feature branch
3. Commit changes
4. Push and create a PR

## License

MIT License - see LICENSE file for details.

## Contact

For questions or issues, open a GitHub issue or contact the maintainer.