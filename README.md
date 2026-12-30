# AI-Powered Sales Analytics Assistant

A comprehensive sales analytics platform built with **Streamlit**, **DuckDB**, **Gemini API**, and **Optuna** for hyperparameter tuning.

## 🚀 Features

- **Data Profiling & Quality Checks** - Automated data cleaning, profiling, and quality assessment using Pandas, NumPy, and DuckDB
- **Statistical Analysis** - Normality tests, stationarity tests, segment comparisons, correlation analysis, seasonal decomposition, and outlier detection using SciPy and Statsmodels
- **Machine Learning** - Revenue/profit prediction with Random Forest, Gradient Boosting, and Ridge Regression; hyperparameter optimization with Optuna
- **Forecasting** - ARIMA and Holt-Winters exponential smoothing for sales forecasting
- **AI-Powered Explanations** - Business-friendly insights using Google Gemini API with prompt engineering
- **Rule-Based Fallback** - Works without API keys using built-in business logic
- **SQL Interface** - Read-only DuckDB queries for custom analysis
- **Interactive Dashboard** - Plotly visualizations with executive KPIs

## 📊 Dataset

Uses the **Global Retail Sales Analytics Dataset** from Kaggle (25,000 records, 24 columns):
- Transaction data: Date, Country, Region, City, Coordinates
- Product hierarchy: Category, Sub-Category, Name, ID
- Customer: Segment, ID, Name
- Order: ID, Priority, Quantity, Pricing, Discounts, Shipping
- Financial: Revenue, Profit, Margin
- Operations: Shipping Mode, Payment Method

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Web Framework | Streamlit |
| SQL Engine | DuckDB (in-memory) |
| Data Processing | Pandas, NumPy |
| Statistics | SciPy, Statsmodels |
| Machine Learning | Scikit-learn |
| Hyperparameter Tuning | Optuna |
| AI/LLM | Google Gemini API |
| Visualizations | Plotly |
| Environment | python-dotenv |

## 📦 Installation

```bash
# Clone/navigate to project
cd project

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

## 🔑 API Key Setup

1. Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Add it to your `.env` file:
   ```
   GEMINI_API_KEY=your_actual_key_here
   ```

**Note**: The app works without an API key using rule-based fallback explanations.

## ▶️ Running the App

```bash
streamlit run src/app.py
```

The app will open at `http://localhost:8501`

## 📁 Project Structure

```
project/
├── src/
│   ├── app.py                 # Main Streamlit application
│   ├── modules/
│   │   ├── data_loader.py     # Data loading, cleaning, profiling (DuckDB)
│   │   ├── statistical_analysis.py  # Stats tests, forecasting (SciPy, Statsmodels)
│   │   ├── ml_model.py        # ML models with Optuna tuning
│   │   └── ai_explainer.py    # Gemini API + rule-based explanations
├── data/                      # Dataset (auto-generated if not present)
├── .streamlit/config.toml     # Light and dark theme colours
├── requirements.txt           # Python dependencies
├── .env.example              # Environment template
└── README.md                 # This file
```

## 🎯 Usage Guide

### 1. Overview Tab
- Executive KPIs (Revenue, Profit, Margin, Orders, Customers)
- Revenue trends and category/country breakdowns
- AI-generated executive summary

### 2. Data Profile Tab
- Complete data quality assessment
- Column types, missing values, unique counts
- Categorical distributions
- AI data profile explanation

### 3. Statistics Tab
- Normality tests (Shapiro-Wilk, D'Agostino)
- Stationarity test (Augmented Dickey-Fuller)
- Segment comparison (ANOVA, Kruskal-Wallis, t-test, Mann-Whitney)
- Correlation analysis (Pearson, Spearman)
- Seasonal decomposition
- Outlier detection (IQR, Z-score)
- ARIMA & Holt-Winters forecasts
- AI statistical insights

### 4. ML Model Tab
- Train Random Forest, Gradient Boosting, or Ridge Regression
- Optuna hyperparameter optimization (configurable trials)
- Model evaluation (R², RMSE, MAE)
- Feature importance visualization
- Stability checking across runs
- AI model explanation

### 5. Forecasting Tab
- ARIMA and Holt-Winters models
- Configurable forecast horizon
- Confidence intervals
- Interactive forecast visualization
- AI forecast explanation

### 6. SQL Query Tab
- Read-only DuckDB queries
- Pre-built sample queries
- Custom query support
- CSV export

### 7. Q&A Tab
- Natural language questions about data (your own questions need a Gemini key; the sample questions also work without one)
- Context-aware AI answers
- Sample business questions

## 🔧 Configuration

Key settings in `src/app.py`:
- Default Optuna trials: 30 (adjustable in UI)
- Forecast horizon: 12 months (adjustable in UI)
- Cross-validation folds: 3
- Random seed: 42 (reproducible results)

## 🛡️ Security

- Read-only SQL queries (no DML/DDL allowed)
- API keys stored in environment variables
- Without a Gemini key, your data stays on your machine. With a key, summary figures and your questions are sent to Google's Gemini API
- Local DuckDB in-memory processing

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

MIT License - Feel free to use for learning and commercial projects.

## 🙏 Acknowledgments

- [Global Retail Sales Analytics Dataset](https://www.kaggle.com/datasets/faheem113141/global-retail-sales-analytics-dataset) by Muhammad Faheem Iqbal
- Google Gemini API for AI explanations
- Open source libraries: Streamlit, DuckDB, Pandas, SciPy, Statsmodels, Scikit-learn, Optuna, Plotly