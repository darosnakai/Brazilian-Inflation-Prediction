# IPCA Total - Machine Learning Models for Inflation Forecasting

This repository contains a complete implementation of machine learning models designed to forecast Brazil’s **IPCA (Broad National Consumer Price Index)** , using economic data from the **Central Bank of Brazil (BCB)** and the **Brazilian Institute of Geography and Statistics (IBGE)**.

The Jupyter Notebook files within this folders were used to have a more didactic approach towards the development of the models, as I was studying how to better develop these models and had to explain my reasoning to my supervisor. We notice that some models were not actually implemented in the 'final file' due to their high error metrics. 

## 📋 Project Overview

The project implements **four main regularized regression models** for inflation forecasting:
- **Lasso Regression**
- **Adaptive Lasso**
- **Elastic Net**
- **Adaptive Elastic Net**

All models use **91 independent variables**, categorized by economic type, with optimized transformations based on **Pearson correlation** with the target variable (Total IPCA).

---

## 📁 File Structure

### 🐍 Main Python Scripts

#### **1. consolidated_models_final.py**
- **Purpose**: Main consolidated file containing the class `IPCATotalModelRunner`
- **Contents**:
  - Full implementation of the four ML models
  - Hyperparameter optimization via grid search (manual trigger available)
  - Automatic feature transformation methods
  - Rolling window backtesting system
  - Ensemble methods (mean and median)
  - Performance comparison between models
- **Usage**: Foundation for dashboards, applications, and analyses

#### **2. ipca_dashboard.py**
- **Purpose**: Interactive web dashboard built with Dash (Plotly)
- **Features**:
  - Interactive model selection
  - Custom hyperparameter configuration
  - Analysis period selection
  - Automatic visualization of model results
  - CSV export functionality
  - Model performance comparison

#### **3. app.py**
- **Purpose**: Alternative (simpler) Dash dashboard version
- **Usage**: Basic result visualization

---

### 📊 Data Preprocessing Scripts

#### **4. bcb_dados_preprocessing.py**
- **Purpose**: Download and preprocess Central Bank (BCB) data
- **Contents**:
  - Connection to BCB API (`bcb` library)
  - Download of 80+ categorized time series:
    - Price indexes (IGP, IPC, INCC, IPA)
    - Monetary policy (Base money, SELIC)
    - External sector (Exchange rate, trade balance)
    - Economic activity (GDP, IBC-BR)
    - Credit and indebtedness
  - Lag structure defined by data availability

#### **5. ibge_dados_preprocessing.py**
- **Purpose**: Download and preprocess IBGE data
- **Contents**:
  - Monthly Retail Trade Survey (PMC) by sector
  - Industrial Physical Production Index (PIMPF)
  - Integration with IBGE’s SIDRA API

#### **6. ipca_boletim_focus.py**
- **Purpose**: Download inflation expectations from the Focus Bulletin
- **Contents**:
  - Market expectations for Total IPCA
  - Expectations for Core IPCA (Free Prices)
  - Mean, median, and standard deviation data of expectations

#### **7. otimizar_transformacao_ipcatotal.py**
- **Purpose**: Optimize transformations of independent variables
- **Contents**:
  - Tests 7 types of mathematical transformations (e.g., logarithmic, first difference, rolling mean, etc.)
  - Calculates Pearson correlation for each variable vs. target
  - Identifies and applies the transformation with the highest correlation
  - Exports final transformed datasets for model input

---

## 🧠 Model Details

All models are trained using **rolling window cross-validation**, simulating the passage of time and avoiding look-ahead bias.  
The system also supports **backtesting** to evaluate predictive stability across different time horizons.

Performance metrics include:
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)
- R² (Coefficient of Determination)
- Rank-based model comparison

---

## 📈 Dash Dashboard

The `ipca_dashboard.py` script creates a web interface that allows:
- Loading and comparing results from each model
- Setting custom hyperparameters for new training sessions
- Generating graphs (predicted vs. actual inflation)
- Exporting results in `.csv` format

To run locally:

```bash
python ipca_dashboard.py
```

Access the interface at: [http://127.0.0.1:8050](http://127.0.0.1:8050)

---

## ⚙️ Dependencies

Install dependencies with:

```bash
pip install -r requirements.txt
```

If you don’t have the file yet:

```bash
pip freeze > requirements.txt
```

Main libraries include:
- `pandas`, `numpy`
- `scikit-learn`
- `matplotlib`, `seaborn`
- `dash`, `plotly`
- `bcb` (for Central Bank data)
- `sidrapy` (for IBGE data)

---

## 📊 Data Sources

| Source | Description |
|--------|--------------|
| **BCB (Banco Central do Brasil)** | Monetary, credit, and macroeconomic indicators |
| **IBGE (Instituto Brasileiro de Geografia e Estatística)** | Price indexes, industrial and retail data |
| **Boletim Focus** | Market inflation expectations |

---

## 📦 Results and Outputs

All generated results are saved under `resultados de cada modelo/`, including:
- CSV files with predictions
- Hyperparameter grid results
- Correlation tables
- Transformation evaluation metrics

---

## 🤝 Contributing

Contributions are welcome!  
If you’d like to improve or extend this project, please open an issue or pull request.

---

## 🪪 License

This project is distributed under the **MIT License**.  
See the [LICENSE](LICENSE) file for details.
