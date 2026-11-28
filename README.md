# Energy Price Forecasting System

A complete machine learning pipeline for energy price forecasting with multiple neural network architectures and flexible target prediction capabilities.

## Overview

This system provides an end-to-end solution for predicting energy prices using advanced feature engineering, multiple model architectures, and flexible target configurations. It's designed to handle both single-target and multi-target predictions with various neural network approaches.

## System Components

### 1. Feature Engineering Pipeline (preprocessing.py)

**Purpose**: Transforms raw energy data into enriched features suitable for machine learning

**Key Features:**
- **Data Sanitization**: Handles datetime conversion, sorts chronologically, manages binary flags
- **Calendar Features**: Extracts temporal patterns including cyclical encodings and Fourier harmonics
- **Rolling Statistics**: Creates moving averages, standard deviations, min/max values over multiple windows
- **Feature Interactions**: Generates meaningful combinations like demand × temperature, calendar × weather
- **Lag Features**: Creates historical lookback features with configurable lag periods
- **Data Cleaning**: Handles infinite values and missing data with multiple strategies

**Preprocessing Steps:**
1. Sanitize data and establish datetime index
2. Add comprehensive calendar features with cyclical encoding
3. Calculate rolling statistics for key variables
4. Create interaction terms between important features
5. Generate lagged features for temporal dependencies
6. Clean and finalize dataset

**Configuration Options:**
- Customizable lag periods for different variables
- Flexible rolling window sizes
- Optional Fourier harmonics for seasonal patterns
- Choice to keep or exclude potentially leaky columns
- Multiple missing data handling strategies

### 2. Data Pipeline (data.py)

**Purpose**: Creates supervised datasets with flexible target configurations and handles data splitting

**Target Modes:**
- **Single Target**: Predict just RRP (Regional Reference Price)
- **All RRP**: Predict all RRP-related columns simultaneously
- **Custom**: Specify exactly which columns to predict

**Key Capabilities:**
- **Multi-Target Support**: Handle single or multiple prediction targets
- **Sequence Creation**: Generate 3D sequences for transformer models
- **Dual Preparation**: Creates both 2D tabular and 3D sequential datasets
- **Chronological Splitting**: Proper time series train/validation/test splits
- **Feature Scaling**: StandardScaler fitted only on training data
- **Data Persistence**: Save and load processed datasets

**Data Flow:**
1. Load preprocessed data from CSV
2. Create supervised dataset with future targets
3. Generate sequences for transformer models (optional)
4. Split data chronologically into train/val/test
5. Scale features using training statistics
6. Save processed data for model training

**Configuration:**
- Flexible target selection modes
- Configurable prediction horizons
- Adjustable train/validation/test ratios
- Sequence length control for transformers
- Feature exclusion options

### 3. Neural Network Models (model.py)

**Purpose**: Multiple neural network architectures for comprehensive model comparison

**Available Architectures:**

**Standard Network**
- Traditional feed-forward architecture
- Configurable hidden layers with batch normalization
- Dropout regularization
- Best for: Baseline comparisons, interpretable results

**Residual Network**
- Skip connections between layers
- Handles vanishing gradient problems
- Deeper network capabilities
- Best for: Complex pattern recognition, deep learning benefits

**MLP Complex**
- Expanded multi-layer perceptron
- Three sub-layers per block (expand → compress → expand)
- Heavy regularization
- Best for: Rich feature interactions, robust predictions

**Transformer**
- Conv1D feature mixing
- Multi-head attention mechanisms
- Handles sequential dependencies
- Best for: Long-range temporal patterns, sequence modeling

**Model Features:**
- **Multi-Target Prediction**: All architectures support multiple outputs
- **Automatic Comparison**: Side-by-side performance evaluation
- **Smart Data Routing**: 2D data for standard models, 3D for transformers
- **Comprehensive Metrics**: RMSE, MAE, R², AIC, parameter counts
- **Model Persistence**: Save/load trained models with configurations

**Training Features:**
- Early stopping with patience
- Learning rate reduction on plateau
- Model checkpointing for best weights
- Configurable batch sizes and epochs
- Reproducible results with seed control

## Usage Workflow

### Step 1: Preprocess Raw Data
```python
from preprocessing import preprocess_data

# Transform raw data into ML-ready features
processed_df = preprocess_data(
    input_csv="raw_energy_data.csv",
    output_csv="preprocessed_data.csv",
    keep_leaky=False  # Exclude potentially leaky columns
)
```

### Step 2: Prepare Training Data
```python
from data import DataConfig, SupervisedDataset

# Configure target prediction
config = DataConfig(
    target_mode="single",  # or "all_rrp" or "custom"
    target_col="RRP",
    horizon=1,  # Predict 1 step ahead
    sequence_length=24  # For transformer models
)

# Prepare datasets
dataset = SupervisedDataset(config)
data_2d, data_3d = dataset.prepare_for_multiple_models("preprocessed_data.csv")
```

### Step 3: Train Multiple Models
```python
from model import ModelConfig, train_multiple_models

# Configure model training
model_config = ModelConfig(
    hidden_layers=(256, 128, 64),
    learning_rate=1e-3,
    epochs=100,
    dropout_rate=0.2
)

# Train all architectures
results = train_multiple_models(
    train_data=data_2d[0],
    val_data=data_2d[1], 
    test_data=data_2d[2],
    base_config=model_config,
    data_3d=data_3d,  # For transformer
    model_types=["standard", "residual", "mlp_complex", "transformer"]
)
```

### Step 4: Model Comparison
The system automatically provides comprehensive model comparison:
- Performance metrics across all architectures
- Training/validation/test scores
- Model complexity (parameter counts)
- AIC scores for model selection

## Configuration Options

### Preprocessing Configuration
- **Lag Periods**: Customize lookback windows for each variable
- **Rolling Windows**: Set statistical calculation periods
- **Calendar Features**: Enable/disable Fourier harmonics
- **Interactions**: Control feature combination generation
- **Missing Data**: Choose handling strategy

### Data Pipeline Configuration
- **Target Selection**: Single, multiple, or custom targets
- **Prediction Horizon**: How far ahead to predict
- **Data Splits**: Train/validation/test ratios
- **Sequences**: Length for transformer models
- **Scaling**: Feature normalization options

### Model Configuration
- **Architecture**: Choose from 4 different network types
- **Layer Sizes**: Customize hidden layer dimensions
- **Regularization**: Dropout rates and batch normalization
- **Training**: Learning rates, epochs, early stopping
- **Optimization**: Adam optimizer with learning rate scheduling

## Output and Results

### Model Artifacts
- Trained model weights (best_model.keras)
- Model configurations (model_config.json)
- Training histories
- Feature scaling parameters

### Performance Metrics
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of Determination
- **AIC**: Akaike Information Criterion
- **Parameter Count**: Model complexity measure

### Data Artifacts
- Processed training/validation/test splits
- Feature names and scaling parameters
- Target column specifications
- Both 2D and 3D data formats

## System Advantages

### Flexibility
- Multiple target prediction modes
- Four different neural network architectures
- Configurable feature engineering pipeline
- Adaptable to different energy market contexts

### Robustness
- Proper time series validation
- Comprehensive feature engineering
- Multiple regularization techniques
- Automatic model comparison

### Scalability
- Efficient data processing
- Parallel model training capability
- Memory-efficient sequence handling
- Extensible architecture design

### Reliability
- Reproducible results with seed control
- Comprehensive error handling
- Data validation at each step
- Model persistence and recovery

## Best Practices

### Data Preparation
- Ensure chronological ordering of time series data
- Validate date column format and completeness
- Check for data gaps or irregularities
- Consider domain-specific feature requirements

### Model Selection
- Start with standard architecture for baseline
- Use transformer models for strong seasonal patterns
- Apply residual networks for complex relationships
- Try MLP complex for rich feature interactions

### Validation Strategy
- Maintain strict chronological splits
- Use validation set for hyperparameter tuning
- Reserve test set for final model evaluation
- Consider walk-forward validation for production

### Performance Monitoring
- Track both training and validation metrics
- Monitor for overfitting with early stopping
- Compare AIC scores for model selection
- Validate predictions on held-out periods

## Tuned run (November 2026)

```bash
uv sync --extra train
uv run --extra train python -m electricity.tune            # about 2 min
uv run uvicorn electricity.api:app                         # the API, with results/rnn_model.keras
docker build -t electricity . && docker run --rm -p 8080:8080 electricity
```

Next-day price, test = the last 207 days (2020-03-13 to 2020-10-05), scored once. Numbers in `results/tune.json`.

| | MAE | RMSE |
|---|---|---|
| Naive: today's price | 11.76 | 16.82 |
| Naive: mean of 7 days | 12.60 | 18.63 |
| Naive: same weekday last week | 17.68 | 24.18 |
| Ridge | 28.33 | 32.18 |
| LightGBM, features as before | 12.60 | 17.28 |
| **LightGBM, fixed features** | **10.90** | **15.24** |
| Standard network, features as before | 14.36 | 18.92 |
| Standard network, fixed features | 15.76 | 20.91 |

- The fixed features help LightGBM: MAE difference, 95% interval -2.87 to -0.32 (blocks of one week).
- Against "today's price" it is **not clear yet**: -1.53 to +0.06. Neither network beats it.
- The test days are calm (no price above the 99th percentile of the training days, 194.70). The cross-validation MAE inside the training days
  is about 31, so nothing here says the model can predict spikes.
- A shuffled target gives MAE 23.72.

Changed: today's price and the next day's calendar are features · sequences end on the day before the target (they were one
day off) · missing weather is filled from the day before instead of dropping rows, which made "next day" skip days · the API
finds its model · Docker builds (uv; it needed a missing `requirements.txt`) · `fillna(method=...)` replaced.

## Next-day forecasting with context series (Darts + scikit-learn adapters, November 2026)

Everything goes through **Darts**: it turns the price series and its covariates into a table (lags of the price, lags of
the context series, the calendar of the target day) and accepts **any scikit-learn regressor**. Our own low-level
adapters in `electricity/adapters.py` (`BaseEstimator` + `RegressorMixin`, no skorch / scikeras) put a **Keras**
network, a **PyTorch** network and a pretrained time-series transformer (**Chronos-Bolt**) behind the same `fit(X, y)` /
`predict(X)` as linear regression and LightGBM.

```bash
uv sync --extra forecast
uv run python -m electricity.sources            # new data: AEMO 2015 → today, 5 regions + weather + holidays (~15 min)
uv run python -m electricity.forecast_weather   # the weather FORECAST issued the day before (Open-Meteo archive, 2024 →)
uv run python -m electricity.forecast           # the whole ladder, walk-forward, both test windows → results/forecast.json
```

**New data** (`data/daily.parquet`, 4,322 days, 2015-01-01 → 2026-10-31, twice the Kaggle file): VIC price and demand
rebuilt from AEMO's public 5/30-min files (checked against the Kaggle file on 2,106 shared days: price correlation 0.997,
demand 0.99995), plus **context series**: NSW / SA / QLD / TAS prices, Melbourne weather, wind at 100 m in western
Victoria and South Australia (wind farms), public holidays; and the day-ahead **weather forecast** archive.

**How it is scored**: at the end of day t-1, forecast the average price of day t. `historical_forecasts(forecast_horizon=1)`
walks through every test day, refitting every 30-90 days on everything before. Past covariates are known up to
yesterday; future covariates only hold what is known in advance (calendar, holidays, the weather forecast). Intervals:
paired block bootstrap (weeks) against "tomorrow = today".

| step | model | MAE 2020 window (207 d) | MAE last 12 months (365 d) | vs "tomorrow = today", last 12 m [95%] |
|---|---|---|---|---|
| baseline | tomorrow = today | 11.23 | 29.33 | |
| baseline | same day last week | 17.05 | 44.07 | worse |
| ML | linear (lags + context) | 15.31 | 26.97 | noise [−4.8, +0.5] |
| ML | LightGBM, no context | 10.45 | 25.71 | better [−5.4, −2.2] |
| ML | **LightGBM + context**, target = change | **10.01** | **24.29** | **better [−6.6, −3.7]** |
| DL (our adapter) | PyTorch MLP | 10.18 | 24.58 | better [−5.9, −3.3] |
| DL (our adapter) | Keras MLP | 10.64 | 25.09 | better [−5.4, −2.9] |
| DL (Darts, PyTorch) | TiDE | 11.14 | 30.41 | noise [−1.2, +4.1] |
| transfer learning | Chronos-Bolt zero-shot (adapter) | 10.68 | 26.51 | better [−4.6, −0.8] |
| **new data** | **LightGBM + context + day-ahead weather FORECAST** | n/a (archive starts 2024) | **17.70** | **−40%** [−13.5, −9.7] |
| own model | LightGBM + context + OUR weather forecast (a LightGBM per weather variable, measured data only, upwind sites) | 9.90 | 24.00 | better [−6.9, −3.8]; vs no weather forecast: noise [−1.0, +0.5] |
| upper bound | + tomorrow's REAL weather (oracle, not usable) | 7.37 | 17.35 | −41% |

- The old repo's best on the 2020 window was 10.90 (`results/tune.json`); LightGBM with the context series: 10.01.
- **The weather forecast is the lever**: −6.6 $/MWh against LightGBM without it, interval [−8.0, −5.3], and almost all of
  the oracle's gain. Price follows demand and wind, and both follow tomorrow's weather.
- **Our own weather forecast** (measured data only, `own_weather()` in `forecast.py`) beats "tomorrow's weather = today's" by
  20-25% but is 3-5x less accurate than the official forecast (max temperature error 2.5 °C vs 0.7 °C; western-Victoria wind
  5.3 vs 1.4 km/h), and adds nothing measurable to the price (−0.3, noise). The weather forecast only helps when it is good:
  physics models on global observations beat one city's history.
- The context series help (with vs without: 24.29 vs 25.71); predicting the *change* from today or the level gives the
  same here; our Keras / PyTorch adapters work as well as LightGBM; Chronos beats "tomorrow = today" with no training on
  this data; TiDE needs more data or tuning.
- Why `electricity/darts.py` scored badly: it forecasts 250 days in one go instead of the next day, and passes lags of the
  price as *future* covariates (they leak). Kept for reference; `electricity/forecast.py` replaces it.
