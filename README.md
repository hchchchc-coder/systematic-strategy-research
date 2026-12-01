
# Systematic Strategy Research

### Multi-Asset Forecasting, Risk Modelling and Portfolio Optimisation

A quantitative research framework investigating the effectiveness of statistical methods, machine learning and deep learning in systematic portfolio construction.

The project integrates cross-sectional return forecasting, volatility prediction, dynamic covariance estimation and transaction-cost-aware portfolio optimisation within a chronological evaluation framework.

## 1. Research Objectives

- Evaluate the predictive performance of classical machine learning and neural networks on daily asset returns.
- Compare statistical and machine learning approaches to volatility forecasting.
- Construct diversified portfolios using constrained mean-variance optimisation.
- Investigate strategy robustness under different transaction cost assumptions.
- Assess generalisation using a reserved holdout dataset.

## 2. Dataset

Daily adjusted OHLCV market data obtained through Yahoo Finance.

| Dataset | Period |
|---|---|
| Development | January 2005 – December 2025 |
| Holdout | January 2026 – November 2026 |
| Return forecasting observations (development) | 46,449 |
| Return forecasting observations (holdout) | 2,034 |
| Development out-of-sample trading days | 4,301 |
| Holdout trading days | 226 |

### Asset Universe

Nine established US sector ETFs:

| Ticker | Sector |
|---|---|
| XLB | Materials |
| XLE | Energy |
| XLF | Financials |
| XLI | Industrials |
| XLK | Technology |
| XLP | Consumer Staples |
| XLU | Utilities |
| XLV | Health Care |
| XLY | Consumer Discretionary |

SPY is used as a broad-market reference and buy-and-hold benchmark.

## 3. Research Framework

```mermaid
flowchart TD
    A[Historical Market Data] --> B[Feature Engineering]
    B --> C[Return Forecasting]
    B --> D[Volatility Forecasting]
    A --> E[EWMA Covariance Estimation]
    C --> F[Constrained Portfolio Optimisation]
    E --> F
    F --> G[Transaction-Cost-Aware Backtesting]
    G --> H[Benchmark Comparisons]
    G --> I[Robustness Analysis]
    G --> J[Holdout Evaluation]
```

### Feature Engineering

The return forecasting dataset contains 26 predictive features:

- Multi-horizon momentum
- Rolling historical volatility
- Trading volume z-scores
- Intraday and overnight returns
- Normalised daily price ranges
- Moving-average trends
- Market-relative momentum
- Cross-sectional percentile ranks
- Broad-market momentum and volatility

The volatility forecasting dataset additionally incorporates historical and EWMA volatility estimates, producing 28 input features.

### Execution Timing

Features are constructed using information available by the close of trading date \(t\).

The return prediction target corresponds to the subsequent open-to-open holding period:

$$
r_t = \frac{O_{t+2}}{O_{t+1}}-1.
$$

Portfolio rebalancing is modelled at the opening of date \(t+1\), using previously generated return forecasts and covariance estimates.

### Validation

- Five-fold expanding-window walk-forward validation.
- Trading-date-level splitting across all assets.
- Two-day purge gap for return forecasting.
- Twenty-one-day purge gap for volatility forecasting.
- Training-only feature and target standardisation.
- Reserved 2026 holdout with fixed model configurations.

## 4. Forecasting Models

### Return Forecasting

| Model | Configuration |
|---|---|
| Ordinary Least Squares | Linear regression |
| Ridge Regression | L2 regularisation, alpha = 10 |
| Random Forest | 100 trees, maximum depth 6 |
| Gradient Boosting | 100 estimators, learning rate 0.03 |
| Multilayer Perceptron | PyTorch neural network |

### Neural Network Architecture

```text
Input Features
      |
Linear (64) + ReLU + Dropout
      |
Linear (32) + ReLU + Dropout
      |
Linear (16) + ReLU
      |
Linear (1)
```

Training configuration:

- Mean squared error loss
- AdamW optimiser
- Learning rate: 0.001
- Weight decay: 0.001
- Dropout probability: 0.2
- Batch size: 256
- Training epochs: 30

### Volatility Forecasting

The prediction target is annualised realised volatility over the next 20 executable daily holding periods:

$$
\sigma_t =
\sqrt{
\frac{252}{20}
\sum_{k=0}^{19} r_{t+k}^{2}
}.
$$

Four forecasting approaches are compared:

- Historical realised volatility
- Exponentially weighted moving average (EWMA)
- Ridge regression
- Multilayer perceptron

Machine learning models predict log volatility, with predictions transformed back into volatility units.

## 5. Portfolio Construction

### Dynamic Covariance Estimation

Daily covariance matrices are estimated using an exponentially weighted second-moment estimator:

$$
\Sigma_t =
\beta \Sigma_{t-1}
+
(1-\beta)r_t r_t^\top,
$$

where the decay factor is 0.94.

The recursion preserves positive semidefiniteness and incorporates changing cross-asset dependencies.


### Constrained Mean-Variance Optimisation

Portfolio weights are obtained by solving:

```math
\max_w \left[ w^\top \hat{\mu}_t - \frac{\lambda}{2} w^\top \Sigma_t w - c \lVert w-w_{\mathrm{prev}}\rVert_1 \right]
```

subject to:

```math
\sum_i w_i = 1, \qquad 0 \leq w_i \leq 0.30.
```


The baseline configuration uses:

| Parameter | Value |
|---|---:|
| Risk aversion | 10 |
| Transaction cost | 5 basis points |
| Maximum asset allocation | 30% |
| Short selling | Not permitted |

The non-differentiable L1 turnover penalty is reformulated using auxiliary variables, resulting in a convex quadratic programme with linear constraints.

Optimisation is performed using SciPy's SLSQP solver with analytical objective gradients and constraint Jacobians.

Transaction cost calculations account for portfolio weight drift between consecutive rebalances.

## 6. Empirical Results

### Return Forecasting

Development-period out-of-sample results:

| Model | R² | Pearson IC | Mean Rank IC |
|---|---:|---:|---:|
| OLS | -0.0564 | 0.0185 | 0.0169 |
| Ridge | -0.0539 | 0.0206 | 0.0160 |
| Random Forest | -0.0686 | 0.0059 | 0.0191 |
| Gradient Boosting | -0.0731 | -0.0025 | 0.0252 |
| MLP | -0.1471 | -0.0362 | 0.0109 |

Daily return forecasting exhibits weak predictive performance. More complex models do not consistently outperform linear regression.

Mean Rank IC excludes dates with undefined rank correlations. Coverage statistics are provided in the accompanying results file.

### Volatility Forecasting

| Model | R² | RMSE | MAE | IC |
|---|---:|---:|---:|---:|
| Historical | 0.3401 | 0.0896 | 0.0562 | 0.6874 |
| EWMA | **0.3858** | **0.0864** | **0.0541** | **0.7045** |
| Ridge | -11.3229 | 0.3871 | 0.0842 | 0.4562 |
| MLP | -1.1782 | 0.1627 | 0.0599 | 0.5748 |

EWMA achieves the strongest volatility forecasting performance.

Distributional diagnostics reveal extreme upper-tail predictions from the machine learning models, amplified by the exponential transformation of predicted log volatility.

### Development Portfolio Performance

All results incorporate the baseline transaction cost assumption.

| Strategy | CAGR | Volatility | Sharpe | Max Drawdown |
|---|---:|---:|---:|---:|
| OLS | 12.31% | 15.92% | 0.809 | -32.66% |
| Ridge | 12.07% | 15.93% | 0.795 | -31.94% |
| Random Forest | 13.63% | 14.98% | 0.928 | -32.69% |
| Gradient Boosting | 13.73% | 14.95% | **0.936** | -36.76% |
| MLP | 13.05% | 16.02% | 0.846 | -33.03% |
| Minimum Variance | 12.45% | **13.80%** | 0.919 | **-28.18%** |
| Equal Weight | 14.22% | 17.29% | 0.856 | -34.62% |
| SPY | **15.40%** | 17.61% | 0.902 | -32.05% |

Minimum Variance denotes transaction-cost-penalised risk-only optimisation with expected returns set to zero.

### Cumulative Portfolio Wealth

![Cumulative Portfolio Wealth](figures/equity_curves.png)

### Risk-Return Comparison

![Risk Return Comparison](figures/risk_return.png)

### Portfolio Drawdowns

![Portfolio Drawdowns](figures/drawdowns.png)

### Transaction Cost Robustness

Portfolio allocations are independently reoptimised under each transaction cost assumption.

| Cost (bps) | Gradient Boosting | Random Forest | MLP | Minimum Variance |
|---:|---:|---:|---:|---:|
| 0 | 0.9997 | 1.0366 | 0.9935 | 0.9916 |
| 1 | 0.9613 | 1.0108 | 0.9021 | 0.9564 |
| 5 | 0.9356 | 0.9281 | 0.8464 | 0.9193 |
| 10 | 0.8633 | 0.8360 | 0.8355 | 0.9342 |
| 20 | 0.8186 | 0.8659 | 0.7729 | 0.9326 |

![Transaction Cost Sensitivity](figures/cost_sensitivity.png)

Risk-only portfolio construction exhibits greater robustness under higher transaction costs.

### Independent 2026 Holdout

Model configurations and portfolio parameters are retained from the development experiments.

| Strategy | Total Return | Sharpe | Max Drawdown |
|---|---:|---:|---:|
| OLS | 9.25% | 0.866 | -6.19% |
| Ridge | 9.40% | 0.877 | -6.24% |
| Random Forest | 15.37% | 1.540 | -6.31% |
| Gradient Boosting | **17.16%** | **1.749** | -6.69% |
| MLP | 6.55% | 0.639 | -9.36% |
| Minimum Variance | 15.32% | 1.569 | **-5.65%** |
| Equal Weight | 13.38% | 1.399 | -5.76% |
| SPY | 6.50% | 0.569 | -9.70% |

## 7. Key Findings

1. Daily asset returns are difficult to predict using the selected features.
2. Volatility exhibits substantially stronger predictive structure.
3. Classical statistical risk estimators outperform the tested machine learning volatility models.
4. Ensemble-based portfolios achieve competitive observed risk-adjusted performance.
5. Risk-only optimisation remains highly competitive, particularly under higher transaction costs.
6. The incremental contribution of machine learning over risk-based allocation remains statistically unproven.

## 8. Repository Structure

```text
systematic-strategy-research/
├── features.py
├── model.py
├── neural_models.py
├── risk.py
├── portfolio.py
├── backtest.py
├── portfolio_research.py
├── risk_research.py
├── holdout_research.py
├── robustness.py
├── multi_asset_loader.py
├── visualise.py
├── tests/
├── results/
├── figures/
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

### Core Modules

| Module | Purpose |
|---|---|
| features.py | Asset-level and cross-sectional feature engineering |
| model.py | Walk-forward validation and forecasting metrics |
| neural_models.py | PyTorch model architecture and training |
| risk.py | Dynamic covariance estimation |
| portfolio.py | Constrained portfolio optimisation |
| backtest.py | Sequential portfolio simulation |

## 9. Reproducibility

Tested using Python 3.12.

### Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Data Acquisition

```bash
python multi_asset_loader.py
```

Historical market datasets are downloaded locally and are not included in the repository.

### Run Research Experiments

```bash
python portfolio_research.py
python risk_research.py
python robustness.py
python holdout_research.py
python visualise.py
```

The main portfolio experiment must be executed before the robustness and visualisation scripts, as these reuse its generated outputs.

### Run Unit Tests

```bash
python -m pytest tests/ -v
```

The test suite contains 12 tests covering:

- Portfolio constraint satisfaction
- Optimisation behaviour
- Covariance positive semidefiniteness
- Covariance estimation causality
- Chronological validation splits
- Multi-asset date separation
- Portfolio return accounting
- Transaction costs
- Portfolio weight drift
- Feature causality

## 10. Limitations

- Retrospectively adjusted public market data is not equivalent to verified point-in-time institutional data.
- The selected sector universe may introduce selection bias.
- R² uses the realised evaluation-sample mean as its reference rather than an executable historical forecast.
- Overlapping volatility prediction targets introduce statistical dependence.
- Transaction costs are modelled using a simplified proportional approximation.
- The backtest assumes access to opening prices for portfolio sizing and execution at those same prices.
- Market impact and execution slippage are not explicitly modelled.
- Sharpe ratios assume a zero risk-free rate.
- Neural network training uses fixed hyperparameters without validation-based early stopping.
- The holdout period is relatively short.
- Statistical significance of incremental portfolio performance has not been established.
- Historical data revisions and differences in software environments may affect reproducibility.

This project is intended for quantitative research and educational purposes, not as an investment recommendation.

## 11. Technical Stack

Python · NumPy · pandas · SciPy · scikit-learn · PyTorch · Matplotlib · pytest · yfinance

## Acknowledgements

The initial motivation for this research came from the Deep-ML exercise "Honest Backtesting: A Walk-Forward Signal Evaluator". The subsequent multi-asset forecasting, volatility modelling and portfolio optimisation framework substantially extends that starting point.
