# Cryptocurrency Strategy Backtester

A desktop application for cryptocurrency market-data analysis and historical strategy backtesting.

The project provides a modular Python architecture for loading market data, configuring trading strategies, simulating trade execution, managing portfolio margin, and analyzing backtest results.

**This application is designed for research and backtesting. It does not execute live trades or place orders on cryptocurrency exchanges.**

## Current Features

### Market Data

- Binance historical market-data provider.
- CSV market-data import.
- Local SQLite-based market-data cache.
- Market-data validation and quality checks.
- Support for historical OHLCV candles.

### Trading Strategies

Currently supported strategy configurations:

- Moving Average Crossover.
- RSI Threshold Crossover.

### Risk and Stop-Loss Management

- Fixed-percentage stop loss.
- ATR-based stop loss.
- Risk-based position sizing.

### Portfolio and Margin Management

- Isolated margin.
- Cross margin.
- Long and short positions.
- Leverage configuration.
- Collateral management.
- Maintenance margin and liquidation simulation.
- Configurable withdrawal policies.

### Backtesting and Analysis

- Historical strategy backtesting.
- Simulated order execution.
- Commission and slippage configuration.
- Equity curve and performance analysis.
- Trade and risk metrics.
- Strategy comparison.
- Backtest history persistence.

### Desktop GUI

The PyQt6 desktop application currently includes:

- Dashboard
- Backtesting
- Strategy Comparison
- History
- Results
- Settings

## Architecture

The project follows a modular, layered architecture with a `src`-based Python package structure.

Main modules:

| Module | Responsibility |
|---|---|
| `analytics` | Performance, trade, position, and risk analysis |
| `application` | Application workflows and backtest orchestration |
| `comparison` | Strategy-result comparison |
| `core` | Shared domain concepts and exceptions |
| `data` | Market-data models, providers, validation, and caching |
| `engine` | Backtesting execution engine |
| `execution` | Order creation and execution simulation |
| `gui` | PyQt6 desktop interface and background workers |
| `indicators` | Technical indicators |
| `persistence` | Application settings, database management, and history |
| `portfolio` | Positions, sizing, margin, and collateral management |
| `risk` | Stop-loss and risk-management components |
| `strategies` | Trading strategy implementations |

The architecture is intended to support incremental extension without requiring a complete rewrite of existing components.

## Technology Stack

- Python 3.10+
- PyQt6
- NumPy
- pyqtgraph
- Requests
- SQLite
- pytest
- pytest-qt

## Requirements

- Python 3.10 or newer
- pip
- Internet connection for retrieving historical data from Binance

## Installation

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/Hosseinitalab/crypto-strategy-backtester.git
cd crypto-strategy-backtester
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Running the Application

From the project root:

```bash
python -m backtester.gui.main
```

## Running Tests

Run the complete test suite:

```bash
python -m pytest
```

Run unit tests:

```bash
python -m pytest tests/unit
```

Run integration tests:

```bash
python -m pytest tests/integration
```

## Development Roadmap

The project is being developed incrementally toward a more comprehensive quantitative trading and AI research platform.

Planned development areas include:

1. **Market Data Management**
   - Dataset catalog and lifecycle management.
   - Immutable dataset versions and snapshots.
   - Advanced data-quality reporting.
   - Additional exchange integrations.

2. **Experiment Management**
   - Reproducible experiment configurations.
   - Experiment tracking and artifact management.
   - Dataset and strategy version references.

3. **Advanced Analytics**
   - More comprehensive performance and risk diagnostics.
   - Improved comparison and reporting capabilities.

4. **Machine Learning Infrastructure**
   - Data preparation and feature engineering.
   - Model training and evaluation workflows.
   - Reproducible ML experiments.

5. **AI-Assisted Quantitative Research**
   - Research-oriented strategy analysis.
   - Data-driven strategy evaluation.
   - AI-assisted portfolio and strategy research.

These are planned capabilities and should not be interpreted as features already available in the current release.

## Project Status

The existing backtesting engine, portfolio and margin components, market-data providers, persistence layer, and desktop GUI form the foundation of the project.

Development prioritizes incremental improvements, maintainable architecture, regression testing, and practical product capabilities.

## Disclaimer

Backtesting results are historical simulations. They do not guarantee future performance. Actual trading involves market, liquidity, execution, and other risks.
