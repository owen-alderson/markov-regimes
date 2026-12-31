# markov-regimes

A two-state Markov-switching model of market regimes, built from scratch in NumPy.

Markets have calm stretches and turbulent ones. Nobody announces which one today belongs to: you only see the returns. A Markov-switching model (Hamilton, 1989) treats the regime as a hidden state and infers it from those returns.

The model is being built in steps. So far the repository has the Markov chain and a simulator, which produces returns whose true regimes are known. The estimation code that comes next can be tested against that known answer.

## The Markov chain

Each day the market is in one regime, and the chance of each regime tomorrow depends only on the regime today. Those chances form a transition matrix. For example:

| | Calm tomorrow | Turbulent tomorrow |
|---|---:|---:|
| **Calm today** | 98% | 2% |
| **Turbulent today** | 5% | 95% |

Two facts follow from the matrix alone:

- **How long a regime lasts.** A regime that ends with probability 2% a day lasts 1 / 0.02 = 50 days on average. The turbulent one lasts 1 / 0.05 = 20.
- **How common each regime is.** In the long run the market spends 50 / (50 + 20) = 71% of days calm and 29% turbulent.

## Why it suits returns

Within a regime, returns are drawn from a normal distribution with that regime's mean and volatility. Switching between two normal distributions is enough to reproduce two well-known features of real daily returns that a single normal distribution cannot:

- **Volatility clustering.** Big moves follow big moves, because regimes persist. With the matrix above and daily volatilities of 0.7% and 2%, squared returns have a one-day autocorrelation of 0.19, while the returns themselves have none.
- **Fat tails.** The same example has a kurtosis of 6.4, against 3 for a normal distribution.

These are the numbers for the example, not estimates from market data.

## Usage

Requires Python 3.11+.

```bash
pip install -e '.[dev]'
pytest
ruff check . && ruff format --check .
```

```python
import numpy as np
from markov_regimes.chain import simulate_regimes, simulate_returns

rng = np.random.default_rng(0)
transition = np.array([[0.98, 0.02], [0.05, 0.95]])
regimes = simulate_regimes(transition, days=1000, rng=rng)
returns = simulate_returns(regimes, means=[0.0005, -0.0005], vols=[0.007, 0.020], rng=rng)
```

## References

- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357-384.
- Rydén, T., Teräsvirta, T., & Åsbrink, S. (1998). Stylized facts of daily return series and the hidden Markov model. *Journal of Applied Econometrics*, 13(3), 217-244.

## License

MIT
