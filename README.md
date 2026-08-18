# DeepMonte

**Pricing European options with a neural network trained on Monte Carlo simulations — trading simulation time for near-instant inference.**

## Overview

DeepMonte explores whether a deep neural network can learn to approximate Monte Carlo option pricing while being dramatically faster at inference time. It:

1. Visualizes the underlying stochastic process (Geometric Brownian Motion) used to model stock prices.
2. Generates a labeled dataset of European call option prices via brute-force Monte Carlo simulation across randomized market parameters.
3. Trains a feedforward neural network to regress option price directly from those parameters.
4. Benchmarks the trained network against Monte Carlo simulation on both **accuracy** and **speed**.

The core idea: Monte Carlo pricing is accurate but computationally expensive (thousands of simulated paths per price). Once a neural network has learned the pricing function from enough Monte Carlo–generated examples, it can produce prices in a single forward pass — no simulation required at inference time.

## Demonstration

Geometric Brownian Motion: 100 Simulated Stock Paths
<img width="1189" height="590" alt="Image" src="https://github.com/user-attachments/assets/9c5552e1-e203-4bd9-a6f3-d5bba77ec0c7" />

Model Accuracy & Inference Speed
<img width="1390" height="591" alt="Image" src="https://github.com/user-attachments/assets/1a90dfb7-765c-43ef-8c58-054c8ba680af" />

## How it works

### 1. Geometric Brownian Motion (GBM)
Stock price paths are simulated using the standard GBM discretization:

```
S(t+dt) = S(t) * exp[(μ − 0.5σ²)dt + σ√dt · Z]
```

where `Z` is a standard normal random shock. The notebook first visualizes 100 simulated one-year price paths to illustrate the process before using it for data generation.

### 2. Monte Carlo dataset generation
For each training example, five parameters are drawn randomly:

| Parameter | Symbol | Range |
|---|---|---|
| Stock price | `S` | 50 – 150 |
| Strike price | `K` | 50 – 150 |
| Time to expiry (years) | `T` | 0.1 – 2.0 |
| Risk-free rate | `r` | 0.01 – 0.10 |
| Volatility | `σ` | 0.10 – 0.50 |

For each parameter set, a European call option price is computed by simulating 10,000 GBM terminal price paths, taking the discounted mean payoff:

```
price = e^(−rT) · mean(max(S_T − K, 0))
```

This produces a dataset of 10,000 `(S, K, T, r, σ) → price` examples, with the full generation time recorded as the Monte Carlo baseline.

### 3. Neural network
Inputs are standardized (`StandardScaler`) and split 80/20 into train/test sets. The model is a small fully connected regressor:

```
Input(5) → Dense(64, relu) → Dense(64, relu) → Dense(32, relu) → Dense(1, linear)
```

Trained with the Adam optimizer and MSE loss for 30 epochs.

### 4. Evaluation
The notebook compares:
- **Accuracy** — predicted vs. true Monte Carlo price on the held-out test set (scatter plot against the perfect-prediction line).
- **Speed** — total time for Monte Carlo to price the test set vs. total time for the trained network to do the same via a single batched `predict()` call, reported as an explicit speedup factor.

## Results

Running the notebook produces:
- A GBM path visualization (100 simulated stock price trajectories).
- A predicted-vs-actual price scatter plot showing model accuracy against the Monte Carlo ground truth.
- A log-scale bar chart comparing Monte Carlo simulation time vs. neural network inference time for the same batch of options, along with a printed speedup multiplier.

## Requirements

```
numpy
tensorflow
scikit-learn
matplotlib
seaborn
```

## Usage

Open `DeepMonte.ipynb` in Jupyter, Google Colab, or any compatible notebook environment and run all cells in order:

```bash
jupyter notebook DeepMonte.ipynb
```

Cell 1 sets up imports and visualizes GBM paths. Cell 2 generates the Monte Carlo dataset, trains the network, and produces the accuracy/speed comparison.

## Notes & possible extensions

- Currently prices only **European call options**; puts or other payoffs would need a modified payoff function in the data generator.
- Pricing accuracy is bounded by the Monte Carlo labels themselves (10,000 paths per label introduces some simulation noise).
- Natural next steps: compare against the closed-form Black–Scholes price, add American/Asian option support, experiment with larger networks or ensembles, or export the trained model for deployment.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.



