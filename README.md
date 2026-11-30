# Neural Networks & Prescriptive Analytics 2026

## Project Title

**Deep Learning-Based Emergency Ambulance Demand Forecasting and Deployment Optimisation in Dublin**

**Project Status:** Weeks 1–7 Completed | Week 8 Pending

**Scheduled Progress:** 87.5%

---

## 1. Project Overview

This academic project investigates the application of deep learning and prescriptive analytics to emergency ambulance demand forecasting and simulated resource allocation across Dublin Fire Brigade station areas.

The project combines predictive analytics using three neural network architectures with prescriptive optimisation using two metaheuristic algorithms.

The predictive component estimates daily ambulance incident demand for individual station areas, while the prescriptive component investigates how a hypothetical fleet of ambulances could be distributed to minimise forecast demand exceeding assumed coverage capacity.

The project follows a structured eight-week development plan covering data exploration, preprocessing, neural network development, hyperparameter optimisation, resource allocation, comparative evaluation, sensitivity analysis and final reporting.

**Project Scope:** Academic research and simulation. The optimisation results do not represent actual Dublin Fire Brigade ambulance deployment recommendations.

### Key Project Achievements

| Performance Indicator | Result |
|---|---:|
| Historical ambulance incident records | 83,233 |
| Station areas | 14 |
| Neural network architectures | 3 |
| Metaheuristic optimisation algorithms | 2 |
| Selected forecasting model | Original GRU |
| Test MAE | 3.2273 |
| Test RMSE | 4.3782 |
| Forecasting MAE improvement | 20.36% |
| Simulated unmet demand reduction | 93.25% |
| Optimal predicted demand coverage | 98.20% |
| GA and SA optimality success rate | 100% |
| SA average runtime reduction | 68.83% |
| SA computational speedup | 3.21x |

---

## 2. Project Objectives

1. Explore and analyse historical ambulance incident data across Dublin station areas.
2. Prepare a reliable dataset for time-series forecasting and neural network development.
3. Develop and evaluate Multilayer Perceptron (MLP), Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) models.
4. Compare neural network performance against naive forecasting benchmarks.
5. Optimise neural network hyperparameters using Optuna.
6. Generate daily station-level ambulance demand forecasts.
7. Implement Genetic Algorithm (GA) and Simulated Annealing (SA) for hypothetical ambulance allocation.
8. Compare optimisation performance, convergence, reliability and solution quality.
9. Verify optimisation results using an exact mathematical optimisation approach.
10. Compare the computational efficiency of GA and SA using measured execution times.
11. Investigate the sensitivity of ambulance allocation to fleet size, assumed ambulance capacity and minimum station allocation constraints.
12. Evaluate the limitations, ethical considerations and practical implications of the proposed approach.
13. Develop an integrated predictive and prescriptive analytics decision-support framework.

---

## 3. Research Questions

- **RQ1:** How accurately can neural network architectures forecast daily ambulance incident demand across Dublin station areas?

- **RQ2:** Which of MLP, LSTM and GRU performs best under the selected evaluation criteria?

- **RQ3:** To what extent can hyperparameter optimisation improve neural network forecasting performance?

- **RQ4:** Can Genetic Algorithm and Simulated Annealing reduce hypothetical unmet demand compared with equal ambulance allocation?

- **RQ5:** How do GA and SA compare in terms of solution quality, consistency and computational effort?

Additional sensitivity experiments investigate the influence of fleet size, ambulance capacity and minimum station allocation constraints on predicted demand coverage.

---

## 4. Dataset

**Source:** Smart Dublin — Dublin Fire Brigade

**Dataset:** Dublin Fire Brigade Ambulance Incidents, 2025

**Data Source:** [Smart Dublin Open Data Portal](https://data.smartdublin.ie/)

**Local Dataset Filename:** `dfb-ambulance-incidents-2025.csv`

| Attribute | Description |
|---|---|
| Year | 2025 |
| Total incident records | 83,233 |
| Station areas | 14 |
| Historical period | 1 January – 31 December 2025 |
| Forecasting target | Daily ambulance incident count |
| Forecasting level | Individual station area |
| Original daily demand matrix | 365 days × 14 station areas |
| Data type | Historical emergency ambulance incident records |

### 4.1 Station Areas

The dataset contains the following 14 station areas:

1. Balbriggan
2. Blanchardstown
3. Dolphins Barn
4. Donnybrook
5. Dun Laoghaire
6. Finglas
7. Kilbarrack
8. North Strand
9. Phibsborough
10. Rathfarnharm
11. Skerries
12. Swords
13. Tallaght
14. Tara Street

Station names are retained as represented in the processed dataset.

### 4.2 Exploratory Data Analysis

Exploratory Data Analysis was conducted to investigate:

- Dataset structure and dimensions.
- Missing values.
- Date validity.
- Daily ambulance incident demand.
- Monthly ambulance incident demand.
- Station-level demand distribution.
- Incident criticality distribution.
- Zero-demand observations.
- Temporal demand patterns.
- Differences in demand across station areas.

### 4.3 Dataset Summary Statistics

| Statistic | Result |
|---|---:|
| Total ambulance incidents | 83,233 |
| Total calendar days | 365 |
| Average daily incidents | 228.04 |
| Daily demand standard deviation | 16.59 |
| Minimum daily incidents | 183 |
| Maximum daily incidents | 290 |
| Invalid dates | 0 |

### 4.4 Annual Station-Level Demand

| Station Area | Total Incidents |
|---|---:|
| Tallaght | 14,040 |
| Tara Street | 10,963 |
| Kilbarrack | 9,171 |
| Dolphins Barn | 8,763 |
| Phibsborough | 8,710 |
| Finglas | 7,614 |
| Rathfarnharm | 5,060 |
| Blanchardstown | 4,983 |
| North Strand | 4,272 |
| Swords | 3,627 |
| Donnybrook | 3,319 |
| Balbriggan | 1,251 |
| Skerries | 1,121 |
| Dun Laoghaire | 339 |
| **Total** | **83,233** |

### 4.5 Data Considerations

The dataset contains some station areas with zero-incident days.

These observations were retained, although potential reporting or operational differences require consideration when interpreting the results.

The dataset represents historical incident demand rather than actual ambulance availability, vehicle deployment, response times or patient outcomes.

The raw dataset is currently stored locally and has not been committed to the GitHub repository.

---

## 5. Data Preprocessing and Feature Engineering

Data preparation included:

- Date parsing and chronological sorting.
- Aggregation of incidents into daily station-level counts.
- Verification of the complete daily date range.
- Missing-value inspection.
- Generation of calendar-based predictors.
- Creation of historical lag features.
- Creation of rolling-average features.
- Chronological training, validation and testing splits.
- Numerical feature scaling.
- Station identifier encoding.
- Time-series sequence construction for recurrent neural networks.

### 5.1 Engineered Features

| Feature | Description |
|---|---|
| Day of week | Weekly demand patterns |
| Month | Monthly seasonality |
| Day of month | Calendar position |
| Weekend indicator | Weekday versus weekend |
| Day of year | Annual calendar position |
| Lag 1 | Previous day's demand |
| Lag 7 | Demand seven days earlier |
| Lag 14 | Demand fourteen days earlier |
| Rolling mean 7 | Previous seven-day average |
| Rolling mean 14 | Previous fourteen-day average |

Lag and rolling-average features use previous observations to avoid incorporating future demand into model inputs.

### 5.2 Dataset Transformation

| Processing Stage | Dimensions |
|---|---|
| Original daily demand matrix | 365 × 14 |
| Long-format station-level dataset | 5,110 × 13 |
| Feature-engineered modelling dataset | 4,914 × 13 |
| MLP training inputs | 3,430 × 24 |
| MLP validation inputs | 742 × 24 |
| MLP testing inputs | 742 × 24 |
| Recurrent training sequences | 3,430 × 14 × 1 |
| Recurrent validation sequences | 742 × 14 × 1 |
| Recurrent testing sequences | 742 × 14 × 1 |

### 5.3 Dataset Splitting

A chronological split was used instead of random splitting to preserve temporal ordering.

| Subset | Period | Records |
|---|---|---:|
| Training | 15 Jan – 16 Sep 2025 | 3,430 |
| Validation | 17 Sep – 8 Nov 2025 | 742 |
| Testing | 9 Nov – 31 Dec 2025 | 742 |
| **Total** | | **4,914** |

The first 14 days per station were excluded from the feature-engineered dataset to accommodate historical lag calculations.

### 5.4 Data Leakage Prevention

The following measures were implemented:

- Chronological dataset splitting.
- Historical lag features calculated using previous observations.
- Rolling-average features shifted to exclude current-day demand.
- Training-only fitting of MLP preprocessing transformations.
- Validation-based hyperparameter selection.
- Alignment of test predictions using station identifiers and dates.
- Separation of forecasting targets from model input features.

Recurrent neural network inputs were scaled using a fixed divisor of 50.0.

The initial test-set results were examined before subsequent hyperparameter optimisation. This prior exposure is acknowledged as an evaluation limitation.

---

## 6. Neural Network Models

Three neural network architectures were developed using PyTorch.

### 6.1 Multilayer Perceptron (MLP)

A feedforward neural network trained using numerical historical and calendar features alongside encoded station identifiers.

**Initial Architecture**

| Parameter | Configuration |
|---|---|
| Input features | 24 |
| First hidden layer | 64 neurons |
| Second hidden layer | 32 neurons |
| Activation function | ReLU |
| Output | Predicted daily incident count |
| Optimiser | Adam |
| Loss function | Mean Squared Error |
| Learning rate | 0.001 |
| Maximum training epochs | 200 |
| Early stopping patience | 20 |
| Trainable parameters | 3,713 |

### 6.2 Long Short-Term Memory (LSTM)

A recurrent neural network designed to learn temporal relationships from historical ambulance incident sequences.

**Initial Architecture**

| Parameter | Configuration |
|---|---|
| Sequence length | 14 days |
| Input features per time step | 1 |
| Hidden size | 64 |
| Recurrent layers | 2 |
| Dropout | 0.2 |
| Optimiser | Adam |
| Loss function | Mean Squared Error |
| Learning rate | 0.001 |
| Batch size | 64 |
| Trainable parameters | 50,497 |

### 6.3 Gated Recurrent Unit (GRU)

A recurrent neural network that models temporal dependencies using gated hidden-state updates.

**Initial Architecture**

| Parameter | Configuration |
|---|---|
| Sequence length | 14 days |
| Input features per time step | 1 |
| Hidden size | 64 |
| Recurrent layers | 2 |
| Dropout | 0.2 |
| Optimiser | Adam |
| Loss function | Mean Squared Error |
| Learning rate | 0.001 |
| Batch size | 64 |
| Trainable parameters | 37,889 |

### 6.4 Model Training Strategy

The neural networks were trained using:

- Mean Squared Error loss.
- Adam optimisation.
- Validation-based early stopping.
- Historical demand features.
- Chronological validation.
- Fixed random seeds for selected experiments.
- Non-negative forecasting outputs during evaluation.

The recurrent models use historical incident sequences, whereas the MLP uses a wider set of engineered predictors.

These differences in input configuration and training budgets should be considered when interpreting model comparisons.

---

## 7. Forecasting Benchmarks and Evaluation

Two baseline forecasting methods were included:

- **Naive Forecast (Lag 1):** Uses the previous day's observed incident count.
- **Seasonal Naive Forecast (Lag 7):** Uses the observed incident count from seven days earlier.

### 7.1 Evaluation Metrics

The forecasting models were evaluated using:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Mean prediction bias.
- Normalised Mean Absolute Error.
- Percentage improvement against baseline forecasting.

Lower MAE and RMSE indicate better forecasting performance.

### 7.2 Original Validation Results

| Model | Validation MAE | Validation RMSE |
|---|---:|---:|
| Naive (Lag 1) | 4.3801 | 5.7978 |
| Seasonal Naive (Lag 7) | 4.3976 | 5.7970 |
| MLP | 4.6176 | 5.6915 |
| LSTM | 3.3292 | 4.4687 |
| **GRU** | **3.2941** | **4.4542** |

### 7.3 Original Test-Set Results

| Model | Test MAE | Test RMSE | MAE Improvement (%) | Rank |
|---|---:|---:|---:|---:|
| GRU | 3.2273 | 4.3782 | 20.36 | 1 |
| LSTM | 3.2568 | 4.3968 | 19.64 | 2 |
| Naive (Lag 1) | 4.0526 | 5.4705 | 0.00 | 3 |
| Seasonal Naive (Lag 7) | 4.3342 | 5.7941 | -6.95 | 4 |
| MLP | 5.4503 | 6.4719 | -34.49 | 5 |

Improvement percentages are calculated relative to the Naive Lag 1 baseline.

### 7.4 Key Forecasting Findings

- GRU achieved the lowest test MAE and RMSE among the original forecasting models.
- GRU reduced MAE by 20.36% compared with the Naive Lag 1 baseline.
- GRU reduced RMSE by approximately 19.97% compared with the Naive Lag 1 baseline.
- LSTM also outperformed both naive forecasting benchmarks.
- The original MLP performed worse than both baseline methods.
- The difference between GRU and LSTM performance was small, and statistical significance was not established.

These evaluations represent rolling one-day-ahead forecasting using observed historical demand rather than fully autonomous multi-day forecasting.

### 7.5 Station-Level GRU Performance

The selected GRU was evaluated across all 14 station areas using 53 test observations per station, representing 742 observations.

| Station Area | MAE | RMSE | Prediction Bias |
|---|---:|---:|---:|
| Dun Laoghaire | 0.9088 | 1.0857 | 0.2381 |
| Skerries | 1.5483 | 2.0001 | -0.4857 |
| Balbriggan | 1.6889 | 2.0445 | -0.7162 |
| Swords | 2.5411 | 3.2050 | -0.3713 |
| North Strand | 2.5619 | 3.1346 | -0.2394 |
| Donnybrook | 2.7696 | 3.3156 | -0.0176 |
| Rathfarnharm | 3.2890 | 3.9975 | -0.7896 |
| Finglas | 3.3681 | 4.2002 | 0.2590 |
| Blanchardstown | 3.4380 | 4.3935 | -0.7505 |
| Dolphins Barn | 3.6737 | 4.7149 | -0.4438 |
| Kilbarrack | 4.1047 | 4.8989 | -0.8171 |
| Phibsborough | 4.4518 | 5.7023 | -0.3557 |
| Tara Street | 5.0657 | 6.3310 | -0.4140 |
| Tallaght | 5.7725 | 7.4940 | -3.8861 |

### 7.6 Prediction Bias Analysis

| Indicator | Result |
|---|---:|
| Overall prediction bias | -0.6278 |
| Stations with average underprediction | 12 |
| Stations with average overprediction | 2 |
| Lowest station MAE | 0.9088 |
| Highest station MAE | 5.7725 |

Prediction bias is calculated as predicted demand minus actual demand.

Dun Laoghaire recorded the lowest absolute forecasting error. However, its low average demand resulted in a relatively high normalised MAE.

Tallaght recorded the highest absolute forecasting error and the largest negative prediction bias.

The overall negative prediction bias indicates a tendency to underestimate demand. This is particularly important because forecasting errors may influence subsequent allocation decisions.

### 7.7 Forecasting Visualisations

![Forecasting Model Comparison](results/forecasting_model_comparison.png)

![Station-Level GRU Performance](results/gru_station_performance.png)

![Station-Level Prediction Bias](results/gru_station_prediction_bias.png)

---

## 8. Hyperparameter Optimisation

**Optimisation Framework:** Optuna

Hyperparameter optimisation was performed using validation-set MAE as the selection criterion.

Each neural network architecture was evaluated across ten optimisation trials, representing 30 trials in total.

### 8.1 Hyperparameters Investigated

**MLP**

- First hidden-layer size.
- Second hidden-layer size.
- Learning rate.
- Batch size.

**LSTM and GRU**

- Hidden size.
- Number of recurrent layers.
- Dropout.
- Learning rate.

### 8.2 Optimisation Configuration

| Parameter | MLP | LSTM | GRU |
|---|---:|---:|---:|
| Optuna trials | 10 | 10 | 10 |
| Maximum epochs per trial | 100 | 80 | 80 |
| Early stopping patience | 15 | 15 | 15 |
| Selection metric | Validation MAE | Validation MAE | Validation MAE |

### 8.3 Best MLP Hyperparameters

| Parameter | Selected Value |
|---|---:|
| First hidden layer | 128 |
| Second hidden layer | 32 |
| Learning rate | 0.00111036 |
| Batch size | 32 |
| Validation MAE | 3.2984 |
| Trainable parameters | 7,361 |

### 8.4 Best LSTM Hyperparameters

| Parameter | Selected Value |
|---|---:|
| Hidden size | 32 |
| Recurrent layers | 1 |
| Sampled dropout | 0.1217 |
| Learning rate | 0.00112076 |
| Best validation MAE | 3.3052 |

### 8.5 Best GRU Hyperparameters

| Parameter | Selected Value |
|---|---:|
| Hidden size | 32 |
| Recurrent layers | 1 |
| Sampled dropout | 0.1217 |
| Learning rate | 0.00112076 |
| Best validation MAE | 3.3182 |

For the single-layer recurrent configurations, inter-layer dropout was not applied.

### 8.6 Hyperparameter Optimisation Results

| Model | Original Validation MAE | Best Tuned Validation MAE | Improvement |
|---|---:|---:|---:|
| MLP | 4.6176 | 3.2984 | 28.57% |
| LSTM | 3.3292 | 3.3052 | 0.72% |
| GRU | 3.2941 | 3.3182 | -0.73% |

Hyperparameter optimisation produced mixed results.

The MLP demonstrated the largest improvement, while the tuned GRU did not outperform the original GRU under the selected optimisation budget.

![Hyperparameter Optimisation Comparison](results/hyperparameter_optimisation_comparison.png)

### 8.7 Final Model Selection

| Candidate Model | Validation MAE | Validation RMSE |
|---|---:|---:|
| Original GRU | 3.2941 | 4.4542 |
| Optimised MLP | 3.2984 | 4.4904 |

The original GRU was retained as the final forecasting model because it achieved the lowest validation MAE.

The optimised MLP achieved closely comparable validation performance.

The difference in validation MAE between the original GRU and optimised MLP was approximately 0.0043 incidents.

**Selected Model:** Original GRU

**Model Selection Criterion:** Validation MAE

**Forecasting Horizon:** One day ahead

The selected GRU was subsequently used for ambulance demand forecasting and allocation optimisation.

### 8.8 Evaluation Considerations

The original test-set results were examined before Week 5 hyperparameter optimisation.

Therefore, any subsequent tuned-model test comparison must disclose this prior exposure rather than treating the test set as a completely untouched final holdout.

The tuned LSTM and GRU results represent validation trial performance rather than independently evaluated tuned-model test results.

---

## 9. Daily Ambulance Demand Forecasting

The selected GRU was used to generate station-level ambulance incident demand forecasts for 1 January 2026.

**Historical Input:** 18–31 December 2025

**Sequence Length:** 14 days

**Forecast Horizon:** One day ahead

### 9.1 Forecast Summary

| Forecast Metric | Result |
|---|---:|
| Forecast date | 1 January 2026 |
| Station areas | 14 |
| Total predicted incidents | 239.6643 |
| Highest predicted demand | Tallaght — 38.36 |
| Lowest predicted demand | Dun Laoghaire — 0.78 |

### 9.2 Station-Level Forecasts

| Station Area | Predicted Incidents |
|---|---:|
| Tallaght | 38.36 |
| Kilbarrack | 28.30 |
| Tara Street | 27.39 |
| Phibsborough | 26.63 |
| Dolphins Barn | 25.24 |
| Finglas | 22.92 |
| Rathfarnharm | 14.48 |
| Blanchardstown | 13.92 |
| North Strand | 11.76 |
| Swords | 11.61 |
| Donnybrook | 10.05 |
| Balbriggan | 4.68 |
| Skerries | 3.54 |
| Dun Laoghaire | 0.78 |

Individual station forecasts are rounded for presentation.

These forecasts form the demand inputs for the prescriptive optimisation experiment.

They are predictions rather than verified observations for 1 January 2026.

---

## 10. Prescriptive Analytics: Ambulance Allocation

The prescriptive component investigates hypothetical ambulance allocation across the 14 Dublin station areas.

Two metaheuristic algorithms were implemented:

- Genetic Algorithm (GA).
- Simulated Annealing (SA).

Dynamic Programming was also implemented as an exact optimisation benchmark.

### 10.1 Simulation Assumptions

| Parameter | Value |
|---|---:|
| Hypothetical fleet | 50 ambulances |
| Station areas | 14 |
| Assumed daily capacity | 5 incidents per ambulance |
| Total hypothetical capacity | 250 incidents |
| Minimum allocation per station | 0 |
| Maximum allocation per station | 50 |
| Allocation type | Non-negative integers |
| Forecast date | 1 January 2026 |

These values are simulation assumptions and are not presented as verified Dublin Fire Brigade operational capacities.

### 10.2 Optimisation Objective

The objective is to minimise total forecast demand exceeding hypothetical station-level ambulance capacity.

$$
\min \sum_{i=1}^{14}\max(0,D_i-5A_i)
$$

Subject to:

$$
\sum_{i=1}^{14}A_i=50
$$

$$
A_i\in\{0,1,2,\ldots,50\}
$$

Where:

- D represents forecast daily incidents at station i.
- A represents the number of ambulances allocated to station i.
- Five incidents per ambulance represents the assumed daily coverage capacity.

Both metaheuristic algorithms use the same objective function and allocation constraints.

### 10.3 Equal Allocation Baseline

An equal-allocation strategy was implemented as the reference allocation method.

The 50 ambulances were distributed as evenly as possible across the 14 station areas.

Eight stations received four ambulances, while six stations received three ambulances.

The remaining ambulances were assigned according to station order.

| Indicator | Result |
|---|---:|
| Total ambulances | 50 |
| Predicted daily demand | 239.6643 |
| Hypothetical total capacity | 250 |
| Simulated unmet demand | 63.8420 |

Although aggregate hypothetical capacity exceeds predicted demand, unequal station-level demand creates local allocation shortfalls.

---

## 11. Genetic Algorithm

The Genetic Algorithm uses population-based evolutionary search to identify ambulance allocations that minimise the objective function.

### 11.1 Configuration

| Parameter | Value |
|---|---:|
| Population size | 100 |
| Generations | 100 |
| Tournament size | 3 |
| Crossover probability | 0.8 |
| Mutation probability | 0.2 |
| Elitism | Enabled |
| Objective evaluations per run | 10,000 |

### 11.2 Genetic Algorithm Operations

The implementation includes:

- Random feasible population generation.
- Fitness evaluation.
- Tournament selection.
- Crossover.
- Allocation repair.
- Mutation.
- Elitism.
- Best-solution tracking.
- Convergence monitoring.

Crossover and mutation operations maintain valid integer allocations and the total fleet-size constraint.

### 11.3 Genetic Algorithm Results

| Indicator | Result |
|---|---:|
| Best objective | 4.3086 |
| Baseline objective | 63.8420 |
| Absolute shortfall reduction | 59.5333 |
| Percentage shortfall reduction | 93.25% |
| Total allocated ambulances | 50 |
| Optimality gap | 0.0000 |

---

## 12. Simulated Annealing

Simulated Annealing explores neighbouring allocation solutions while allowing some worse moves to escape local minima.

### 12.1 Configuration

| Parameter | Value |
|---|---:|
| Initial temperature | 10.0 |
| Cooling rate | 0.995 |
| Iterations | 5,000 |
| Neighbourhood operation | Transfer one ambulance between stations |
| Initial solution | Equal allocation |
| Objective evaluations per run | 5,001 |

### 12.2 Simulated Annealing Operations

The implementation includes:

- Initial feasible allocation.
- Neighbourhood generation.
- Objective function evaluation.
- Probabilistic acceptance of worse solutions.
- Temperature reduction.
- Best-solution tracking.
- Convergence monitoring.

### 12.3 Simulated Annealing Results

| Indicator | Result |
|---|---:|
| Best objective | 4.3086 |
| Baseline objective | 63.8420 |
| Absolute shortfall reduction | 59.5333 |
| Percentage shortfall reduction | 93.25% |
| Total allocated ambulances | 50 |
| Optimality gap | 0.0000 |

Both GA and SA produced the same allocation in the initial experiment.

---

## 13. Optimisation Results and Comparison

### 13.1 Overall Optimisation Performance

| Method | Simulated Unmet Demand | Reduction vs Baseline | Optimality Gap |
|---|---:|---:|---:|
| Equal Allocation | 63.8420 | 0.00% | 59.5333 |
| Genetic Algorithm | 4.3086 | 93.25% | 0.0000 |
| Simulated Annealing | 4.3086 | 93.25% | 0.0000 |
| Exact Dynamic Programming | 4.3086 | 93.25% | 0.0000 |

### 13.2 Station-Level Optimal Allocation

| Station Area | Predicted Incidents | GA Allocation | SA Allocation |
|---|---:|---:|---:|
| Balbriggan | 4.68 | 1 | 1 |
| Blanchardstown | 13.92 | 3 | 3 |
| Dolphins Barn | 25.24 | 5 | 5 |
| Donnybrook | 10.05 | 2 | 2 |
| Dun Laoghaire | 0.78 | 0 | 0 |
| Finglas | 22.92 | 5 | 5 |
| Kilbarrack | 28.30 | 6 | 6 |
| North Strand | 11.76 | 3 | 3 |
| Phibsborough | 26.63 | 5 | 5 |
| Rathfarnharm | 14.48 | 3 | 3 |
| Skerries | 3.54 | 1 | 1 |
| Swords | 11.61 | 2 | 2 |
| Tallaght | 38.36 | 8 | 8 |
| Tara Street | 27.39 | 6 | 6 |
| **Total** | **239.66** | **50** | **50** |

The unconstrained optimal allocation assigned zero ambulances to Dun Laoghaire.

This is permitted by the simplified mathematical objective but highlights the importance of minimum station allocation constraints.

### 13.3 Exact Optimisation Verification

Dynamic Programming was used to calculate the mathematically optimal solution for the defined allocation problem.

Both GA and SA reached the exact global minimum of 4.3086.

The optimality gap for both algorithms was zero.

This establishes global optimality for the specific mathematical scenario, not for real-world ambulance operations.

The simplified separable allocation problem can be solved exactly. Consequently, the experiments do not establish that metaheuristic optimisation is necessary or superior to exact optimisation for this particular formulation.

### 13.4 Convergence Analysis

Convergence analysis was conducted to investigate how both algorithms improved their best objective values throughout the optimisation process.

The best-so-far objective values were recorded and compared against the equal-allocation baseline.

Both algorithms converged to the same global optimum.

Normalised progress was used for the convergence visualisation. Equal proportions of completed iterations do not necessarily represent equal computational effort.

![GA and SA Convergence](results/ga_sa_convergence.png)

### 13.5 Reliability Testing

Each algorithm was evaluated across ten random seeds.

| Metric | GA | SA |
|---|---:|---:|
| Independent runs | 10 | 10 |
| Mean objective | 4.3086 | 4.3086 |
| Standard deviation | 0.0000 | 0.0000 |
| Best objective | 4.3086 | 4.3086 |
| Worst objective | 4.3086 | 4.3086 |
| Optimality success rate | 100% | 100% |
| Objective evaluations per run | 10,000 | 5,001 |

Both algorithms consistently reached the same optimal objective value across the tested random seeds.

### 13.6 Computational Efficiency Analysis

Timed experiments were conducted across ten runs per algorithm.

| Metric | Genetic Algorithm | Simulated Annealing |
|---|---:|---:|
| Experimental runs | 10 | 10 |
| Optimal objective | 4.3086 | 4.3086 |
| Optimality success rate | 100% | 100% |
| Objective evaluations | 10,000 | 5,001 |
| Average runtime (seconds) | 1.1981 | 0.3735 |
| Runtime standard deviation | 0.4161 | 0.0783 |
| Minimum runtime | 0.9269 | 0.3119 |
| Maximum runtime | 2.3218 | 0.5758 |

Simulated Annealing achieved:

- 68.83% lower average runtime.
- Approximately 3.21 times computational speedup.
- Fewer objective function evaluations.
- The same optimal objective value as Genetic Algorithm.
- A 100% optimality success rate across the tested runs.

These findings apply to the selected configurations and computational environment.

The algorithms were evaluated using unequal computational budgets. Therefore, the results do not establish universal superiority of Simulated Annealing.

### 13.7 Fleet Size Sensitivity Analysis

Fleet size sensitivity analysis investigated the effect of changing the hypothetical ambulance fleet while maintaining an assumed daily capacity of five incidents per ambulance.

Dynamic Programming was used to determine the exact optimal allocation for each scenario.

| Fleet Size | Total Capacity | Equal Allocation Shortfall | Optimal Shortfall | Predicted Coverage (%) |
|---:|---:|---:|---:|---:|
| 30 | 150 | 116.7472 | 89.6643 | 62.59 |
| 40 | 200 | 88.8420 | 39.6643 | 83.45 |
| 45 | 225 | 73.8420 | 18.0489 | 92.47 |
| 50 | 250 | 63.8420 | 4.3086 | 98.20 |
| 55 | 275 | 53.8420 | 0.0000 | 100.00 |
| 60 | 300 | 43.8420 | 0.0000 | 100.00 |
| 70 | 350 | 20.9185 | 0.0000 | 100.00 |

**Key Finding:** A minimum hypothetical fleet of 55 optimally allocated ambulances achieved full predicted demand coverage under the assumed capacity of five incidents per ambulance per day.

This is a mathematical threshold for the selected forecast scenario, not an estimate of the actual operational fleet required by Dublin Fire Brigade.

![Fleet Size Sensitivity](results/fleet_size_sensitivity.png)

![Fleet Demand Coverage](results/fleet_demand_coverage.png)

### 13.8 Ambulance Capacity Sensitivity Analysis

Ambulance capacity sensitivity analysis investigated different hypothetical daily service capacities while maintaining a fixed fleet of 50 ambulances.

| Capacity per Ambulance | Total Capacity | Equal Allocation Shortfall | Optimal Shortfall | Predicted Coverage (%) |
|---:|---:|---:|---:|---:|
| 2 | 100 | 152.6662 | 139.6643 | 41.73 |
| 3 | 150 | 115.8504 | 89.6643 | 62.59 |
| 4 | 200 | 87.3219 | 39.6643 | 83.45 |
| 5 | 250 | 63.8420 | 4.3086 | 98.20 |
| 6 | 300 | 43.9185 | 0.0000 | 100.00 |
| 7 | 350 | 29.6805 | 0.0000 | 100.00 |
| 8 | 400 | 20.3802 | 0.0000 | 100.00 |

**Key Finding:** Six incidents per ambulance per day was the minimum tested integer capacity achieving full predicted demand coverage with a hypothetical fleet of 50 ambulances.

These results demonstrate sensitivity to capacity assumptions and do not constitute recommendations to increase ambulance workloads.

![Ambulance Capacity Sensitivity](results/ambulance_capacity_sensitivity.png)

![Ambulance Capacity Coverage](results/ambulance_capacity_coverage.png)

### 13.9 Minimum Station Allocation Analysis

Minimum station allocation constraints were investigated to assess the trade-off between predicted demand coverage and resource distribution across all 14 station areas.

The hypothetical fleet size remained fixed at 50 ambulances, with an assumed capacity of five incidents per ambulance per day.

| Minimum Ambulances per Station | Reserved Ambulances | Stations Receiving Ambulances | Optimal Shortfall | Predicted Coverage (%) |
|---:|---:|---:|---:|---:|
| 0 | 0 | 13 | 4.3086 | 98.20 |
| 1 | 14 | 14 | 5.2913 | 97.79 |
| 2 | 28 | 14 | 13.9056 | 94.20 |
| 3 | 42 | 14 | 38.8420 | 83.79 |

Requiring at least one ambulance per station increased the simulated shortfall by approximately 0.9826 incidents while reducing predicted demand coverage by approximately 0.41 percentage points.

### 13.10 Station Allocation Comparison

| Station Area | Minimum 0 | Minimum 1 | Minimum 2 | Minimum 3 |
|---|---:|---:|---:|---:|
| Balbriggan | 1 | 1 | 2 | 3 |
| Blanchardstown | 3 | 3 | 3 | 3 |
| Dolphins Barn | 5 | 5 | 5 | 5 |
| Donnybrook | 2 | 2 | 2 | 3 |
| Dun Laoghaire | 0 | 1 | 2 | 3 |
| Finglas | 5 | 5 | 4 | 4 |
| Kilbarrack | 6 | 6 | 5 | 5 |
| North Strand | 3 | 2 | 2 | 3 |
| Phibsborough | 5 | 5 | 5 | 5 |
| Rathfarnharm | 3 | 3 | 3 | 3 |
| Skerries | 1 | 1 | 2 | 3 |
| Swords | 2 | 2 | 2 | 3 |
| Tallaght | 8 | 8 | 8 | 4 |
| Tara Street | 6 | 6 | 5 | 3 |
| **Total** | **50** | **50** | **50** | **50** |

**Key Finding:** A minimum allocation of one ambulance per station provides a reasonable balance between predicted demand coverage and station-level resource distribution within the simulated scenario.

This constraint does not guarantee geographical accessibility, equitable response times or actual operational service availability.

![Minimum Station Coverage](results/minimum_station_coverage.png)

![Minimum Coverage Station Allocation](results/minimum_coverage_station_allocation.png)

### 13.11 Consolidated Project Performance Indicators

| Category | Performance Indicator | Result |
|---|---|---:|
| Dataset | Total station areas | 14 |
| Forecasting | Selected model | Original GRU |
| Forecasting | Test MAE | 3.2273 |
| Forecasting | Test RMSE | 4.3782 |
| Forecasting | MAE improvement (%) | 20.3642 |
| Forecasting | Overall prediction bias | -0.6278 |
| Forecasting | Predicted daily demand | 239.6643 |
| Optimisation | Hypothetical fleet size | 50 |
| Optimisation | Equal allocation shortfall | 63.8420 |
| Optimisation | GA optimal shortfall | 4.3086 |
| Optimisation | SA optimal shortfall | 4.3086 |
| Optimisation | Exact optimal shortfall | 4.3086 |
| Optimisation | Shortfall reduction (%) | 93.2511 |
| Optimisation | Demand coverage (%) | 98.2022 |
| Efficiency | GA average runtime (seconds) | 1.1981 |
| Efficiency | SA average runtime (seconds) | 0.3735 |
| Efficiency | SA runtime reduction (%) | 68.8257 |
| Efficiency | SA speedup | 3.2078 |
| Sensitivity | Minimum full-coverage fleet | 55 |
| Sensitivity | Minimum tested full-coverage capacity | 6 |
| Sensitivity | Minimum-one allocation coverage (%) | 97.7922 |

### 13.12 Final Project Performance Visualisation

![Final Project Performance Summary](results/final_project_performance_summary.png)

The consolidated visualisation summarises:

- Forecasting model performance.
- Ambulance allocation optimisation.
- Computational efficiency.
- Minimum station allocation trade-offs.

All prescriptive analytics findings represent hypothetical simulation outcomes rather than verified improvements in emergency ambulance operations.

---

## 14. Tools and Technologies

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| Jupyter Notebook | Experiment development and documentation |
| Visual Studio Code | Development environment |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualisation |
| Scikit-learn | Preprocessing and evaluation metrics |
| PyTorch | Neural network implementation |
| Optuna | Hyperparameter optimisation |
| Genetic Algorithm | Metaheuristic resource allocation |
| Simulated Annealing | Metaheuristic resource allocation |
| Dynamic Programming | Exact optimisation verification |
| Git | Version control |
| GitHub | Repository management and progress tracking |
| Streamlit | Planned interactive decision-support dashboard |

---

## 15. Repository Organisation

The repository contains the implementation, trained model outputs, experimental findings and project documentation.

### 15.1 Main Project Components

| File or Directory | Description |
|---|---|
| `Notebook.ipynb` | Complete predictive and prescriptive analytics workflow |
| `models/` | Saved neural network weights and model configurations |
| `results/` | Experimental results, comparison tables and visualisations |
| `README.md` | Project methodology, findings and progress documentation |
| `.gitignore` | Version-control exclusions |
| `.venv/` | Local Python virtual environment |
| `dfb-ambulance-incidents-2025.csv` | Local source dataset, currently untracked |

### 15.2 Saved Model Artefacts

Model artefacts generated during development include:

- `original_gru_model.pth`
- `original_gru_config.json`
- `optimized_mlp_model.pth`
- `optimized_mlp_config.json`

These files support model preservation and subsequent decision-support development.

### 15.3 Hyperparameter Optimisation Outputs

Experimental outputs include:

- Optuna trial results.
- Best hyperparameter configurations.
- Original and tuned model comparisons.
- Final validation comparison.
- Final model selection records.

### 15.4 Prescriptive Analytics Outputs

Experimental outputs include:

- GA station-level allocation tables.
- SA station-level allocation tables.
- GA and SA convergence visualisations.
- Optimisation comparison tables.
- Reliability testing results.
- Exact optimisation verification results.

### 15.5 Week 7 Experimental Outputs

| File | Description |
|---|---|
| `forecasting_model_comparison.csv` | Forecasting evaluation results |
| `forecasting_model_comparison.png` | Forecasting performance comparison |
| `hyperparameter_optimisation_comparison.csv` | Original and tuned model comparison |
| `hyperparameter_optimisation_comparison.png` | Hyperparameter optimisation visualisation |
| `gru_station_performance.csv` | Station-level forecasting errors |
| `gru_station_performance.png` | Station-level error visualisation |
| `gru_station_prediction_bias.csv` | Station-level prediction bias |
| `gru_station_prediction_bias.png` | Prediction bias visualisation |
| `fleet_size_sensitivity.csv` | Fleet size experimental results |
| `fleet_size_sensitivity.png` | Fleet size sensitivity visualisation |
| `fleet_demand_coverage.png` | Fleet demand coverage visualisation |
| `ambulance_capacity_sensitivity.csv` | Capacity sensitivity results |
| `ambulance_capacity_sensitivity.png` | Capacity sensitivity visualisation |
| `ambulance_capacity_coverage.png` | Capacity coverage visualisation |
| `minimum_station_coverage.csv` | Minimum allocation experimental results |
| `minimum_station_coverage.png` | Minimum allocation trade-off visualisation |
| `minimum_coverage_station_allocation.csv` | Station-level allocation comparisons |
| `minimum_coverage_station_allocation.png` | Station allocation visualisation |
| `final_project_kpis.csv` | Consolidated performance indicators |
| `final_project_performance_summary.png` | Final predictive and prescriptive analytics summary |

All Week 7 output files listed above were committed to the `results/` directory.

### 15.6 Dataset Management

The original dataset is stored locally as:

`dfb-ambulance-incidents-2025.csv`

The raw dataset has not been committed to GitHub.

Users should obtain the original dataset from the Smart Dublin Open Data Portal.

Dataset redistribution permissions and privacy requirements should be verified before publishing raw incident records.

### 15.7 Version Control

Development progress is tracked through Git and GitHub.

**Repository:** [Neural-Networks-Prescriptive-Analytics-2026](https://github.com/EmmanuelPhelps/Neural-Networks-Prescriptive-Analytics-2026)

**Branch:** `main`

**Week 7 Commit:** `66aa812`

**Commit Description:** Week 7: Complete evaluation, sensitivity analysis and final project findings.

Week 7 successfully committed the updated notebook and 20 new experimental output files.

---

## 16. Reproducibility

The project uses fixed random seeds for selected neural network training and optimisation experiments.

### 16.1 Reproduction Instructions

1. Clone the GitHub repository.
2. Create and activate a Python virtual environment.
3. Install the required Python dependencies.
4. Obtain the 2025 Dublin Fire Brigade ambulance incident dataset from Smart Dublin.
5. Place the dataset in the project directory.
6. Configure the dataset path in the notebook.
7. Execute the notebook sections in chronological order.
8. Review the forecasting and optimisation outputs.
9. Compare the reproduced results with the saved experimental outputs.

### 16.2 Clone Repository

    git clone https://github.com/EmmanuelPhelps/Neural-Networks-Prescriptive-Analytics-2026.git

    cd Neural-Networks-Prescriptive-Analytics-2026

### 16.3 Create Virtual Environment

    python -m venv .venv

### 16.4 Activate Virtual Environment

**Windows**

    .venv\Scripts\activate

**macOS/Linux**

    source .venv/bin/activate

### 16.5 Install Core Dependencies

    python -m pip install numpy pandas matplotlib scikit-learn torch optuna jupyter ipykernel

Additional dependencies used by the notebook should be included in the final dependency specification.

A version-pinned `requirements.txt` file will be verified or created during Week 8.

### 16.6 Launch Jupyter Notebook

    jupyter notebook

Open `Notebook.ipynb` and execute the notebook sections in order.

Alternatively, open the notebook using Visual Studio Code and select the project virtual environment as the Python kernel.

### 16.7 Reproducibility Considerations

- Neural network training may vary across computational environments.
- Package versions may influence experimental results.
- Hardware performance may influence measured optimisation runtimes.
- Stochastic training behaviour may affect model performance.
- Fixed random seeds improve reproducibility but do not guarantee identical results across all environments.
- The source dataset must be available locally before executing the notebook.
- The final dependency specification and end-to-end execution verification remain Week 8 tasks.

---

## 17. Project Limitations

### 17.1 Dataset Limitations

- Only one year of historical ambulance incident data was used.
- Long-term seasonal patterns could not be fully investigated.
- The analysis covers 14 Dublin station areas.
- Findings may not generalise to other geographical regions.
- Zero-demand observations may reflect actual demand or reporting differences.
- Weather, traffic, population changes and public events were not incorporated.
- The dataset represents incident demand rather than actual ambulance fleet availability.

### 17.2 Forecasting Limitations

- Forecasting was evaluated using rolling one-day-ahead predictions.
- The GRU demonstrated an overall negative prediction bias of -0.6278 incidents.
- Twelve station areas experienced average demand underprediction.
- Tallaght recorded the highest absolute forecasting error.
- Hyperparameter optimisation was limited to ten trials per neural network.
- Different model input configurations and training budgets may influence comparisons.
- Statistical significance between forecasting model performance was not established.
- The initial test dataset was examined before hyperparameter optimisation.
- Forecasting uncertainty and prediction intervals were not explicitly modelled.
- Tuned recurrent model performance was assessed using validation results rather than independent tuned-model test results.

### 17.3 Prescriptive Analytics Limitations

- The fleet of 50 ambulances was hypothetical.
- The assumed capacity of five incidents per ambulance per day was hypothetical.
- Actual fleet availability and staffing information were not incorporated.
- Patient severity was not incorporated into the allocation objective.
- Geographic distances, travel times and response-time constraints were excluded.
- Hospital handover delays were not incorporated.
- Allocation optimisation was based on a single forecast date.
- GA and SA used unequal computational budgets.
- The equal allocation baseline assigned remaining ambulances according to station order.
- Unconstrained optimisation permitted zero ambulances at individual station areas.
- Dynamic Programming established the exact optimum for the simplified mathematical problem.
- The experiments do not establish that metaheuristics outperform exact optimisation methods.
- Predicted demand coverage does not represent verified operational service coverage.
- No actual improvement in ambulance response times or patient outcomes was established.

### 17.4 Future Research

Future research could incorporate:

- Multiple years of ambulance incident data.
- Weather and traffic information.
- Population and public event data.
- Forecasting uncertainty and prediction intervals.
- Allocation evaluation across multiple forecast dates.
- Verified operational fleet and staffing information.
- Geographic distance and response-time constraints.
- Patient severity and incident prioritisation.
- Demand-proportional allocation benchmarks.
- Equal computational budgets for optimisation comparisons.
- More complex operational allocation objectives.
- Operational validation with emergency service professionals.

---

## 18. Project Progress

### Week 1 — Development Environment

- [x] Python environment setup.
- [x] Virtual environment configuration.
- [x] Required library installation.
- [x] Jupyter Notebook setup.
- [x] GitHub repository creation.
- [x] Initial Git commit.

### Week 2 — Dataset Loading and Exploratory Data Analysis

- [x] Dataset acquisition.
- [x] Dataset loading.
- [x] Dataset structure inspection.
- [x] Missing-value analysis.
- [x] Date validation.
- [x] Daily demand analysis.
- [x] Monthly demand analysis.
- [x] Station-level demand analysis.
- [x] Criticality distribution analysis.
- [x] Zero-demand observation analysis.

### Week 3 — Data Preprocessing and Feature Engineering

- [x] Data cleaning.
- [x] Date transformation.
- [x] Daily station-level aggregation.
- [x] Calendar feature generation.
- [x] Historical lag feature generation.
- [x] Rolling-average feature generation.
- [x] Chronological dataset splitting.
- [x] Numerical feature scaling.
- [x] Station encoding.
- [x] Recurrent sequence construction.

### Week 4 — Neural Network Development

- [x] Naive forecasting baseline.
- [x] Seasonal naive forecasting baseline.
- [x] MLP architecture development.
- [x] MLP model training.
- [x] LSTM architecture development.
- [x] LSTM model training.
- [x] GRU architecture development.
- [x] GRU model training.
- [x] Validation performance evaluation.
- [x] Initial test performance evaluation.
- [x] Station and date prediction alignment.
- [x] Initial forecasting model comparison.

### Week 5 — Hyperparameter Optimisation

- [x] Optuna configuration.
- [x] MLP hyperparameter optimisation.
- [x] LSTM hyperparameter optimisation.
- [x] GRU hyperparameter optimisation.
- [x] Thirty hyperparameter optimisation trials.
- [x] Original and tuned model comparison.
- [x] Optimised MLP retraining.
- [x] Original GRU model preservation.
- [x] Final validation performance comparison.
- [x] Final forecasting model selection.

### Week 6 — Prescriptive Analytics and Optimisation

- [x] Hypothetical ambulance allocation scenario.
- [x] Station-level demand forecasting.
- [x] Allocation objective function.
- [x] Equal allocation baseline.
- [x] Genetic Algorithm implementation.
- [x] Simulated Annealing implementation.
- [x] Optimisation convergence analysis.
- [x] GA and SA performance comparison.
- [x] Reliability testing across multiple random seeds.
- [x] Dynamic Programming exact optimisation benchmark.
- [x] Global optimum verification.

### Week 7 — Evaluation and Comparative Analysis

- [x] Consolidated forecasting model evaluation.
- [x] Optimised model performance comparison.
- [x] Station-level forecasting error analysis.
- [x] Station-level prediction bias analysis.
- [x] GA and SA computational efficiency comparison.
- [x] Fleet size sensitivity analysis.
- [x] Ambulance capacity sensitivity analysis.
- [x] Minimum station allocation analysis.
- [x] Consolidated project performance indicators.
- [x] Final predictive and prescriptive analytics visualisation.
- [x] Research question findings.
- [x] Research limitations.
- [x] Ethical considerations.
- [x] Final experimental conclusion.
- [x] GitHub commit and push.

### Week 8 — Final Deliverables and Submission

- [ ] Interactive Streamlit decision-support dashboard.
- [ ] System architecture diagram.
- [ ] Final academic report.
- [ ] Final project presentation.
- [ ] Dependency specification.
- [ ] End-to-end reproducibility verification.
- [ ] Final README documentation.
- [ ] Project demonstration.
- [ ] Final GitHub submission.

### Overall Scheduled Progress

| Week | Activity | Status |
|---|---|---|
| Week 1 | Environment setup | Completed |
| Week 2 | Data loading and EDA | Completed |
| Week 3 | Preprocessing and feature engineering | Completed |
| Week 4 | Neural network development | Completed |
| Week 5 | Hyperparameter optimisation | Completed |
| Week 6 | GA and SA optimisation | Completed |
| Week 7 | Evaluation and comparative analysis | Completed |
| Week 8 | Final deliverables and submission | Pending |

**Scheduled Progress: 87.5% — seven of eight planned weeks completed.**

---

## 19. Project Deliverables

### 19.1 Completed Deliverables

- [x] Documented ambulance incident exploratory data analysis.
- [x] Data preprocessing and feature engineering workflow.
- [x] Chronological training, validation and testing datasets.
- [x] Multilayer Perceptron implementation.
- [x] Long Short-Term Memory implementation.
- [x] Gated Recurrent Unit implementation.
- [x] Naive and seasonal naive forecasting benchmarks.
- [x] Neural network performance evaluation.
- [x] Optuna hyperparameter optimisation.
- [x] Final forecasting model selection.
- [x] Selected forecasting model checkpoint.
- [x] Station-level daily demand forecasts.
- [x] Genetic Algorithm allocation implementation.
- [x] Simulated Annealing allocation implementation.
- [x] Equal allocation baseline comparison.
- [x] Exact optimisation verification.
- [x] Optimisation convergence analysis.
- [x] Reliability testing across multiple random seeds.
- [x] Computational efficiency analysis.
- [x] Station-level forecasting error and bias analysis.
- [x] Fleet size sensitivity analysis.
- [x] Ambulance capacity sensitivity analysis.
- [x] Minimum station allocation analysis.
- [x] Consolidated performance indicators.
- [x] Final experimental visualisations.
- [x] Research findings and limitations.
- [x] Documented Jupyter Notebook.
- [x] Week 7 GitHub commit.

### 19.2 Outstanding Deliverables

- [ ] Interactive decision-support dashboard.
- [ ] System architecture diagram.
- [ ] Final academic report.
- [ ] Final project presentation.
- [ ] Complete dependency specification.
- [ ] End-to-end reproducibility verification.
- [ ] Final project demonstration.
- [ ] Final GitHub submission.

### 19.3 Planned Decision-Support Dashboard

The planned Streamlit dashboard will integrate the completed predictive and prescriptive analytics components.

Proposed dashboard features include:

- Historical ambulance demand overview.
- Station-level demand visualisation.
- Forecasting model performance comparison.
- Selected GRU demand forecasts.
- Configurable hypothetical ambulance fleet size.
- Configurable assumed ambulance capacity.
- Configurable minimum station allocation.
- Genetic Algorithm allocation results.
- Simulated Annealing allocation results.
- Exact optimisation comparison.
- Predicted demand coverage indicators.
- Simulated unmet demand indicators.
- Computational efficiency comparison.
- Interactive sensitivity analysis.
- Clear simulation assumptions and limitations.

The dashboard is a planned Week 8 deliverable and is not yet implemented.

---

## 20. Academic and Ethical Considerations

This project is intended for academic investigation of predictive and prescriptive analytics.

### 20.1 Data Privacy

Patient privacy and responsible data handling must be maintained throughout data collection, processing, analysis and reporting.

Raw incident data should not be redistributed without verifying applicable licensing and privacy requirements.

### 20.2 Forecasting Bias

Historical incident patterns may introduce geographical and reporting biases.

The selected GRU demonstrated average demand underprediction across 12 station areas.

Forecasting errors must therefore be considered when interpreting subsequent resource allocation outcomes.

### 20.3 Fairness and Resource Distribution

Demand-based allocation may disadvantage low-demand station areas.

The unconstrained optimisation scenario allocated zero ambulances to Dun Laoghaire.

Introducing a minimum allocation of one ambulance per station achieved 97.79% predicted demand coverage while ensuring that all 14 station areas received an ambulance.

This demonstrates the importance of considering resource distribution constraints alongside mathematical optimisation objectives.

However, equal minimum station allocation does not necessarily guarantee equitable emergency service access or response times.

### 20.4 Responsible Decision Support

Forecasting and optimisation results should support rather than replace professional decision-making.

The proposed framework is an academic research prototype.

It should not be used for real-world emergency ambulance deployment without:

- Verified operational data.
- Additional operational and safety constraints.
- Forecasting uncertainty assessment.
- Geographic and accessibility considerations.
- Appropriate fairness safeguards.
- Validation by emergency service professionals.

### 20.5 Transparency

The project documents its:

- Data source.
- Forecasting methodology.
- Model selection criteria.
- Optimisation assumptions.
- Objective functions.
- Experimental configurations.
- Performance metrics.
- Research limitations.

Transparent documentation supports responsible interpretation and reproducibility.

---

## 21. Research Questions and Findings

### RQ1: How accurately can neural network architectures forecast daily ambulance incident demand across Dublin station areas?

The GRU achieved a test MAE of 3.2273 and RMSE of 4.3782, representing a 20.36% improvement in MAE compared with the Naive Lag 1 baseline.

Both GRU and LSTM demonstrated improved forecasting performance compared with the naive forecasting benchmarks.

These results demonstrate the potential of recurrent neural networks for daily station-level ambulance demand forecasting within the selected dataset.

### RQ2: Which of MLP, LSTM and GRU performs best under the selected evaluation criteria?

The original GRU achieved the lowest validation MAE and the lowest test MAE and RMSE among the original models.

It was selected for the prescriptive analytics component based on validation performance.

The original GRU achieved:

- Validation MAE: 3.2941.
- Validation RMSE: 4.4542.
- Test MAE: 3.2273.
- Test RMSE: 4.3782.

However, the performance difference between GRU and LSTM was small, and statistical significance was not established.

### RQ3: To what extent can hyperparameter optimisation improve neural network forecasting performance?

Optuna hyperparameter optimisation produced mixed validation results.

- MLP improved by 28.57%.
- LSTM improved by 0.72%.
- GRU deteriorated by 0.73%.

The MLP benefited most from hyperparameter optimisation.

However, the original GRU retained the lowest validation MAE and was selected as the final forecasting model.

The results demonstrate that hyperparameter optimisation does not necessarily improve every neural network architecture under a limited search budget.

### RQ4: Can Genetic Algorithm and Simulated Annealing reduce hypothetical unmet demand compared with equal ambulance allocation?

Both algorithms reduced simulated unmet demand from 63.8420 to 4.3086 incidents, representing a reduction of 93.25%.

Both achieved the exact global optimum verified through Dynamic Programming.

The resulting hypothetical allocation achieved 98.20% predicted demand coverage.

These findings demonstrate that demand-informed allocation can substantially improve the selected mathematical objective compared with equal allocation within the simulated scenario.

### RQ5: How do GA and SA compare in terms of solution quality, consistency and computational effort?

Both algorithms achieved identical optimal objective values and a 100% optimality success rate across ten experimental runs per algorithm.

Genetic Algorithm recorded an average runtime of 1.1981 seconds, while Simulated Annealing recorded an average runtime of 0.3735 seconds.

Simulated Annealing achieved:

- 68.83% runtime reduction.
- Approximately 3.21 times computational speedup.
- Fewer objective function evaluations.
- Identical optimal solution quality.

The unequal evaluation budgets must be considered when interpreting computational efficiency.

### Additional Sensitivity Findings

The sensitivity experiments established that:

- A hypothetical fleet of 55 ambulances achieved full predicted demand coverage at five incidents per ambulance per day.
- Six incidents per ambulance per day was the minimum tested integer capacity achieving full predicted coverage with 50 ambulances.
- A minimum allocation of one ambulance per station achieved 97.79% predicted coverage while allocating ambulances to all 14 station areas.
- Increasing minimum station allocation requirements can reduce predicted demand coverage when the total hypothetical fleet remains fixed.

### Research Question Summary

| Research Question | Main Finding | Status |
|---|---|---|
| RQ1 | GRU achieved test MAE of 3.2273 | Answered |
| RQ2 | Original GRU selected | Answered |
| RQ3 | MLP achieved 28.57% validation MAE improvement | Answered |
| RQ4 | GA and SA reduced simulated shortfall by 93.25% | Answered |
| RQ5 | Identical optimality; SA achieved lower measured runtime | Answered |

All five original research questions have been addressed through the completed experimental analysis.

---

## 22. Project Conclusion

This project developed an integrated predictive and prescriptive analytics framework for emergency ambulance demand forecasting and deployment optimisation in Dublin.

The study utilised 83,233 ambulance incident records from 2025 across 14 station areas.

Three neural network architectures were developed and evaluated: Multilayer Perceptron, Long Short-Term Memory and Gated Recurrent Unit.

The original GRU achieved the best validation performance and recorded a test MAE of 3.2273 and RMSE of 4.3782, representing a 20.36% improvement in MAE compared with the naive forecasting baseline.

Hyperparameter optimisation using Optuna improved MLP validation performance by 28.57%. However, the original GRU retained the lowest validation MAE and was selected for subsequent demand forecasting and allocation optimisation.

The selected GRU generated a total predicted demand of approximately 239.66 ambulance incidents for 1 January 2026.

Genetic Algorithm and Simulated Annealing successfully optimised the hypothetical allocation of 50 ambulances, reducing simulated unmet demand from 63.8420 to 4.3086 incidents, representing a reduction of 93.25%.

Both algorithms consistently achieved the exact global optimum verified through Dynamic Programming across all ten experimental runs per algorithm.

Simulated Annealing achieved a 68.83% lower average runtime than Genetic Algorithm under the tested configurations and unequal evaluation budgets.

Sensitivity analysis demonstrated the influence of fleet size, ambulance capacity and minimum station allocation constraints on predicted demand coverage.

A minimum allocation of one ambulance per station achieved 97.79% predicted demand coverage while ensuring that all 14 station areas received an ambulance.

The project demonstrates how neural networks and optimisation algorithms can be integrated into a decision-support framework for emergency resource planning.

However, the findings represent simulated outcomes rather than verified operational improvements.

Real-world implementation would require additional operational data, forecasting uncertainty assessment, geographical constraints and professional validation.

The remaining project activities focus on developing the interactive decision-support dashboard, completing academic documentation, verifying reproducibility and preparing the final project presentation.

---

Project: Deep Learning-Based Emergency Ambulance Demand Forecasting and Deployment Optimisation in Dublin
Module: Neural Networks & Prescriptive Analytics 2026
Project Status: Weeks 1–7 Completed
Remaining Stage: Week 8 — Final Deliverables and Submission
Scheduled Progress: 87.5%

Repository: [Neural-Networks-Prescriptive-Analytics-2026](https://github.com/EmmanuelPhelps/Neural-Networks-Prescriptive-Analytics-2026)

Disclaimer: This project is intended for academic research and simulation purposes only. It is not an operational emergency ambulance deployment system.