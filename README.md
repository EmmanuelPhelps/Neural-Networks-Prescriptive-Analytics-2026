# Neural Networks & Prescriptive Analytics 2026

## Project Title

**Deep Learning-Based Emergency Ambulance Demand Forecasting and Deployment Optimisation in Dublin**

## 1. Project Overview

This academic project investigates the application of deep learning and prescriptive analytics to emergency ambulance demand forecasting and simulated resource allocation across Dublin Fire Brigade station areas.

The project combines predictive analytics using three neural network architectures with prescriptive optimisation using two metaheuristic algorithms.

The predictive component estimates daily ambulance incident demand for individual station areas, while the prescriptive component investigates how a hypothetical fleet of ambulances could be distributed to minimise forecast demand exceeding assumed coverage capacity.

The project follows a structured eight-week development plan, covering data exploration, preprocessing, neural network development, hyperparameter optimisation, resource allocation, evaluation and reporting.

**Project scope:** Academic research and simulation. The optimisation results do not represent actual Dublin Fire Brigade ambulance deployment recommendations.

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
9. Evaluate the limitations and practical implications of the proposed approach.

## 3. Research Questions

- **RQ1:** How accurately can neural network architectures forecast daily ambulance incident demand across Dublin station areas?
- **RQ2:** Which of MLP, LSTM and GRU performs best under the selected evaluation criteria?
- **RQ3:** To what extent can hyperparameter optimisation improve neural network forecasting performance?
- **RQ4:** Can Genetic Algorithm and Simulated Annealing reduce hypothetical unmet demand compared with equal ambulance allocation?
- **RQ5:** How do GA and SA compare in terms of solution quality, consistency and computational effort?

---

## 4. Dataset

**Source:** Smart Dublin — Dublin Fire Brigade

**Dataset:** Dublin Fire Brigade Ambulance Incidents, 2025

**Data source:** [Smart Dublin Open Data Portal](https://data.smartdublin.ie/)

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

### Station Areas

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

### Data Considerations

The dataset contains some station areas with zero-incident days. These values are retained in the analysis, although potential reporting or operational differences require consideration when interpreting the results.

The dataset represents incident demand, not ambulance availability, actual vehicle deployment, response times or patient outcomes.

---

## 5. Data Preprocessing and Feature Engineering

Data preparation included:

- Date parsing and chronological sorting.
- Aggregation of incidents into daily station-level counts.
- Verification of the daily date range.
- Missing-value inspection.
- Generation of calendar-based predictors.
- Creation of historical lag features.
- Creation of rolling-average features.
- Chronological training, validation and testing splits.
- Numerical feature scaling and station encoding.
- Time-series sequence construction for recurrent neural networks.

### Engineered Features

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

### Dataset Splitting

A chronological split was used instead of random splitting to preserve temporal ordering.

| Subset | Period | Records |
|---|---|---:|
| Training | 15 Jan – 16 Sep 2025 | 3,430 |
| Validation | 17 Sep – 8 Nov 2025 | 742 |
| Testing | 9 Nov – 31 Dec 2025 | 742 |
| **Total** | | **4,914** |

The first 14 days per station were excluded from the feature-engineered dataset to accommodate historical lag calculations.

Training-only fitting was used for the MLP preprocessing transformations.

---

## 6. Neural Network Models

Three neural network architectures were developed using PyTorch.

### 6.1 Multilayer Perceptron (MLP)

A feedforward neural network trained using numerical historical and calendar features alongside encoded station identifiers.

**Initial architecture:**

- Input features: 24
- Hidden layers: 64 and 32 neurons
- Activation: ReLU
- Output: Predicted daily incident count
- Optimiser: Adam
- Loss function: Mean Squared Error (MSE)

### 6.2 Long Short-Term Memory (LSTM)

A recurrent neural network designed to learn temporal relationships from historical ambulance incident sequences.

**Initial architecture:**

- Sequence length: 14 days
- Hidden size: 64
- Recurrent layers: 2
- Dropout: 0.2
- Optimiser: Adam
- Loss function: MSE

### 6.3 Gated Recurrent Unit (GRU)

A recurrent neural network that models temporal dependencies using gated hidden-state updates.

**Initial architecture:**

- Sequence length: 14 days
- Hidden size: 64
- Recurrent layers: 2
- Dropout: 0.2
- Optimiser: Adam
- Loss function: MSE

The recurrent models use historical incident sequences, whereas the MLP uses a wider set of engineered predictors. This difference should be considered when interpreting the model comparison.

---

## 7. Forecasting Benchmarks and Evaluation

Two baseline forecasting methods were included:

- **Naive Forecast:** Uses the previous day's observed incident count.
- **Seasonal Naive Forecast:** Uses the observed incident count from seven days earlier.

### Initial Test-Set Results

| Model | MAE | RMSE |
|---|---:|---:|
| Naive (Lag 1) | 4.0526 | 5.4705 |
| Seasonal Naive (Lag 7) | 4.3342 | 5.7941 |
| MLP | 5.4503 | 6.4719 |
| LSTM | 3.2568 | 4.3968 |
| **GRU** | **3.2273** | **4.3782** |

**Evaluation metrics:**

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

Lower MAE and RMSE indicate better forecasting performance.

### Key Findings

The GRU achieved the lowest test MAE and RMSE among the initially evaluated models.

The LSTM also outperformed both naive benchmarks.

The initial MLP performed worse than the baseline methods on the test set, motivating further hyperparameter optimisation.

These evaluations concern rolling one-day-ahead forecasting with observed historical demand available, rather than fully autonomous multi-day forecasting.

---

## 8. Hyperparameter Optimisation

**Optimisation framework:** Optuna

Hyperparameter optimisation was performed using validation-set MAE as the selection criterion.

Each neural network architecture was evaluated across 10 optimisation trials.

### Hyperparameters Investigated

**MLP:**

- First and second hidden-layer sizes
- Learning rate
- Batch size

**LSTM and GRU:**

- Hidden size
- Number of recurrent layers
- Dropout
- Learning rate

### Validation Results

| Model | Original MAE | Best Tuned MAE | Change |
|---|---:|---:|---:|
| MLP | 4.6176 | 3.2984 | 28.57% improvement |
| LSTM | 3.3292 | 3.3052 | 0.72% improvement |
| GRU | 3.2941 | 3.3182 | 0.73% deterioration |

### Model Selection

The original GRU was retained as the selected forecasting model based on its validation MAE of approximately **3.2941**.

The optimised MLP achieved a closely comparable validation MAE of **3.2984**.

The original GRU was selected for the subsequent ambulance demand forecasting and allocation experiment.

**Evaluation limitation:** Initial test-set results were examined before Week 5 hyperparameter optimisation. Therefore, any later tuned-model test comparison must disclose this prior test-set exposure rather than treating it as a completely untouched final holdout.

---

## 9. Daily Ambulance Demand Forecasting

The selected GRU was used to generate station-level incident demand forecasts for **1 January 2026**.

**Historical input:** 18–31 December 2025

**Sequence length:** 14 days

**Forecast horizon:** One day ahead

| Forecast Metric | Result |
|---|---:|
| Forecast date | 1 January 2026 |
| Station areas | 14 |
| Total predicted incidents | 239.66 |
| Highest forecast | Tallaght — 38.36 |
| Lowest forecast | Dun Laoghaire — 0.78 |

These forecasts form the demand inputs for the prescriptive optimisation experiment.

They are predictions rather than verified observations for 1 January 2026.

---

## 10. Prescriptive Analytics: Ambulance Allocation

The prescriptive component investigates hypothetical ambulance allocation across the 14 station areas.

Two metaheuristic algorithms were implemented:

- Genetic Algorithm (GA)
- Simulated Annealing (SA)

### Simulation Assumptions

| Parameter | Value |
|---|---:|
| Hypothetical fleet | 50 ambulances |
| Station areas | 14 |
| Assumed daily capacity | 5 incidents per ambulance |
| Minimum allocation per station | 0 |
| Maximum allocation per station | 50 |
| Allocation type | Non-negative integers |
| Forecast date | 1 January 2026 |

These values are simulation assumptions and are not presented as verified Dublin Fire Brigade operational capacities.

### Optimisation Objective

Minimise total forecast demand exceeding hypothetical station-level ambulance capacity:

\[
\min \sum_{i=1}^{14}\max(0,D_i-5A_i)
\]

Subject to:

\[
\sum_{i=1}^{14}A_i=50
\]

\[
A_i\in\{0,1,2,\ldots,50\}
\]

Where:

- \(D_i\) represents forecast daily incidents at station \(i\).
- \(A_i\) represents ambulances allocated to station \(i\).
- Five incidents per ambulance is the assumed daily coverage capacity.

Both algorithms use the same objective function and constraints.

---

## 11. Genetic Algorithm

The Genetic Algorithm uses population-based evolutionary search to identify ambulance allocations that minimise the objective function.

### Configuration

| Parameter | Value |
|---|---:|
| Population size | 100 |
| Generations | 100 |
| Tournament size | 3 |
| Crossover probability | 0.8 |
| Mutation probability | 0.2 |
| Elitism | Enabled |

Crossover and mutation operations maintain valid integer allocations and the total fleet-size constraint.

### GA Result

**Best objective:** 4.3086 hypothetical unmet incidents.

**Improvement over equal allocation:** 93.25%.

---

## 12. Simulated Annealing

Simulated Annealing explores neighbouring allocation solutions while allowing some worse moves to escape local minima.

### Configuration

| Parameter | Value |
|---|---:|
| Initial temperature | 10.0 |
| Cooling rate | 0.995 |
| Iterations | 5,000 |
| Neighbourhood operation | Transfer one ambulance between stations |
| Initial solution | Equal allocation |

### SA Result

**Best objective:** 4.3086 hypothetical unmet incidents.

**Improvement over equal allocation:** 93.25%.

Both algorithms produced the same allocation in the initial experiment.

---

## 13. Optimisation Results and Comparison

| Method | Unmet Demand | Reduction vs Baseline | Optimality Gap |
|---|---:|---:|---:|
| Equal Allocation | 63.8420 | 0.00% | 59.5333 |
| Genetic Algorithm | 4.3086 | 93.25% | 0.0000 |
| Simulated Annealing | 4.3086 | 93.25% | 0.0000 |
| Exact Dynamic Programming | 4.3086 | 93.25% | 0.0000 |

### Exact Optimisation Verification

Dynamic programming was used to calculate the mathematically optimal solution for the defined allocation problem.

Both GA and SA reached the exact global minimum of **4.3086**.

This establishes global optimality for the specific mathematical scenario, not for real-world ambulance operations.

### Reliability Testing

Each algorithm was evaluated across 10 random seeds.

| Metric | GA | SA |
|---|---:|---:|
| Runs | 10 | 10 |
| Mean objective | 4.31 | 4.31 |
| Standard deviation | 0.00 | 0.00 |
| Best objective | 4.31 | 4.31 |
| Worst objective | 4.31 | 4.31 |
| Objective evaluations per run | 10,000 | 5,001 |

Both algorithms consistently reached the same optimal objective value.

SA used fewer objective evaluations under the chosen configurations. However, objective-evaluation counts alone do not establish lower runtime or greater computational efficiency.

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
| Git | Version control |
| GitHub | Repository management and progress tracking |

---

## 15. Repository Organisation

Main project components include:

- `Notebook.ipynb` — Data exploration, preprocessing, forecasting and optimisation experiments.
- `models/` — Saved neural network weights and model configurations.
- `results/` — Experiment outputs, validation comparisons and optimisation results.
- `README.md` — Project overview, methodology and progress documentation.
- `.gitignore` — Version-control exclusions.

Output files generated during development include:

- Neural network model checkpoints.
- Hyperparameter optimisation trial results.
- Model selection records.
- GA and SA station-level allocation tables.
- GA and SA convergence visualisations.
- Optimisation comparison tables.

**Note:** Some local outputs may currently be stored in `result/` rather than `results/`. The repository should use one consistent results directory when finalised.

---

## 16. Reproducibility

The project uses fixed random seeds for selected training and optimisation experiments.

To reproduce the work:

1. Clone the GitHub repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies.
4. Obtain the 2025 Dublin Fire Brigade ambulance incident dataset from Smart Dublin.
5. Configure the dataset path in the notebook.
6. Execute the notebook sections in chronological order.
7. Review the forecasting and optimisation outputs.

A dependency specification such as `requirements.txt` and clear dataset-loading instructions should be finalised before submission.

Results may vary with package versions, computational environments and stochastic training behaviour.

---

## 17. Project Limitations

The project has several important limitations:

- Only one year of historical ambulance incident data was used.
- The dataset contains incident counts rather than actual ambulance fleet availability.
- Recurrent forecasting models use historical incident demand without additional operational or weather predictors.
- Forecasting is evaluated primarily as a rolling one-day-ahead task.
- The ambulance fleet size of 50 is hypothetical.
- The capacity assumption of five incidents per ambulance per day is hypothetical.
- Geographic distance, ambulance travel times, staffing and response-time constraints are not incorporated.
- The allocation objective permits zero ambulances at individual station areas.
- Optimisation results are based on a single forecast-demand scenario.
- The exact optimum applies only to the specified simplified objective and constraints.
- The initial test set was examined before later hyperparameter tuning.

Further evaluation will investigate sensitivity to allocation assumptions and the robustness of the overall approach.

---

## 18. Project Progress

### Completed

- [x] **Week 1:** Development environment, Python libraries and GitHub repository setup.
- [x] **Week 2:** Dataset loading, validation and exploratory data analysis.
- [x] **Week 3:** Data cleaning, feature engineering, chronological splitting and preprocessing.
- [x] **Week 4:** MLP, LSTM and GRU development, baseline forecasting and initial evaluation.
- [x] **Week 5:** Optuna hyperparameter optimisation, model comparison and selection.
- [x] **Week 6:** GRU demand forecasting, GA and SA allocation, convergence analysis, reliability testing and exact optimisation verification.

### Remaining

- [ ] **Week 7:** Consolidated model and optimisation evaluation, sensitivity analysis and final result visualisations.
- [ ] **Week 8:** Academic report, presentation, demonstration and final submission preparation.

---

## 19. Expected Project Deliverables

The final project aims to provide:

1. A documented ambulance incident analysis and preprocessing workflow.
2. Three trained neural network forecasting models.
3. Baseline and neural network performance comparisons.
4. Hyperparameter optimisation results.
5. Station-level daily ambulance demand forecasts.
6. Genetic Algorithm and Simulated Annealing allocation implementations.
7. Allocation comparisons against an equal-allocation baseline.
8. Exact optimisation verification.
9. Convergence, reliability and sensitivity analysis.
10. A reproducible Jupyter Notebook.
11. A final academic report and project demonstration.

---

## 20. Academic and Ethical Considerations

This project is intended for academic investigation of predictive and prescriptive analytics.

Forecasts are subject to uncertainty, and the optimisation model uses simplified assumptions rather than verified operational constraints.

The results should not be used to make real emergency service deployment decisions without additional data, operational validation, fairness safeguards and consultation with emergency service professionals.

**Project Status:** Week 6 completed. Week 7 evaluation pending.

