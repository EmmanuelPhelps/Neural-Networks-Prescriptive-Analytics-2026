import streamlit as st  # Imports dashboard framework
import pandas as pd  # Imports data manipulation tools
import numpy as np  # Imports numerical tools
import plotly.express as px  # Imports interactive charts
from pathlib import Path  # Imports file path management
import torch  # Imports PyTorch
import torch.nn as nn  # Imports neural network components
import json  # Imports model configuration tools



# Dashboard configuration
st.set_page_config(
    page_title="Dublin Ambulance Analytics",  # Sets browser title
    page_icon="🚑",  # Sets browser icon
    layout="wide",  # Enables wide layout
    initial_sidebar_state="expanded"  # Expands sidebar
)

# Project directories
BASE_DIR = Path(__file__).resolve().parent  # Locates project directory
DATA_DIR = BASE_DIR / "dashboard_data"  # Locates dashboard datasets
RESULTS_DIR = BASE_DIR / "results"  # Locates experimental results
MODELS_DIR = BASE_DIR / "models"  # Locates trained models

# Load dashboard data
@st.cache_data  # Caches loaded datasets
def load_dashboard_data():
    historical = pd.read_csv(DATA_DIR / "historical_daily_demand.csv", parse_dates=["Date"])  # Loads historical demand
    forecasts = pd.read_csv(DATA_DIR / "station_demand_forecasts.csv", parse_dates=["Forecast Date"])  # Loads forecasts
    kpis = pd.read_csv(RESULTS_DIR / "final_project_kpis.csv")  # Loads performance indicators
    return historical, forecasts, kpis  # Returns dashboard datasets

historical, forecasts, kpis = load_dashboard_data()  # Retrieves dashboard data

# GRU forecasting architecture
class GRUForecaster(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()  # Initialises neural network
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, batch_first=True)  # Defines recurrent layers
        self.fc = nn.Linear(hidden_size, 1)  # Defines prediction layer

    def forward(self, x):
        output, _ = self.gru(x)  # Processes historical sequences
        output = self.fc(output[:, -1, :])  # Predicts next-day demand
        return output.squeeze(-1)  # Returns demand predictions


# Load trained GRU model
@st.cache_resource  # Caches trained model
def load_gru_model():
    config_path = MODELS_DIR / "original_gru_config.json"  # Locates configuration
    model_path = MODELS_DIR / "original_gru_model.pth"  # Locates weights
    with open(config_path, "r", encoding="utf-8") as file:  # Opens configuration
        config = json.load(file)  # Loads configuration
    model = GRUForecaster(input_size=config["input_size"], hidden_size=config["hidden_size"], num_layers=config["num_layers"], dropout=config["dropout"])  # Reconstructs architecture
    weights = torch.load(model_path, map_location="cpu", weights_only=True)  # Loads trained weights
    model.load_state_dict(weights, strict=True)  # Restores trained parameters
    model.eval()  # Enables inference mode
    return model, config  # Returns model and configuration


# Scenario optimisation (research simulation only)
@st.cache_data(show_spinner=False)
def optimise_scenario(demand, fleet, capacity, minimum, seed=42):
    import time  # Measures algorithm runtime
    demand = np.asarray(demand, dtype=float)  # Converts demand to numeric array
    n = len(demand)  # Counts stations
    if n < 2 or not np.isfinite(demand).all() or (demand < 0).any() or fleet < n * minimum or capacity <= 0:
        raise ValueError('Invalid allocation scenario')  # Rejects infeasible inputs
    def score(a):
        return float(np.maximum(demand - capacity * a, 0).sum())  # Calculates shortfall
    equal = np.full(n, fleet // n, dtype=int)  # Creates equal baseline
    equal[:fleet % n] += 1  # Distributes remainder alphabetically
    def mutate(a, rng):
        b = a.copy()  # Copies allocation
        donors = np.flatnonzero(b > minimum)  # Finds feasible donors
        if len(donors):
            donor = rng.choice(donors)  # Selects donor
            receiver = rng.integers(n - 1)  # Selects another station
            receiver += receiver >= donor  # Excludes donor
            b[donor] -= 1  # Removes one ambulance
            b[receiver] += 1  # Transfers ambulance
        return b  # Returns feasible neighbour
    rng = np.random.default_rng(seed)  # Sets GA seed
    start = time.perf_counter()  # Starts GA timer
    pop = [rng.multinomial(fleet - n * minimum, np.full(n, 1/n)) + minimum for _ in range(100)]  # Creates population
    pop[0] = equal.copy()  # Includes baseline
    ga_best, ga_score, ga_history = equal.copy(), float('inf'), []  # Initialises GA tracking
    for generation in range(100):
        scores = np.array([score(a) for a in pop])  # Evaluates population
        idx = int(scores.argmin())  # Finds generation winner
        if scores[idx] < ga_score:
            ga_best, ga_score = pop[idx].copy(), float(scores[idx])  # Updates global best
        ga_history.append(ga_score)  # Records convergence
        if generation == 99:
            break  # Avoids unevaluated final offspring
        def parent():
            ids = rng.choice(100, 3, replace=False)  # Samples tournament
            return pop[ids[scores[ids].argmin()]].copy()  # Selects winner
        new = [ga_best.copy()]  # Preserves elite
        while len(new) < 100:
            a, b = parent(), parent()  # Selects parents
            if rng.random() < .8:
                mask = rng.random(n) < .5  # Creates crossover mask
                a[mask] = b[mask]  # Combines parents
                while a.sum() < fleet:
                    a[rng.integers(n)] += 1  # Repairs deficit
                while a.sum() > fleet:
                    a[rng.choice(np.flatnonzero(a > minimum))] -= 1  # Repairs excess
            if rng.random() < .2:
                a = mutate(a, rng)  # Applies mutation
            new.append(a)  # Adds offspring
        pop = new  # Replaces population
    ga_time = time.perf_counter() - start  # Records GA runtime
    rng = np.random.default_rng(seed)  # Sets SA seed
    start = time.perf_counter()  # Starts SA timer
    current = equal.copy()  # Starts from equal allocation
    current_score = score(current)  # Evaluates initial solution
    sa_best, sa_score = current.copy(), current_score  # Initialises best solution
    sa_history = [sa_score]  # Records initial score
    temperature = 10.0  # Sets initial temperature
    for _ in range(5000):
        candidate = mutate(current, rng)  # Generates neighbour
        value = score(candidate)  # Evaluates neighbour
        delta = value - current_score  # Calculates score change
        if delta <= 0 or rng.random() < np.exp(-delta / temperature):
            current, current_score = candidate, value  # Accepts candidate
        if current_score < sa_score:
            sa_best, sa_score = current.copy(), current_score  # Updates best
        sa_history.append(sa_score)  # Records convergence
        temperature *= .995  # Cools temperature
    sa_time = time.perf_counter() - start  # Records SA runtime
    start = time.perf_counter()  # Starts exact benchmark timer
    dp = np.full((n + 1, fleet + 1), np.inf)  # Creates dynamic programming table
    choice = np.zeros((n + 1, fleet + 1), dtype=int)  # Stores decisions
    dp[0, 0] = 0  # Sets initial state
    for i in range(1, n + 1):
        for used in range(i * minimum, fleet + 1):
            for a in range(minimum, used - (i - 1) * minimum + 1):
                value = dp[i-1, used-a] + max(0, demand[i-1] - a * capacity)  # Evaluates transition
                if value < dp[i, used]:
                    dp[i, used], choice[i, used] = value, a  # Saves best transition
    exact = np.zeros(n, dtype=int)  # Creates exact allocation
    remaining = fleet  # Tracks remaining fleet
    for i in range(n, 0, -1):
        exact[i-1] = choice[i, remaining]  # Recovers station allocation
        remaining -= exact[i-1]  # Updates remaining fleet
    exact_time = time.perf_counter() - start  # Records benchmark runtime
    allocations = {'Equal Allocation': equal, 'Genetic Algorithm': ga_best, 'Simulated Annealing': sa_best, 'Exact Optimisation': exact}  # Collects solutions
    for a in allocations.values():
        assert a.sum() == fleet and (a >= minimum).all()  # Verifies feasibility
        assert score(a) >= score(exact) - 1e-8  # Verifies exact lower bound
    return allocations, ga_history, sa_history, [ga_time, sa_time, exact_time]  # Returns results


# Sidebar navigation
st.sidebar.title("🚑 Dublin Ambulance Analytics")  # Displays sidebar title

st.sidebar.caption("Neural Networks & Prescriptive Analytics 2026")  # Displays module name

page = st.sidebar.radio(
    "Navigation",  # Defines navigation label
    [
        "Project Overview",
        "Historical Demand Analysis",
        "Neural Network Performance",
        "Ambulance Demand Forecasting",
        "Allocation Optimisation",
        "Sensitivity Analysis",
        "Research Findings"
    ]
)

st.sidebar.divider()  # Separates sidebar sections

st.sidebar.info("Academic research and simulation only.")  # Displays usage disclaimer

# Project overview page
if page == "Project Overview":

    st.title("🚑 Dublin Emergency Ambulance Analytics")  # Displays dashboard title

    st.subheader("Demand Forecasting and Deployment Optimisation")  # Displays project subtitle

    st.markdown(
        "An integrated predictive and prescriptive analytics "
        "framework for emergency ambulance resource planning in Dublin."
    )  # Displays project description

    st.divider()  # Separates dashboard sections

    # Calculate overview indicators
    station_columns = historical.columns.drop("Date")  # Identifies station columns
    total_incidents = historical[station_columns].sum().sum()  # Calculates historical incidents
    total_stations = len(station_columns)  # Counts station areas
    total_forecast = forecasts["Predicted Incidents"].sum()  # Calculates forecast demand

    # Display key performance indicators
    col1, col2, col3, col4 = st.columns(4)  # Creates four KPI columns

    col1.metric("Historical Incidents", f"{total_incidents:,.0f}")  # Displays incident total
    col2.metric("Station Areas", total_stations)  # Displays station count
    col3.metric("Predicted Daily Demand", f"{total_forecast:.2f}")  # Displays forecast total
    col4.metric("Selected Model", "GRU")  # Displays selected model

    st.divider()  # Separates performance section

    st.subheader("Forecasting and Optimisation Performance")  # Displays section heading

    col5, col6, col7, col8 = st.columns(4)  # Creates performance columns

    col5.metric("GRU Test MAE", "3.2273")  # Displays verified test MAE
    col6.metric("GRU Test RMSE", "4.3782")  # Displays verified test RMSE
    col7.metric("Shortfall Reduction", "93.25%")  # Displays verified simulated reduction
    col8.metric("Predicted Coverage", "98.20%")  # Displays verified simulated coverage

    st.caption("Optimisation results assume 50 ambulances and five incidents per ambulance per day.")  # Explains simulation assumptions

    st.divider()  # Separates visualisation section

    st.subheader("Final Project Performance Summary")  # Displays visualisation heading

    summary_image = RESULTS_DIR / "final_project_performance_summary.png"  # Locates existing visualisation

    if summary_image.exists():  # Checks image availability
        st.image(str(summary_image), width="stretch")  # Displays full-width image  
    else:
        st.warning("Performance summary image not found.")  # Reports missing image

    st.divider()  # Separates methodology section

    st.subheader("Project Methodology")  # Displays methodology heading

    st.markdown("""
    1. Historical ambulance demand analysis.
    2. Data preprocessing and feature engineering.
    3. MLP, LSTM and GRU development.
    4. Optuna hyperparameter optimisation.
    5. Daily ambulance demand forecasting.
    6. Genetic Algorithm and Simulated Annealing optimisation.
    7. Exact optimisation verification.
    8. Sensitivity analysis and decision support.
    """)  # Displays completed methodology

    st.warning(
        "This dashboard is an academic research prototype. "
        "Forecasting and allocation results must not be used "
        "for real-world emergency ambulance deployment."
    )  # Displays safety disclaimer






## Historical demand analysis page
elif page == "Historical Demand Analysis":

    st.title("Historical Ambulance Demand Analysis")  # Displays page title

    st.caption("Dublin Fire Brigade ambulance incidents — 2025")  # Displays dataset period

    station_columns = historical.columns.drop("Date").tolist()  # Identifies station areas

    # Interactive filters
    st.subheader("Filter Historical Demand")  # Displays filter heading

    filter_col1, filter_col2 = st.columns(2)  # Creates filter columns

    with filter_col1:
        selected_stations = st.multiselect(
            "Select station areas",
            options=station_columns,
            default=station_columns
        )  # Enables station selection

    with filter_col2:
        selected_dates = st.date_input(
            "Select date range",
            value=(historical["Date"].min().date(),
                   historical["Date"].max().date()),
            min_value=historical["Date"].min().date(),
            max_value=historical["Date"].max().date()
        )  # Enables date filtering

    if not selected_stations:  # Checks station selection
        st.warning("Please select at least one station.")
        st.stop()

    if len(selected_dates) != 2:  # Checks date selection
        st.warning("Please select a complete date range.")
        st.stop()

    start_date, end_date = selected_dates  # Retrieves selected dates

    filtered_data = historical.loc[
        (historical["Date"] >= pd.Timestamp(start_date)) &
        (historical["Date"] <= pd.Timestamp(end_date)),
        ["Date"] + selected_stations
    ].copy()  # Filters historical demand

    if filtered_data.empty:  # Checks filtered data availability
        st.warning("No data available for the selected period.")
        st.stop()

    filtered_data["Total Demand"] = filtered_data[selected_stations].sum(axis=1)  # Calculates daily demand

    # Historical demand indicators
    st.divider()  # Separates dashboard sections

    col1, col2, col3, col4 = st.columns(4)  # Creates KPI columns

    col1.metric("Total Incidents", f"{filtered_data['Total Demand'].sum():,.0f}")  # Displays total incidents

    col2.metric("Average Daily Demand", f"{filtered_data['Total Demand'].mean():.2f}")  # Displays daily average

    col3.metric("Peak Daily Demand", f"{filtered_data['Total Demand'].max():,.0f}")  # Displays maximum demand

    col4.metric("Selected Stations", len(selected_stations))  # Displays station count

    # Daily demand trend
    st.subheader("Daily Ambulance Demand Trend")  # Displays chart heading

    daily_fig = px.line(
        filtered_data,
        x="Date",
        y="Total Demand",
        title="Daily Ambulance Incidents",
        labels={"Total Demand": "Ambulance Incidents"}
    )  # Creates interactive daily trend

    st.plotly_chart(daily_fig, width="stretch")  # Displays daily trend

    # Monthly demand analysis
    st.subheader("Monthly Ambulance Demand")  # Displays monthly heading

    monthly_demand = filtered_data.set_index("Date")["Total Demand"].resample("MS").sum().reset_index()  # Aggregates monthly demand

    monthly_fig = px.bar(
        monthly_demand,
        x="Date",
        y="Total Demand",
        title="Monthly Incident Distribution",
        labels={"Date": "Month", "Total Demand": "Incidents"}
    )  # Creates monthly demand chart

    st.plotly_chart(monthly_fig, width="stretch")  # Displays monthly demand

    # Station demand comparison
    st.subheader("Demand by Station Area")  # Displays station heading

    station_totals = filtered_data[selected_stations].sum().reset_index()  # Calculates station totals

    station_totals.columns = ["Station", "Total Incidents"]  # Renames columns

    station_totals = station_totals.sort_values("Total Incidents", ascending=True)  # Sorts station demand

    station_fig = px.bar(
        station_totals,
        x="Total Incidents",
        y="Station",
        orientation="h",
        color="Total Incidents",
        color_continuous_scale="Blues",
        title="Ambulance Demand Across Selected Stations"
    )  # Creates station comparison chart

    st.plotly_chart(station_fig, width="stretch")  # Displays station comparison

    # Individual station trends
    st.subheader("Individual Station Demand Trends")  # Displays trend heading

    station_trends = filtered_data.melt(
        id_vars="Date",
        value_vars=selected_stations,
        var_name="Station",
        value_name="Incidents"
    )  # Converts demand into long format

    trend_fig = px.line(
        station_trends,
        x="Date",
        y="Incidents",
        color="Station",
        title="Daily Demand by Station"
    )  # Creates individual station trends

    st.plotly_chart(trend_fig, width="stretch")  # Displays station trends

    # Filtered historical data
    st.subheader("Historical Demand Records")  # Displays table heading

    st.dataframe(filtered_data, width="stretch", hide_index=True)  # Displays filtered records

    st.download_button(
        label="Download Filtered Historical Data",
        data=filtered_data.to_csv(index=False).encode("utf-8"),
        file_name="filtered_ambulance_demand.csv",
        mime="text/csv"
    )  # Enables CSV download

    st.info(
        "Zero recorded incidents may reflect low demand or "
        "limitations in historical reporting."
    )  # Explains data limitations

   
   
   
   
   
    
# Neural network performance page
elif page == "Neural Network Performance":

    st.title("Neural Network Forecasting Performance")  # Displays page title

    st.caption("Evaluation of MLP, LSTM and GRU forecasting models")  # Displays page description

    # Load existing experimental results
    model_results = pd.read_csv(RESULTS_DIR / "forecasting_model_comparison.csv")  # Loads model comparison

    tuning_results = pd.read_csv(RESULTS_DIR / "hyperparameter_optimisation_comparison.csv")  # Loads tuning results

    station_results = pd.read_csv(RESULTS_DIR / "gru_station_performance.csv")  # Loads station performance

    bias_results = pd.read_csv(RESULTS_DIR / "gru_station_prediction_bias.csv")  # Loads prediction bias

    # Key performance indicators
    col1, col2, col3, col4 = st.columns(4)  # Creates KPI columns

    col1.metric("Selected Model", "GRU")  # Displays selected model

    col2.metric("Test MAE", "3.2273")  # Displays test MAE

    col3.metric("Test RMSE", "4.3782")  # Displays test RMSE

    col4.metric("MAE Improvement", "20.36%")  # Displays baseline improvement

    st.divider()  # Separates dashboard sections

    # Interactive evaluation tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "Model Comparison",
        "Hyperparameter Optimisation",
        "Station Performance",
        "Prediction Bias"
    ])  # Creates evaluation tabs

    # Tab 1: Model comparison
    with tab1:

        st.subheader("Forecasting Model Comparison")  # Displays comparison heading

        selected_metric = st.radio(
            "Select evaluation metric",
            ["MAE", "RMSE"],
            horizontal=True
        )  # Enables metric selection

        sorted_results = model_results.sort_values(selected_metric)  # Ranks models by error

        comparison_fig = px.bar(
            sorted_results,
            x="Model",
            y=selected_metric,
            color="Model",
            text_auto=".4f",
            title=f"Test {selected_metric} Comparison"
        )  # Creates model comparison chart

        st.plotly_chart(comparison_fig, width="stretch")  # Displays comparison chart

        st.dataframe(
            sorted_results.round(4),
            width="stretch",
            hide_index=True
        )  # Displays evaluation results

        st.success(
            "The original GRU achieved the lowest MAE and RMSE "
            "among the original forecasting models."
        )  # Explains model performance

        st.info(
            "Lower MAE and RMSE values indicate better "
            "forecasting accuracy."
        )  # Explains evaluation metrics

        st.caption(
            "The test set was previously examined before "
            "hyperparameter optimisation."
        )  # Explains evaluation limitation

    # Tab 2: Hyperparameter optimisation
    with tab2:

        st.subheader("Optuna Hyperparameter Optimisation")  # Displays tuning heading

        tuning_fig = px.bar(
            x=["MLP", "LSTM", "GRU"],
            y=[28.5680, 0.7219, -0.7303],
            color=["MLP", "LSTM", "GRU"],
            text_auto=".2f",
            labels={
                "x": "Neural Network",
                "y": "Validation MAE Improvement (%)",
                "color": "Model"
            },
            title="Impact of Hyperparameter Optimisation"
        )  # Creates tuning improvement chart

        tuning_fig.add_hline(y=0, line_dash="dash")  # Adds zero improvement reference

        st.plotly_chart(tuning_fig, width="stretch")  # Displays tuning chart

        st.dataframe(
            tuning_results.round(4),
            width="stretch",
            hide_index=True
        )  # Displays tuning results

        st.markdown("""
        **Key findings**

        - MLP achieved a 28.57% validation MAE improvement.
        - LSTM achieved a 0.72% validation MAE improvement.
        - GRU tuning produced a 0.73% deterioration.
        - The original GRU was retained as the selected model.
        """)  # Displays tuning findings

        st.caption(
            "Hyperparameter optimisation was evaluated using "
            "validation data rather than test data."
        )  # Explains tuning methodology

    # Tab 3: Station performance
    with tab3:

        st.subheader("GRU Station-Level Performance")  # Displays station heading

        station_metric = st.radio(
            "Select station evaluation metric",
            ["MAE", "RMSE"],
            horizontal=True,
            key="station_metric"
        )  # Enables station metric selection

        selected_station_results = station_results.sort_values(
            station_metric,
            ascending=True
        )  # Sorts station prediction errors

        station_performance_fig = px.bar(
            selected_station_results,
            x=station_metric,
            y="Station",
            orientation="h",
            color=station_metric,
            color_continuous_scale="Blues",
            text_auto=".2f",
            title=f"GRU Station-Level {station_metric}"
        )  # Creates station performance chart

        station_performance_fig.update_layout(height=650)  # Adjusts chart height

        st.plotly_chart(
            station_performance_fig,
            width="stretch"
        )  # Displays station performance

        st.dataframe(
            station_results.round(4),
            width="stretch",
            hide_index=True
        )  # Displays station evaluation table

        st.info(
            "Tallaght recorded the highest absolute forecasting "
            "error, while Dun Laoghaire recorded the lowest."
        )  # Explains station performance

    # Tab 4: Prediction bias
    with tab4:

        st.subheader("GRU Prediction Bias Analysis")  # Displays bias heading

        bias_col1, bias_col2, bias_col3 = st.columns(3)  # Creates bias KPI columns

        bias_col1.metric("Overall Prediction Bias", "-0.6278")  # Displays overall bias

        bias_col2.metric("Underpredicted Stations", "12")  # Displays underprediction count

        bias_col3.metric("Overpredicted Stations", "2")  # Displays overprediction count

        bias_image = RESULTS_DIR / "gru_station_prediction_bias.png"  # Locates saved bias chart

        if bias_image.exists():  # Checks chart availability

            st.image(str(bias_image), width="stretch")  # Displays existing bias chart

        st.dataframe(
            bias_results.round(4),
            width="stretch",
            hide_index=True
        )  # Displays prediction bias results

        st.warning(
            "The GRU tends to underestimate ambulance demand. "
            "Forecast uncertainty should be considered when "
            "interpreting allocation optimisation results."
        )  # Explains prediction risk

    # Model selection justification
    st.divider()  # Separates model selection section

    st.subheader("Final Model Selection")  # Displays selection heading

    st.markdown("""
    The original Gated Recurrent Unit (GRU) was selected
    based on its validation forecasting performance.

    **Model configuration**

    - Architecture: Gated Recurrent Unit
    - Hidden size: 64
    - Recurrent layers: 2
    - Dropout: 0.2
    - Historical input window: 14 days
    - Trainable parameters: 37,889
    - Optimiser: Adam
    - Learning rate: 0.001
    """)  # Displays selected model configuration

    st.caption(
        "The performance difference between the GRU and LSTM "
        "is small and does not establish statistical significance."
    )  # Explains model comparison limitation

    st.download_button(
        label="Download Model Evaluation Results",
        data=model_results.to_csv(index=False).encode("utf-8"),
        file_name="forecasting_model_evaluation.csv",
        mime="text/csv"
    )  # Enables evaluation results download


    
    
    
    
    
    
# Ambulance demand forecasting page
elif page == "Ambulance Demand Forecasting":

    st.title("Ambulance Demand Forecasting")  # Displays page title

    st.caption("Next-day demand prediction using the trained GRU model")  # Displays description

    model, config = load_gru_model()  # Loads trained GRU

    sequence_length = config["sequence_length"]  # Retrieves input window

    scaling_divisor = config["demand_scaling_divisor"]  # Retrieves scaling factor

    station_columns = sorted(historical.columns.drop("Date").tolist())  # Identifies station areas

    historical_sorted = historical.sort_values("Date").reset_index(drop=True)  # Sorts historical records

    st.success("Trained GRU model loaded successfully.")  # Confirms model availability

    # Forecast configuration
    st.subheader("Forecast Configuration")  # Displays configuration heading

    minimum_date = historical_sorted["Date"].min() + pd.Timedelta(days=sequence_length)  # Defines earliest forecast date

    maximum_date = historical_sorted["Date"].max() + pd.Timedelta(days=1)  # Defines latest forecast date

    forecast_date = st.date_input(
        "Select forecast date",
        value=maximum_date.date(),
        min_value=minimum_date.date(),
        max_value=maximum_date.date()
    )  # Enables forecast date selection

    forecast_timestamp = pd.Timestamp(forecast_date)  # Converts selected date

    history_start = forecast_timestamp - pd.Timedelta(days=sequence_length)  # Defines historical window start

    input_history = historical_sorted.loc[
        (historical_sorted["Date"] >= history_start) &
        (historical_sorted["Date"] < forecast_timestamp)
    ].copy()  # Extracts previous 14 days

    if len(input_history) != sequence_length:  # Validates sequence length
        st.error("Insufficient historical data for forecasting.")
        st.stop()

    expected_dates = pd.date_range(
        start=history_start,
        periods=sequence_length,
        freq="D"
    )  # Creates expected historical dates

    if not np.array_equal(
        input_history["Date"].to_numpy(),
        expected_dates.to_numpy()
    ):  # Checks consecutive historical dates
        st.error("The historical input window contains missing dates.")
        st.stop()

    # Display model information
    col1, col2, col3, col4 = st.columns(4)  # Creates configuration columns

    col1.metric("Forecasting Model", "GRU")  # Displays model name

    col2.metric("Historical Window", f"{sequence_length} days")  # Displays sequence length

    col3.metric("Station Areas", len(station_columns))  # Displays station count

    col4.metric("Model Parameters", "37,889")  # Displays trained parameters

    st.caption(
        f"Historical input period: "
        f"{input_history['Date'].min():%d %B %Y} to "
        f"{input_history['Date'].max():%d %B %Y}"
    )  # Displays historical input period

    st.divider()  # Separates forecasting section

    # Prepare GRU input sequences
    input_values = input_history[station_columns].to_numpy(dtype=np.float32)  # Extracts historical demand

    input_sequences = input_values.T[:, :, np.newaxis]  # Creates station sequences

    input_sequences = input_sequences / scaling_divisor  # Applies original scaling

    input_tensor = torch.tensor(
        input_sequences,
        dtype=torch.float32
    )  # Converts sequences into tensors

    # Generate model predictions
    with torch.inference_mode():
        predictions = model(input_tensor).cpu().numpy().reshape(-1)  # Generates next-day predictions

    predictions = np.maximum(predictions, 0)  # Prevents negative demand

    prediction_df = pd.DataFrame({
        "Station": station_columns,
        "Forecast Date": forecast_timestamp,
        "Predicted Incidents": predictions
    })  # Creates forecast results

    prediction_df = prediction_df.sort_values(
        "Predicted Incidents",
        ascending=False
    ).reset_index(drop=True)  # Ranks predicted demand

    st.session_state["generated_forecasts"] = prediction_df.copy()  # Stores forecasts for optimisation

    # Forecast indicators
    st.subheader("Generated Demand Forecast")  # Displays results heading

    total_predicted = prediction_df["Predicted Incidents"].sum()  # Calculates total predicted demand

    average_predicted = prediction_df["Predicted Incidents"].mean()  # Calculates average station demand

    highest_station = prediction_df.iloc[0]  # Identifies highest-demand station

    result_col1, result_col2, result_col3 = st.columns(3)  # Creates forecast KPI columns

    result_col1.metric(
        "Total Predicted Demand",
        f"{total_predicted:.2f}"
    )  # Displays total predicted demand

    result_col2.metric(
        "Average Station Demand",
        f"{average_predicted:.2f}"
    )  # Displays average predicted demand

    result_col3.metric(
        "Highest Station Demand",
        f"{highest_station['Predicted Incidents']:.2f}"
    )  # Displays highest predicted demand

    st.info(
        f"Highest predicted demand: {highest_station['Station']}"
    )  # Displays highest-demand station

    # Forecast visualisation
    forecast_fig = px.bar(
        prediction_df.sort_values("Predicted Incidents"),
        x="Predicted Incidents",
        y="Station",
        orientation="h",
        color="Predicted Incidents",
        color_continuous_scale="Blues",
        text_auto=".2f",
        title=f"Predicted Ambulance Demand — {forecast_date}"
    )  # Creates interactive forecast chart

    forecast_fig.update_layout(height=650)  # Adjusts chart height

    st.plotly_chart(forecast_fig, width="stretch")  # Displays forecast chart

    # Historical input visualisation
    st.subheader("Historical Demand Used for Prediction")  # Displays input heading

    selected_station = st.selectbox(
        "Select station area",
        station_columns
    )  # Enables individual station selection

    history_fig = px.line(
        input_history,
        x="Date",
        y=selected_station,
        markers=True,
        labels={selected_station: "Recorded Incidents"},
        title=f"Previous 14 Days — {selected_station}"
    )  # Creates historical input chart

    st.plotly_chart(history_fig, width="stretch")  # Displays historical input chart

    selected_prediction = prediction_df.loc[
        prediction_df["Station"] == selected_station,
        "Predicted Incidents"
    ].iloc[0]  # Retrieves selected station forecast

    st.metric(
        f"Predicted Demand — {selected_station}",
        f"{selected_prediction:.2f}"
    )  # Displays individual station forecast

    # Reference forecast verification
    if forecast_timestamp == forecasts["Forecast Date"].max():  # Checks reference forecast date

        reference_comparison = prediction_df.merge(
            forecasts[["Station", "Predicted Incidents"]],
            on="Station",
            suffixes=("_Generated", "_Saved"),
            validate="one_to_one"
        )  # Aligns generated and saved forecasts

        maximum_difference = np.abs(
            reference_comparison["Predicted Incidents_Generated"] -
            reference_comparison["Predicted Incidents_Saved"]
        ).max()  # Calculates maximum forecast difference

        if len(reference_comparison) == len(station_columns) and maximum_difference < 0.001:
            st.success(
                "Generated predictions match the saved reference forecasts."
            )  # Confirms forecast reproducibility
        else:
            st.warning(
                f"Reference forecast difference detected: "
                f"{maximum_difference:.6f}"
            )  # Reports forecast discrepancy

    # Forecast results table
    st.subheader("Station-Level Forecast Results")  # Displays results heading

    st.dataframe(
        prediction_df.round(4),
        width="stretch",
        hide_index=True
    )  # Displays prediction results

    st.download_button(
        label="Download Generated Forecasts",
        data=prediction_df.to_csv(index=False).encode("utf-8"),
        file_name=f"ambulance_forecast_{forecast_date}.csv",
        mime="text/csv"
    )  # Enables forecast download

    st.warning(
        "This model uses historical ambulance incident data. "
        "Predictions are research estimates, not live emergency "
        "demand forecasts or operational deployment instructions."
    )  # Explains forecasting limitations

# Interactive allocation optimisation page
elif page == "Allocation Optimisation":
    st.title("Ambulance Allocation Optimisation")  # Displays page heading
    st.warning("Academic simulation only: fleet, capacity and station constraints are hypothetical, not operational deployment instructions.")  # Explains limitations
    sources = ["Saved reference forecast"]  # Provides reference scenario
    if "generated_forecasts" in st.session_state:
        sources.append("Latest generated GRU forecast")  # Enables generated forecasts
    source = st.radio("Demand source", sources)  # Selects forecast source
    scenario = (forecasts if source == sources[0] else st.session_state["generated_forecasts"]).sort_values("Station").reset_index(drop=True)  # Aligns station demand
    demand = scenario["Predicted Incidents"].to_numpy(dtype=float)  # Extracts demand
    n = len(demand)  # Counts stations
    if n != 14 or scenario["Station"].duplicated().any() or scenario["Forecast Date"].nunique() != 1 or not np.isfinite(demand).all() or (demand < 0).any():
        st.error("Forecast must contain 14 unique stations, one date and valid nonnegative demand.")  # Rejects invalid forecasts
        st.stop()
    st.caption(f"Forecast date: {scenario['Forecast Date'].iloc[0]:%d %B %Y} | {source}")  # Identifies scenario
    c1, c2, c3 = st.columns(3)  # Creates scenario controls
    fleet = c1.slider("Available ambulances", 14, 100, 50)  # Selects fleet
    capacity = c2.slider("Daily incidents per ambulance", 2, 10, 5)  # Selects hypothetical capacity
    minimum = c3.selectbox("Minimum ambulances per station", [0, 1, 2, 3])  # Selects coverage constraint
    if fleet < n * minimum:
        st.error("Insufficient fleet for the minimum station allocation.")  # Rejects infeasible scenario
        st.stop()
    total = float(demand.sum())  # Calculates predicted demand
    c1, c2, c3 = st.columns(3)  # Creates scenario metrics
    c1.metric("Predicted demand", f"{total:.2f}")  # Displays demand
    c2.metric("Hypothetical capacity", fleet * capacity)  # Displays capacity
    c3.metric("Reserved ambulances", n * minimum)  # Displays minimum allocation
    key = (source, str(scenario['Forecast Date'].iloc[0]), tuple(scenario['Station']), tuple(demand), fleet, capacity, minimum)  # Identifies current scenario
    if st.button("Run allocation optimisation", type="primary"):
        with st.spinner("Running GA, SA and exact benchmark..."):
            result = optimise_scenario(tuple(demand), fleet, capacity, minimum)  # Executes algorithms
            st.session_state['allocation_run'] = (key, result)  # Stores current results
    saved = st.session_state.get('allocation_run')  # Retrieves latest run
    if saved is None or saved[0] != key:
        st.info("Run optimisation to calculate results for the current scenario.")  # Prevents stale results
        st.stop()
    allocations, ga_history, sa_history, runtimes = saved[1]  # Retrieves solutions
    scores = {name: float(np.maximum(demand - a * capacity, 0).sum()) for name, a in allocations.items()}  # Computes shortfalls
    baseline = scores['Equal Allocation']  # Retrieves baseline shortfall
    optimum = scores['Exact Optimisation']  # Retrieves exact optimum
    comparison = pd.DataFrame([{'Algorithm': name, 'Unmet Demand': value, 'Improvement (%)': 100*(baseline-value)/baseline if baseline > 0 else np.nan, 'Demand Coverage (%)': 100*(total-value)/total if total > 0 else np.nan, 'Gap to Optimum': max(0, value-optimum), 'Runtime (s)': runtime, 'Objective Evaluations': evaluations} for (name,value),runtime,evaluations in zip(scores.items(), [np.nan]+runtimes, [1,10000,5001,np.nan])])  # Builds comparison table
    st.subheader("Algorithm Comparison")  # Displays comparison heading
    st.dataframe(comparison.round(4), hide_index=True, width="stretch")  # Displays comparison results
    st.plotly_chart(px.bar(comparison, x="Algorithm", y="Unmet Demand", color="Algorithm", text_auto=".4f"), width="stretch")  # Displays shortfall chart
    st.caption("GA and SA use different evaluation budgets. Runtime is measured on the first execution of a cached scenario; exact DP uses state transitions rather than comparable objective evaluations. Improvement is undefined when baseline shortfall is zero.")  # Explains comparison limits
    st.subheader("Convergence")  # Displays convergence heading
    convergence = pd.concat([pd.DataFrame({'Algorithm':name, 'Objective Evaluations':steps, 'Best Shortfall':history}) for name,steps,history in [('GA',np.arange(1,101)*100,ga_history),('SA',np.arange(1,5002),sa_history)]], ignore_index=True)  # Aligns curves by evaluation count
    st.plotly_chart(px.line(convergence, x="Objective Evaluations", y="Best Shortfall", color="Algorithm"), width="stretch")  # Displays convergence
    st.subheader("Station-Level Allocations")  # Displays allocation heading
    station_table = scenario[['Station','Forecast Date','Predicted Incidents']].copy()  # Creates station table
    for name, a in allocations.items():
        station_table[name + ' Ambulances'] = a  # Adds allocated ambulances
        station_table[name + ' Shortfall'] = np.maximum(demand-a*capacity,0)  # Adds station shortfall
    allocation_columns = [name+' Ambulances' for name in allocations]  # Selects allocation columns
    st.plotly_chart(px.bar(station_table, x="Station", y=allocation_columns, barmode="group"), width="stretch")  # Displays allocation chart
    st.dataframe(station_table.round(4), hide_index=True, width="stretch")  # Displays station details
    st.download_button("Download Station Allocations", station_table.to_csv(index=False).encode('utf-8'), "station_allocations.csv", "text/csv")  # Exports station results
    st.download_button("Download Algorithm Comparison", comparison.to_csv(index=False).encode('utf-8'), "allocation_comparison.csv", "text/csv")  # Exports comparison
    st.caption("Seed 42; GA population 100, generations 100, crossover 0.8, mutation 0.2; SA 5,000 iterations, temperature 10, cooling 0.995. Equal allocation remainder follows alphabetical station order. Zero allocation is permitted only when minimum is zero. No travel times, staffing or forecast uncertainty are modelled.")  # Documents assumptions

# Sensitivity analysis page
elif page == "Sensitivity Analysis":
    st.title("Sensitivity Analysis")  # Displays page title
    st.caption("Week 7 reference scenarios — 1 January 2026; hypothetical capacity and fleet assumptions.")  # Identifies experiment scope
    tabs = st.tabs(["Fleet Size", "Ambulance Capacity", "Minimum Station Coverage"])  # Creates analysis tabs
    specifications = [
        ("fleet_size_sensitivity.csv", "Fleet Size", "Optimal Allocation Shortfall", "Equal Allocation Shortfall", "Capacity fixed at five incidents per ambulance; minimum allocation zero."),
        ("ambulance_capacity_sensitivity.csv", "Capacity per Ambulance", "Optimal Allocation Shortfall", "Equal Allocation Shortfall", "Fleet fixed at 50 ambulances; minimum allocation zero."),
        ("minimum_station_coverage.csv", "Minimum Ambulances", "Unmet Demand", None, "Fleet fixed at 50 and capacity at five incidents per ambulance.")
    ]  # Defines saved experiment schemas
    for tab, (filename, axis, optimal, baseline, assumption) in zip(tabs, specifications):
        with tab:
            st.info(assumption)  # Displays fixed assumptions
            path = RESULTS_DIR / filename  # Locates saved results
            if not path.exists():
                st.error(f"Missing result file: {filename}")  # Reports missing input
                continue
            data = pd.read_csv(path)  # Loads experiment results
            required = [axis, optimal, "Demand Coverage (%)"] + ([baseline] if baseline else [])  # Defines required columns
            if not set(required).issubset(data.columns):
                st.error(f"Missing columns: {', '.join(sorted(set(required) - set(data.columns)))}")  # Reports schema mismatch
                continue
            data = data.sort_values(axis)  # Orders scenarios
            options = data[axis].tolist()  # Retrieves tested scenarios
            chosen = st.selectbox("Inspect a tested scenario", options, key=filename)  # Selects scenario
            row = data.loc[data[axis] == chosen].iloc[0]  # Retrieves selected result
            c1, c2, c3 = st.columns(3)  # Creates metrics
            c1.metric(axis, str(chosen))  # Displays scenario value
            c2.metric("Simulated shortfall", f"{row[optimal]:.4f}")  # Displays shortfall
            c3.metric("Demand coverage", f"{row['Demand Coverage (%)']:.2f}%")  # Displays coverage
            series = [optimal] + ([baseline] if baseline else [])  # Selects comparison series
            fig = px.line(data, x=axis, y=series, markers=True, title="Simulated demand shortfall")  # Creates comparison chart
            fig.add_vline(x=chosen, line_dash="dash")  # Highlights selected scenario
            st.plotly_chart(fig, width="stretch", key=filename + "_shortfall")  # Displays chart
            coverage_fig = px.line(data, x=axis, y="Demand Coverage (%)", markers=True, title="Predicted demand coverage")  # Creates coverage chart
            coverage_fig.update_yaxes(range=[0, 105])  # Sets percentage scale
            st.plotly_chart(coverage_fig, width="stretch", key=filename + "_coverage")  # Displays coverage chart
            st.dataframe(data.round(4), hide_index=True, width="stretch")  # Displays saved results
            st.download_button("Download scenario results", data.to_csv(index=False).encode("utf-8"), filename, "text/csv", key=filename + "_download")  # Exports results
            if baseline:
                full = data.loc[data[optimal].abs() < 1e-8, axis]  # Finds full coverage scenarios
                if not full.empty:
                    st.success(f"Lowest tested {axis.lower()} achieving zero simulated shortfall: {full.min()}")  # Summarises threshold
            else:
                allocation_path = RESULTS_DIR / "minimum_coverage_station_allocation.csv"  # Locates allocation comparison
                if allocation_path.exists():
                    station_data = pd.read_csv(allocation_path)  # Loads station allocations
                    columns = [c for c in station_data.columns if c.startswith("Minimum ")]  # Identifies allocation scenarios
                    if "Station" in station_data and columns:
                        st.plotly_chart(px.bar(station_data, x="Station", y=columns, barmode="group", title="Station allocation by minimum coverage"), width="stretch")  # Compares allocations
                        st.download_button("Download station coverage allocations", station_data.to_csv(index=False).encode("utf-8"), allocation_path.name, "text/csv")  # Exports allocations
                st.info("A minimum of one ambulance per station ensures every station receives a unit in the simulation, with a small coverage trade-off. This does not establish real geographic access.")  # Explains fairness trade-off
    st.warning("These are saved reference experiments, not live recalculations. Use Allocation Optimisation to run a new scenario. No operational staffing or workload recommendation is implied.")  # Explains limitations

# Research findings page
elif page == "Research Findings":
    st.title("Research Findings and Limitations")  # Displays page title
    st.caption("Deep Learning-Based Emergency Ambulance Demand Forecasting and Deployment Optimisation in Dublin")  # Displays research title
    findings, indicators, limitations, conclusion = st.tabs(["Research Questions", "Final KPIs", "Limitations and Ethics", "Conclusion"])  # Organises findings
    with findings:
        st.markdown("""
### RQ1 — How accurately can neural network architectures forecast daily ambulance incident demand across Dublin station areas?
The original GRU achieved test MAE 3.2273 and RMSE 4.3782 incidents per station-day, improving MAE by 20.36% against the lag-1 baseline. Evaluation used rolling one-day-ahead predictions.

### RQ2 — Which of MLP, LSTM and GRU performs best under the selected evaluation criteria?
The original GRU had the lowest validation MAE (3.2941) and the lowest test errors among the original models. Its advantage over LSTM and the tuned MLP on validation was small; statistical significance was not established.

### RQ3 — To what extent can hyperparameter optimisation improve neural network forecasting performance?
Validation MAE improved by 28.57% for MLP and 0.72% for LSTM, while GRU tuning worsened MAE by 0.73%. The original GRU was retained. Tuned recurrent results are validation trial scores, not new test results.

### RQ4 — Can Genetic Algorithm and Simulated Annealing reduce hypothetical unmet demand compared with equal ambulance allocation?
For the reference scenario (50 ambulances, five incidents per ambulance, minimum zero), both reduced simulated shortfall from 63.8420 to 4.3086, a 93.25% reduction, matching the exact benchmark. Predicted coverage was 98.20%.

### RQ5 — How do GA and SA compare in terms of solution quality, consistency and computational effort?
Both reached the exact optimum in all ten tested seeds. Mean runtime was 1.1981 seconds for GA and 0.3735 seconds for SA, with 10,000 and 5,001 objective evaluations respectively. SA was faster under these tested configurations, not necessarily under equal computational budgets or other scenarios.
""")  # Displays research answers
    with indicators:
        st.subheader("Final project performance indicators")  # Displays KPI heading
        st.dataframe(kpis, hide_index=True, width="stretch")  # Displays saved KPI table
        st.download_button("Download final KPIs", kpis.to_csv(index=False).encode("utf-8"), "final_project_kpis.csv", "text/csv")  # Exports indicators
        image_path = RESULTS_DIR / "final_project_performance_summary.png"  # Locates summary figure
        if image_path.exists():
            st.image(str(image_path), width="stretch")  # Displays summary figure
    with limitations:
        st.markdown("""
### Data and forecasting limitations
- One year of recorded incidents across 14 station areas; zero counts may reflect reporting limitations.
- No weather, traffic, events or population covariates in the selected GRU.
- Overall test prediction bias was −0.6278 incidents per station-day; 12 of 14 stations were underpredicted.
- Only ten tuning trials per model; input features and training budgets differ. The test set was examined before tuning.
- No prediction intervals or independent external validation.

### Optimisation limitations
- Fleet size and daily capacity are hypothetical. Travel times, staffing, clinical urgency, handovers and cross-station dispatch are not modelled.
- Reference optimisation uses one forecast date. Equal allocation distributes its remainder alphabetically.
- Exact dynamic programming solves this simplified separable objective; metaheuristics are not necessary to establish the optimum.
- GA and SA have unequal evaluation budgets; measured runtime depends on hardware and configuration.

### Ethics and responsible use
- Use aggregated station-level counts and avoid identifying patients.
- Low-demand areas may be disadvantaged by an unconstrained allocation; minimum station coverage illustrates a fairness trade-off.
- Human oversight and validation with emergency service professionals are essential before any operational application.
- This dashboard is an academic prototype, not an emergency dispatch system.
""")  # Documents limitations and ethics
    with conclusion:
        st.markdown("""
### Conclusion
The project integrates historical demand analysis, neural network forecasting and prescriptive allocation optimisation. The original GRU was selected on validation performance. GA and SA matched the exact optimum in the reference simulation.

### Sensitivity findings
- At capacity five, 55 ambulances were sufficient for zero simulated shortfall in the reference forecast.
- With 50 ambulances, six incidents per ambulance was the lowest tested integer capacity achieving zero simulated shortfall.
- Requiring one ambulance at every station retained approximately 97.79% predicted coverage, compared with 98.20% without that constraint.

These findings describe mathematical scenarios, not verified improvements in ambulance response times or real service capacity.

### Future work
Use multiple years of data, external predictors, uncertainty-aware forecasting, multiple forecast dates, realistic operational constraints and matched computational budgets. Validate the system with domain experts before considering operational use.
""")  # Displays conclusion and future work
    st.warning("Academic research and simulation only. Do not use this system for real emergency deployment decisions.")  # Displays final disclaimer
