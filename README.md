# Industrial Predictive Maintenance Dashboard

This project is a complete Machine Learning and Streamlit application for **Predictive Maintenance** of industrial milling machine fleets. It trains models to predict equipment failures and diagnose failure modes based on real-time and historical sensor telemetry.

---

## 🛠️ Tech Stack & Libraries
- **Language**: Python 3.8+
- **Front-end / Dashboard**: Streamlit (with custom dark-glass CSS styling)
- **Machine Learning**: Scikit-Learn (Random Forest Classifiers)
- **Data Manipulation**: Pandas, Numpy
- **Data Visualization**: Plotly, Seaborn, Matplotlib
- **Serialization**: Joblib

---

## 📂 Project Structure
- `requirements.txt`: Project package dependencies.
- `generate_data.py`: Simulates 5,000 milling machine records using realistic physical failure rules.
- `train_model.py`: Preprocesses the simulated data and trains both a **binary classifier** (failure risk) and a **multi-class classifier** (failure diagnostics).
- `app.py`: Streamlit multi-page dashboard application.

---

## ⚙️ How to Setup and Run

### 1. Install Dependencies
Open your terminal in this directory and install the necessary libraries:
```bash
pip install -r requirements.txt
```

### 2. Generate Data and Train Models
Run the generation and training script. This creates the dataset and trains the ML models:
```bash
python generate_data.py
python train_model.py
```
*(Alternatively, you can click the "Train Models Now" button in the sidebar of the Streamlit dashboard on first load).*

### 3. Launch the Dashboard
Run the Streamlit application:
```bash
streamlit run app.py
```
The dashboard will open automatically in your default web browser (usually at `http://localhost:8501`).

---

## 📊 Telemetry and Failure Mechanics

The synthetic data replicates physical machinery features modeled after the popular UCI AI4I dataset:

1. **Air Temperature [K]**: Room ambient temperature.
2. **Process Temperature [K]**: Temperature generated during milling operations (coupled to ambient temperature + spindle heat).
3. **Rotational Speed [RPM]**: Motor speed, dynamically balanced with torque.
4. **Torque [Nm]**: Load resistance, inversely proportional to rotational speed.
5. **Tool Wear [min]**: Spindle tool wear runtime.

### Failure Modes Modeled:
- **Tool Wear Failure (TWF)**: High wear time (> 200 min) introduces progressive degradation.
- **Heat Dissipation Failure (HDF)**: Low speed coupled with poor cooling temperature differentials (difference < 8.6 K) triggers tool overheating.
- **Power Failure (PWF)**: The mechanical output power ($Torque \times Speed$) exceeds or drops below electrical motor design constraints (3.5 kW - 9.0 kW).
- **Overstrain Failure (OSF)**: Extreme mechanical forces ($Tool\ Wear \times Torque$) exceed material structural limits.
- **Random Failure (RNF)**: General equipment failures not explained by standard sensor telemetry.
