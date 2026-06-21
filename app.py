import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import joblib
import plotly.express as px
import plotly.graph_objects as go
import time

# Set page config
st.set_page_config(
    page_title="Industrial Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Glassmorphic / Dark Aesthetics
st.markdown("""
<style>
    /* Main body customization */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid #1e293b;
    }
    
    /* Header styling */
    .main-header {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    /* Custom Card container */
    .custom-card {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid #1e293b;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.4);
        backdrop-filter: blur(5px);
        -webkit-backdrop-filter: blur(5px);
        margin-bottom: 1rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .custom-card:hover {
        transform: translateY(-3px);
        border-color: #38bdf8;
    }
    
    /* KPI Metric Cards */
    .kpi-container {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 2rem;
    }
    
    .kpi-card {
        flex: 1;
        background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
        border: 1px solid #374151;
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    
    .kpi-card.normal { border-left: 5px solid #10b981; }
    .kpi-card.warning { border-left: 5px solid #f59e0b; }
    .kpi-card.critical { border-left: 5px solid #ef4444; }
    .kpi-card.info { border-left: 5px solid #3b82f6; }
    
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        margin: 5px 0;
        font-family: monospace;
    }
    
    .kpi-label {
        font-size: 0.85rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Alerts and status indicators */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    
    .status-normal { background-color: rgba(16, 185, 129, 0.2); color: #10b981; border: 1px solid #10b981; }
    .status-warning { background-color: rgba(245, 158, 11, 0.2); color: #f59e0b; border: 1px solid #f59e0b; }
    .status-critical { background-color: rgba(239, 68, 68, 0.2); color: #ef4444; border: 1px solid #ef4444; }
</style>
""", unsafe_allow_html=True)

# Helper functions to load models and data
@st.cache_resource
def load_ml_assets():
    models_dir = os.path.dirname(__file__)
    binary_path = os.path.join(models_dir, 'binary_model.joblib')
    multiclass_path = os.path.join(models_dir, 'multiclass_model.joblib')
    metrics_path = os.path.join(models_dir, 'model_metrics.json')
    data_path = os.path.join(models_dir, 'machine_data.csv')
    
    assets = {}
    if os.path.exists(binary_path) and os.path.exists(multiclass_path):
        assets['binary_model'] = joblib.load(binary_path)
        assets['multiclass_model'] = joblib.load(multiclass_path)
        assets['trained'] = True
    else:
        assets['trained'] = False
        
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            assets['metrics'] = json.load(f)
            
    if os.path.exists(data_path):
        assets['data'] = pd.read_csv(data_path)
        
    return assets

# Try to load models/data
assets = load_ml_assets()

# Sidebar Navigation
with st.sidebar:
    st.markdown("<h2 style='color: #38bdf8; font-weight: 800; font-family: sans-serif; text-align: center; margin-bottom: 20px;'>⚙️ MAINTAIN-AI</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    app_mode = st.radio(
        "Navigation",
        ["Fleet Health Monitor", "Diagnostics Simulator", "Model Analytics"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### System Specs")
    st.markdown("""
    - **Models**: Random Forest (Binary + Multiclass)
    - **Sensor Ingestion**: Simulated
    - **API Status**: <span style="color: #10b981; font-weight:bold;">● ONLINE</span>
    """, unsafe_allow_html=True)
    
    if assets['trained']:
        st.success("ML Models Loaded Successfully")
    else:
        st.warning("ML Models Not Found! Please run the training script first.")
        if st.button("Train Models Now"):
            with st.spinner("Generating data and training model..."):
                try:
                    # Run scripts programmatically
                    import generate_data
                    import train_model
                    generate_data.generate_predictive_maintenance_data()
                    train_model.train_maintenance_models()
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Error training: {e}")

# Check if data and models exist
if not assets['trained'] or 'data' not in assets:
    st.title("⚙️ Predictive Maintenance Dashboard")
    st.info("Welcome! It looks like you haven't generated data or trained the models yet. You can click the 'Train Models Now' button in the sidebar or run `python train_model.py` in your terminal to initialize.")
    st.stop()

df = assets['data']

# ==============================================================================
# PAGE 1: FLEET HEALTH MONITOR
# ==============================================================================
if app_mode == "Fleet Health Monitor":
    st.markdown("<h1 class='main-header'>⚙️ Fleet Health Overview</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8; font-size:1.1rem; margin-top:-10px; margin-bottom:30px;'>Real-time operational status and risk distribution of the active equipment fleet.</p>", unsafe_allow_html=True)
    
    # Calculate fleet stats
    total_machines = len(df)
    total_failures = df['Machine_Failure'].sum()
    failure_rate = (total_failures / total_machines) * 100
    
    # Assign risk classes for mock real-time display
    # Predict failure probability for all machines to find "at-risk" ones
    X_all = df[['Type', 'Air_Temperature_K', 'Process_Temperature_K', 'Rotational_Speed_RPM', 'Torque_Nm', 'Tool_Wear_Min']]
    probs = assets['binary_model'].predict_proba(X_all)[:, 1]
    
    critical_count = np.sum(probs >= 0.6)
    warning_count = np.sum((probs >= 0.2) & (probs < 0.6))
    healthy_count = total_machines - critical_count - warning_count
    
    # Render KPI Cards in HTML
    kpis_html = f"""
    <div class="kpi-container">
        <div class="kpi-card info">
            <div class="kpi-label">Active Fleet Size</div>
            <div class="kpi-value" style="color: #38bdf8;">{total_machines} Units</div>
        </div>
        <div class="kpi-card normal">
            <div class="kpi-label">Healthy Units</div>
            <div class="kpi-value" style="color: #10b981;">{healthy_count}</div>
        </div>
        <div class="kpi-card warning">
            <div class="kpi-label">Warning Status (Caution)</div>
            <div class="kpi-value" style="color: #f59e0b;">{warning_count}</div>
        </div>
        <div class="kpi-card critical">
            <div class="kpi-label">Critical Status (At Risk)</div>
            <div class="kpi-value" style="color: #ef4444;">{critical_count}</div>
        </div>
        <div class="kpi-card critical">
            <div class="kpi-label">Historic Failure Rate</div>
            <div class="kpi-value" style="color: #f43f5e;">{failure_rate:.2f}%</div>
        </div>
    </div>
    """
    st.markdown(kpis_html, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.subheader("📊 Operational Map: Torque vs. Rotational Speed")
        st.write("This scatter plot displays the operating conditions of all machines. Notice that failures (red) cluster outside normal design boundaries.")
        
        # Take a subset of 1000 points to make the plot load extremely fast and look clean
        plot_df = df.copy()
        plot_df['Risk Probability'] = probs
        plot_df['Status'] = 'Normal'
        plot_df.loc[plot_df['Risk Probability'] >= 0.2, 'Status'] = 'Warning'
        plot_df.loc[plot_df['Risk Probability'] >= 0.6, 'Status'] = 'Critical'
        
        plot_subset = plot_df.sample(min(1200, len(plot_df)), random_state=42)
        
        fig = px.scatter(
            plot_subset, 
            x="Rotational_Speed_RPM", 
            y="Torque_Nm",
            color="Status",
            color_discrete_map={'Normal': '#10b981', 'Warning': '#f59e0b', 'Critical': '#ef4444'},
            hover_data=['UDI', 'Type', 'Tool_Wear_Min', 'Risk Probability'],
            template="plotly_dark",
            opacity=0.7,
            labels={"Rotational_Speed_RPM": "Rotational Speed (RPM)", "Torque_Nm": "Torque (Nm)"}
        )
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=True, gridcolor='#1e293b'),
            yaxis=dict(showgrid=True, gridcolor='#1e293b'),
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.subheader("🔔 Critical Fleet Alerts")
        
        # Identify top critical machines
        critical_df = plot_df[plot_df['Risk Probability'] >= 0.6].sort_values(by='Risk Probability', ascending=False).head(5)
        
        if len(critical_df) > 0:
            for idx, row in critical_df.iterrows():
                # Diagnostics prediction
                feature_row = pd.DataFrame([row[['Type', 'Air_Temperature_K', 'Process_Temperature_K', 'Rotational_Speed_RPM', 'Torque_Nm', 'Tool_Wear_Min']]])
                fail_mode = assets['multiclass_model'].predict(feature_row)[0]
                if fail_mode == 'No Failure':
                    fail_mode = 'Suspected Mechanical Anomaly'
                
                st.markdown(f"""
                <div style="background-color: rgba(239, 68, 68, 0.1); border-left: 4px solid #ef4444; padding: 10px; border-radius: 4px; margin-bottom: 12px;">
                    <div style="display: flex; justify-content: space-between; font-weight: bold; color: #ef4444;">
                        <span>Unit ID: {row['Product_ID']} (UDI: {row['UDI']})</span>
                        <span>{row['Risk Probability']*100:.1f}% Risk</span>
                    </div>
                    <div style="font-size: 0.85rem; margin-top: 5px;">
                        <strong>Failure Diagnostic:</strong> {fail_mode}<br>
                        <strong>Tool Wear:</strong> {row['Tool_Wear_Min']} min | <strong>Torque:</strong> {row['Torque_Nm']} Nm
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("No critical alerts! All machines operating within acceptable margins.")
        st.markdown("</div>", unsafe_allow_html=True)

    # Real-Time Telemetry Simulation Stream
    st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
    st.subheader("⚡ Live Sensor Telemetry Simulator")
    st.write("Simulate real-time sensor streams from a running machine tool to monitor live failure risk predictions.")
    
    sel_cols = st.columns([1, 2, 2])
    with sel_cols[0]:
        machine_idx = st.selectbox("Select Target Unit to Monitor", options=df['Product_ID'].head(20).tolist())
        unit_data = df[df['Product_ID'] == machine_idx].iloc[0]
        
    start_sim = st.button("Start Live Telemetry Stream")
    
    if start_sim:
        chart_placeholder = st.empty()
        risk_placeholder = st.empty()
        
        # Set up variables for streaming
        t_w = unit_data['Tool_Wear_Min']
        base_torque = unit_data['Torque_Nm']
        base_speed = unit_data['Rotational_Speed_RPM']
        base_air = unit_data['Air_Temperature_K']
        base_proc = unit_data['Process_Temperature_K']
        m_type = unit_data['Type']
        
        torque_history = []
        speed_history = []
        prob_history = []
        timestamps = []
        
        # Run simulation for 15 steps
        for step in range(1, 16):
            # Add some dynamic operational noise
            curr_torque = base_torque + np.random.normal(0, 3)
            curr_speed = (60000.0 / curr_torque) + np.random.normal(0, 15)
            # simulate wear growing
            curr_tool_wear = t_w + (step * 2) 
            curr_air = base_air + np.random.normal(0, 0.2)
            curr_proc = base_proc + np.random.normal(0, 0.1)
            
            # Predict risk
            input_df = pd.DataFrame([{
                'Type': m_type,
                'Air_Temperature_K': curr_air,
                'Process_Temperature_K': curr_proc,
                'Rotational_Speed_RPM': int(curr_speed),
                'Torque_Nm': round(curr_torque, 2),
                'Tool_Wear_Min': int(curr_tool_wear)
            }])
            
            p_fail = assets['binary_model'].predict_proba(input_df)[0][1]
            
            torque_history.append(curr_torque)
            speed_history.append(curr_speed)
            prob_history.append(p_fail)
            timestamps.append(step)
            
            # Render charts dynamically
            fig_stream = go.Figure()
            # Torque
            fig_stream.add_trace(go.Scatter(x=timestamps, y=torque_history, name="Torque (Nm)", line=dict(color='#38bdf8', width=2)))
            # Speed / 100 to normalize y axis
            fig_stream.add_trace(go.Scatter(x=timestamps, y=[s/50 for s in speed_history], name="Speed (RPM / 50)", line=dict(color='#818cf8', width=2, dash='dash')))
            
            fig_stream.update_layout(
                title=f"Live Telemetry Sensors - {machine_idx}",
                xaxis_title="Time Epoch",
                yaxis_title="Sensor Scales",
                template="plotly_dark",
                height=300,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            
            chart_placeholder.plotly_chart(fig_stream, use_container_width=True)
            
            # Status Badge
            if p_fail < 0.2:
                status_html = f"<span class='status-badge status-normal'>Normal (Risk: {p_fail*100:.1f}%)</span>"
            elif p_fail < 0.6:
                status_html = f"<span class='status-badge status-warning'>Caution (Risk: {p_fail*100:.1f}%)</span>"
            else:
                status_html = f"<span class='status-badge status-critical'>CRITICAL FAIL RISK (Risk: {p_fail*100:.1f}%)</span>"
                
            risk_placeholder.markdown(f"""
            <div style="background-color: #1e293b; padding: 15px; border-radius: 8px; margin-top: 10px; display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <strong>Monitoring Target:</strong> {machine_idx} | 
                    <strong>Tool Wear:</strong> {int(curr_tool_wear)} min | 
                    <strong>Torque:</strong> {curr_torque:.2f} Nm | 
                    <strong>Speed:</strong> {int(curr_speed)} RPM
                </div>
                <div>
                    {status_html}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            time.sleep(0.3)
            
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# PAGE 2: DIAGNOSTICS SIMULATOR
# ==============================================================================
elif app_mode == "Diagnostics Simulator":
    st.markdown("<h1 class='main-header'>⚙️ Machine Diagnostics Simulator</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8; font-size:1.1rem; margin-top:-10px; margin-bottom:30px;'>Input manual machine settings and sensor metrics to calculate real-time failure risks and diagnosis.</p>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.subheader("🔧 Machine Configuration & Sensors")
        
        # User input parameters
        m_type = st.selectbox("Machine Grade (Type)", options=['L', 'M', 'H'], index=0, 
                              help="L: Standard/Low Grade, M: Medium Grade, H: Premium/High Grade")
        
        # Air temp
        air_temp_c = st.slider("Ambient Air Temperature (°C)", min_value=15.0, max_value=40.0, value=25.0, step=0.5,
                              help="Average ambient room temperature surrounding the machine.")
        # convert to Kelvin
        air_temp_k = air_temp_c + 273.15
        
        # Process temp
        process_temp_c = st.slider("Process Tool Temperature (°C)", min_value=20.0, max_value=50.0, value=35.0, step=0.5,
                                  help="Current operating temperature of the cutter/spindle process.")
        process_temp_k = process_temp_c + 273.15
        
        # Rotational speed
        rot_speed = st.slider("Rotational Speed (RPM)", min_value=1000, max_value=3000, value=1500, step=50,
                              help="Spindle rotational speed in revolutions per minute.")
        
        # Torque
        torque = st.slider("Spindle Torque (Nm)", min_value=10.0, max_value=90.0, value=40.0, step=1.0,
                           help="Torsional load applied to the machine spindle.")
        
        # Tool wear
        tool_wear = st.slider("Tool Wear Duration (Minutes)", min_value=0, max_value=260, value=80, step=5,
                              help="Accumulated runtime of the current tool head since its last service.")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("<div class='custom-card' style='height: 100%;'>", unsafe_allow_html=True)
        st.subheader("🔮 Predictive Diagnostics Analysis")
        
        # Format input for prediction
        input_data = pd.DataFrame([{
            'Type': m_type,
            'Air_Temperature_K': air_temp_k,
            'Process_Temperature_K': process_temp_k,
            'Rotational_Speed_RPM': rot_speed,
            'Torque_Nm': torque,
            'Tool_Wear_Min': tool_wear
        }])
        
        # Predict failure probability
        p_failure = assets['binary_model'].predict_proba(input_data)[0][1]
        
        # Render beautiful failure gauge
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = p_failure * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Failure Probability Risk (%)", 'font': {'size': 18, 'color': '#94a3b8'}},
            number = {'font': {'size': 44, 'color': '#ffffff', 'family': 'monospace'}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#94a3b8"},
                'bar': {'color': "#6366f1"},
                'bgcolor': "rgba(30, 41, 59, 0.5)",
                'borderwidth': 2,
                'bordercolor': "#1e293b",
                'steps': [
                    {'range': [0, 20], 'color': 'rgba(16, 185, 129, 0.2)'},
                    {'range': [20, 60], 'color': 'rgba(245, 158, 11, 0.2)'},
                    {'range': [60, 100], 'color': 'rgba(239, 68, 68, 0.2)'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 60
                }
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=250,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        # Classification threshold check
        is_failing = p_failure >= 0.5
        
        if p_failure < 0.2:
            st.markdown("""
            <div style="background-color: rgba(16, 185, 129, 0.1); border: 1px solid #10b981; border-radius: 8px; padding: 15px; text-align: center; margin-bottom: 20px;">
                <h4 style="color: #10b981; margin:0;">🟢 SYSTEM STABLE</h4>
                <p style="margin: 5px 0 0 0; font-size:0.9rem; color:#d1d5db;">All operational characteristics are within safe safety limits. Continue standard operating schedule.</p>
            </div>
            """, unsafe_allow_html=True)
        elif p_failure < 0.6:
            st.markdown("""
            <div style="background-color: rgba(245, 158, 11, 0.1); border: 1px solid #f59e0b; border-radius: 8px; padding: 15px; text-align: center; margin-bottom: 20px;">
                <h4 style="color: #f59e0b; margin:0;">🟡 WARNING: ELEVATED FAILURE RISK</h4>
                <p style="margin: 5px 0 0 0; font-size:0.9rem; color:#d1d5db;">Borderline wear or thermal conditions detected. Watch telemetry values carefully.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background-color: rgba(239, 68, 68, 0.1); border: 1px solid #ef4444; border-radius: 8px; padding: 15px; text-align: center; margin-bottom: 20px;">
                <h4 style="color: #ef4444; margin:0;">🔴 CRITICAL ALERT: DEGRADED HEALTH</h4>
                <p style="margin: 5px 0 0 0; font-size:0.9rem; color:#d1d5db;">High probability of machine degradation. Preventative maintenance is strongly recommended.</p>
            </div>
            """, unsafe_allow_html=True)
            
        # Diagnose Failure Mode using the Multiclass classifier
        diag_mode = assets['multiclass_model'].predict(input_data)[0]
        
        # In case the probability is high, display diagnostics
        if p_failure >= 0.2:
            st.markdown("### Failure Diagnosis & Troubleshooting")
            st.write(f"**Primary Diagnosis:** `{diag_mode}`")
            
            # Smart Recommendations
            recs = {
                'Tool Wear Failure': [
                    "🛑 **Emergency Stop**: Schedule spindle tool change immediately.",
                    "🔧 **Action Item**: Inspect workpiece finish for dimension inaccuracies caused by dull cutting edges.",
                    "📈 **Scheduling**: Reset tool wear run-time counter after installing new cutter insert."
                ],
                'Heat Dissipation Failure': [
                    "💨 **Ventilation Inspection**: Check cooling fluid/lubricant pressure and delivery nozzles.",
                    "❄️ **Action Item**: Verify heat exchanger airflow and clear any aluminum/steel chip buildup.",
                    "⏳ **Mitigation**: Temporarily reduce rotation speed below 1300 RPM to slow thermal buildup."
                ],
                'Power Failure': [
                    "🔌 **Power Load Correction**: The current mechanical load (Speed × Torque) crosses motor limit.",
                    "⚙️ **Action Item**: Check for gear binding, high friction, or bearing wear inside drive unit.",
                    "📉 **Mitigation**: Adjust feeds or reduce torque to balance motor power demand within 3.5 kW - 8.5 kW."
                ],
                'Overstrain Failure': [
                    "⚠️ **Structural Stress Warning**: Torque applied is exceeding threshold for current tool state.",
                    "🛠️ **Action Item**: Decrease cutting depth or feed rate to reduce cutting force (Torque).",
                    "⏳ **Mitigation**: Replace tool piece if wear is over 150 minutes to avoid tool breakage."
                ],
                'Random Failure': [
                    "🔍 **General Inspection**: Check sensors calibration, wiring connections, and structural mounts.",
                    "⚡ **Action Item**: Perform an electronics diagnostic check for electromagnetic interference."
                ],
                'No Failure': [
                    "✅ **Diagnosis**: Minor anomaly. Machine is projected to remain operational.",
                    "📋 **Action Item**: Run self-calibration routine during next shifts' scheduled break."
                ]
            }
            
            for rec in recs.get(diag_mode, ["Perform standard system checkout."]):
                st.write(rec)
        st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# PAGE 3: MODEL ANALYTICS
# ==============================================================================
elif app_mode == "Model Analytics":
    st.markdown("<h1 class='main-header'>⚙️ Machine Learning Model Performance</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8; font-size:1.1rem; margin-top:-10px; margin-bottom:30px;'>Analytics and feature metrics behind the predictive maintenance models.</p>", unsafe_allow_html=True)
    
    metrics = assets.get('metrics', None)
    
    if metrics:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
            st.subheader("🎯 Model Performance Metrics")
            
            # Simple metric stats
            bin_metrics = metrics['binary_metrics']
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Binary Accuracy", f"{bin_metrics['accuracy']*100:.2f}%")
            m2.metric("Binary F1-Score", f"{bin_metrics['f1_score']*100:.2f}%")
            m3.metric("Binary ROC-AUC", f"{bin_metrics['roc_auc']*100:.2f}%")
            
            st.markdown("---")
            st.write("##### Binary Model Confusion Matrix")
            cm = np.array(bin_metrics['confusion_matrix'])
            
            fig_cm = px.imshow(
                cm, 
                text_auto=True,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Predicted Safe', 'Predicted Failure'],
                y=['Actual Safe', 'Actual Failure'],
                color_continuous_scale="Viridis",
                template="plotly_dark"
            )
            fig_cm.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                coloraxis_showscale=False,
                height=250,
                margin=dict(l=10, r=10, t=10, b=10)
            )
            st.plotly_chart(fig_cm, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col2:
            st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
            st.subheader("🔥 Feature Importances")
            st.write("This shows which sensor metrics the Random Forest models find most important when detecting equipment breakdown.")
            
            feat_imp = metrics['feature_importances']
            
            # Map clean names for feature display
            clean_names = {
                'Tool_Wear_Min': 'Tool Wear (min)',
                'Torque_Nm': 'Torque (Nm)',
                'Rotational_Speed_RPM': 'Rotational Speed (RPM)',
                'Process_Temperature_K': 'Process Temp (K)',
                'Air_Temperature_K': 'Air Temp (K)',
                'Type_M': 'Type: Medium Grade',
                'Type_H': 'Type: High Grade'
            }
            
            imp_df = pd.DataFrame({
                'Feature': [clean_names.get(k, k) for k in feat_imp.keys()],
                'Importance': list(feat_imp.values())
            }).sort_values(by='Importance', ascending=True)
            
            fig_imp = px.bar(
                imp_df, 
                x="Importance", 
                y="Feature", 
                orientation='h',
                color="Importance",
                color_continuous_scale="Plasma",
                template="plotly_dark"
            )
            fig_imp.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                coloraxis_showscale=False,
                height=320,
                margin=dict(l=10, r=10, t=10, b=10)
            )
            st.plotly_chart(fig_imp, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Class Distribution section
        st.markdown("<div class='custom-card'>", unsafe_allow_html=True)
        st.subheader("📈 Diagnostic Classification Breakdown")
        
        multiclass_report = metrics['multiclass_metrics']['report']
        
        # Get metrics for each class (excluding avg/total rows)
        classes = [c for c in multiclass_report.keys() if c not in ['accuracy', 'macro avg', 'weighted avg']]
        f1_scores = [multiclass_report[c]['f1-score'] for c in classes]
        precision_scores = [multiclass_report[c]['precision'] for c in classes]
        recall_scores = [multiclass_report[c]['recall'] for c in classes]
        
        score_df = pd.DataFrame({
            'Failure Mode': classes,
            'Precision': precision_scores,
            'Recall': recall_scores,
            'F1-Score': f1_scores
        })
        
        fig_multi = px.bar(
            score_df,
            x='Failure Mode',
            y=['Precision', 'Recall', 'F1-Score'],
            barmode='group',
            color_discrete_sequence=['#38bdf8', '#818cf8', '#ec4899'],
            template="plotly_dark"
        )
        fig_multi.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            yaxis_title="Metric Score",
            height=300,
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig_multi, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    else:
        st.info("No detailed model metrics found. Generate and train the models to view performance evaluations.")
