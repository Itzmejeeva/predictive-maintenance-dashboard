import pandas as pd
import numpy as np
import os

def generate_predictive_maintenance_data(n_samples=5000, random_seed=42):
    np.random.seed(random_seed)
    
    print(f"Generating {n_samples} samples of synthetic machine sensor data...")
    
    # 1. Generate basic identifiers
    udi = np.arange(1, n_samples + 1)
    
    # Machine types: L (Low/Standard - 60%), M (Medium - 30%), H (High - 10%)
    types = np.random.choice(['L', 'M', 'H'], size=n_samples, p=[0.6, 0.3, 0.1])
    
    # Product ID: Type + padded serial number
    product_ids = [f"{t}{10000 + i}" for i, t in enumerate(types)]
    
    # 2. Generate ambient parameters (Air Temperature)
    # Seasonal variation around 298 K (25 C) to 303 K (30 C)
    air_temp = np.random.normal(300.0, 2.0, size=n_samples)
    
    # Process temperature is thermally coupled to air temperature, but generally 10 K higher
    # with some thermal inertia/process variation
    process_temp = air_temp + 10.0 + np.random.normal(0.0, 1.0, size=n_samples)
    
    # 3. Generate mechanical parameters (Torque and Rotational Speed)
    # For electrical motors, torque and rotational speed are inversely related (constant power)
    # Let's generate Torque first (normally distributed around 40 Nm, std 10, bounded [10, 80])
    torque = np.random.normal(40.0, 10.0, size=n_samples)
    torque = np.clip(torque, 10.0, 80.0)
    
    # Rotational speed (RPM) is inversely proportional to torque, plus random mechanical noise
    # Standard motor power profile: RPM = 60000 / Torque + noise
    rotational_speed = (60000.0 / torque) + np.random.normal(0.0, 50.0, size=n_samples)
    rotational_speed = np.clip(rotational_speed, 1000.0, 2800.0)
    
    # 4. Generate tool wear (in minutes)
    # Tool wear accumulates linearly during operation, let's distribute it uniformly
    tool_wear = np.random.uniform(0.0, 250.0, size=n_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        'UDI': udi,
        'Product_ID': product_ids,
        'Type': types,
        'Air_Temperature_K': np.round(air_temp, 2),
        'Process_Temperature_K': np.round(process_temp, 2),
        'Rotational_Speed_RPM': np.round(rotational_speed, 0).astype(int),
        'Torque_Nm': np.round(torque, 2),
        'Tool_Wear_Min': np.round(tool_wear, 0).astype(int)
    })
    
    # 5. Determine failures based on physical rules
    # Initialize failure columns
    df['Machine_Failure'] = 0
    df['Failure_Type'] = 'No Failure'
    
    for idx, row in df.iterrows():
        # Check Tool Wear Failure (TWF)
        # Tool wear becomes critical after 200 mins and increases failure risk rapidly
        if row['Tool_Wear_Min'] > 200:
            tw_fail_prob = (row['Tool_Wear_Min'] - 200) / 50.0  # Linear rise from 0 to 1
            if np.random.random() < tw_fail_prob:
                df.at[idx, 'Machine_Failure'] = 1
                df.at[idx, 'Failure_Type'] = 'Tool Wear Failure'
                continue
        
        # Check Heat Dissipation Failure (HDF)
        # Failure occurs if the temperature difference is below 8.6 K and speed is low (< 1380 RPM)
        temp_diff = row['Process_Temperature_K'] - row['Air_Temperature_K']
        if temp_diff < 8.6 and row['Rotational_Speed_RPM'] < 1380:
            df.at[idx, 'Machine_Failure'] = 1
            df.at[idx, 'Failure_Type'] = 'Heat Dissipation Failure'
            continue
            
        # Check Power Failure (PWF)
        # Power = Torque * Speed * (2 * pi / 60). In simpler terms, Torque * Speed.
        # If Power is under 3500 W or over 9000 W, it fails.
        # (Using Torque [Nm] * Speed [RPM] / 9.5488 to get Watts)
        power_watts = (row['Torque_Nm'] * row['Rotational_Speed_RPM']) / 9.5488
        if power_watts < 3000 or power_watts > 9000:
            df.at[idx, 'Machine_Failure'] = 1
            df.at[idx, 'Failure_Type'] = 'Power Failure'
            continue
            
        # Check Overstrain Failure (OSF)
        # Occurs when the product of tool wear and torque exceeds a threshold.
        # The threshold depends on the machine quality type:
        # L: 11,000 min-Nm, M: 12,000 min-Nm, H: 13,000 min-Nm
        overstrain_factor = row['Tool_Wear_Min'] * row['Torque_Nm']
        threshold = 11000 if row['Type'] == 'L' else (12000 if row['Type'] == 'M' else 13000)
        if overstrain_factor > threshold:
            df.at[idx, 'Machine_Failure'] = 1
            df.at[idx, 'Failure_Type'] = 'Overstrain Failure'
            continue
            
        # Check Random Failure (RNF)
        # Standard equipment breakdown not captured by sensor metrics (0.1% chance)
        if np.random.random() < 0.001:
            df.at[idx, 'Machine_Failure'] = 1
            df.at[idx, 'Failure_Type'] = 'Random Failure'
            continue
            
    # Print summary statistics
    total_failures = df['Machine_Failure'].sum()
    failure_pct = (total_failures / n_samples) * 100
    print(f"Generated {n_samples} machine records.")
    print(f"Total failures: {total_failures} ({failure_pct:.2f}%)")
    print("Failures by type:")
    print(df['Failure_Type'].value_counts())
    
    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), 'machine_data.csv')
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")
    
if __name__ == "__main__":
    generate_predictive_maintenance_data()
