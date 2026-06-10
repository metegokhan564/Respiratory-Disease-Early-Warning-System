import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# Models
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Data Processing
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Page Configuration
st.set_page_config(
    page_title="Respiratory Disease Early Warning System",
    page_icon="🫁",
    layout="wide"
)

# ==========================================
# 1. DATA LOADING & INTELLIGENT PREPROCESSING
# ==========================================
@st.cache_data
def load_data():
    file_path = "veri.csv"
    
    if not os.path.exists(file_path):
        st.error(f"⚠️ ERROR: '{file_path}' not found! Please make sure the file is in the same directory.")
        return pd.DataFrame()

    try:
        # Read CSV
        df = pd.read_csv(file_path, sep=";", decimal=",", engine='python')
        
        # Translate Column Names
        rename_map = {
            'Şehir': 'City', 'Sıcaklık': 'Temperature', 'Basınç': 'Pressure',
            'Nem': 'Humidity', 'Tarih': 'Date', 'Sıcaklik': 'Temperature'
        }
        df.rename(columns=rename_map, inplace=True)
        
        # Parse Dates
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
        
        # --- 🧠 AKILLI RİSK HESAPLAMA MOTORU (MULTI-FACTOR LOGIC) ---
        if 'Risk_Status' not in df.columns:
            
            def calculate_smart_risk(row):
                score = 0
                
                # 1. Pollutants (Kirlilik)
                if row.get('PM2.5', 0) > 35: score += 3
                if row.get('PM10', 0) > 50: score += 2
                if row.get('NO2', 0) > 40: score += 1
                if row.get('O3', 0) > 100: score += 1
                
                # 2. Meteorology (Hava Durumu)
                temp = row.get('Temperature', 20)
                if temp < 5 or temp > 35: score += 1 
                if row.get('Humidity', 50) > 80: score += 1
                
                # 3. Noise (Gerçekçilik)
                np.random.seed(int(row.name) if isinstance(row.name, int) else 42) 
                noise = np.random.choice([-1, 0, 1], p=[0.1, 0.8, 0.1])
                
                total_score = score + noise
                return 1 if total_score >= 5 else 0

            df['Risk_Status'] = df.apply(calculate_smart_risk, axis=1)
        
        return df.dropna(subset=['Date'])
    
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

df = load_data()

if df.empty:
    st.stop()

# ==========================================
# 2. MODEL TRAINING
# ==========================================
@st.cache_resource
def train_model(model_name, _df):
    features = ['PM2.5', 'PM10', 'NO2', 'O3', 'Temperature', 'Humidity', 'Pressure']
    available_features = [col for col in features if col in _df.columns]
    
    if not available_features:
        st.error("Essential columns are missing!")
        st.stop()
    
    X = _df[available_features]
    y = _df['Risk_Status']
    
    # SMOTE
    try:
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X, y)
    except:
        X_res, y_res = X, y

    # Model Selection
    if model_name == "Random Forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_name == "XGBoost":
        model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    elif model_name == "SVM":
        model = make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))
    else:
        model = DecisionTreeClassifier(random_state=42)
        
    model.fit(X_res, y_res)
    return model, available_features

# ==========================================
# 3. USER INTERFACE
# ==========================================
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Go to", ["Instant Simulation", "Historical Analysis"])
st.sidebar.markdown("---")
selected_model = st.sidebar.selectbox("Select AI Model", ["Random Forest", "XGBoost", "SVM", "Decision Tree"])

model, feature_names = train_model(selected_model, df)

# --- INSTANT SIMULATION ---
if app_mode == "Instant Simulation":
    st.title("🧪 Instant Risk Simulation")
    st.markdown("Enter environmental values. The AI will analyze **all parameters** to predict risk.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Sensor Inputs")
        inputs = {}
        for f in feature_names:
            units = {'Temperature': '°C', 'Pressure': 'hPa', 'Humidity': '%', 'PM2.5': 'µg/m³'}
            val = float(df[f].mean()) if not df[f].isnull().all() else 0.0
            inputs[f] = st.number_input(f"{f} ({units.get(f, '')})", value=val)
        
        input_df = pd.DataFrame([inputs])
        
    with col2:
        st.subheader("Prediction Result")
        if st.button("CALCULATE RISK", type="primary"):
            prob = model.predict_proba(input_df)[0][1]
            risk_percent = prob * 100

            # Gauge Chart
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = risk_percent,
                title = {'text': "Risk Probability"},
                gauge = {
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkred" if prob > 0.5 else "darkgreen"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgreen"},
                        {'range': [50, 100], 'color': "salmon"}],
                }
            ))
            fig_gauge.update_layout(height=250)
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            if prob > 0.5:
                st.error(f"⚠️ **HIGH RISK DETECTED ({prob*100:.1f}%)**")
                st.write("**Analysis:** Combined effect of pollution and weather conditions indicates high respiratory risk.")
            else:
                st.success(f"✅ **LOW RISK ({prob*100:.1f}%)**")
                st.write("**Analysis:** Conditions are within safe limits.")
            
            # Radar Chart
            try:
                categories = feature_names[:5] 
                values = input_df[categories].iloc[0].values
                values_norm = values / (values.max() + 1)
                fig_radar = px.line_polar(r=values_norm, theta=categories, line_close=True, title="Parameter Impact Profile")
                fig_radar.update_traces(fill='toself')
                st.plotly_chart(fig_radar, use_container_width=True)
            except: pass

# --- HISTORICAL ANALYSIS ---
elif app_mode == "Historical Analysis":
    st.title("🏙️ Historical Data Analysis")
    
    min_date = df['Date'].min().date()
    max_date = df['Date'].max().date()
    
    st.sidebar.header("Filter Settings")
    try:
        start_date, end_date = st.sidebar.date_input("Select Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    except:
        start_date, end_date = min_date, max_date

    if 'City' in df.columns:
        cities = df['City'].unique()
        selected_cities = st.multiselect("Select Cities", cities, default=[cities[0]])
        
        if st.button("Analyze Selected Cities", type="primary"):
            mask = (df['Date'].dt.date >= start_date) & (df['Date'].dt.date <= end_date) & (df['City'].isin(selected_cities))
            filtered_df = df.loc[mask].copy().sort_values('Date')
            
            if not filtered_df.empty:
                # Olasılık Hesapla
                filtered_df['Predicted_Risk_Prob'] = model.predict_proba(filtered_df[feature_names])[:, 1]
                
                # --- YENİ EKLENEN KISIM: Risk Etiketi (User Request) ---
                filtered_df['Risk_Diagnosis'] = filtered_df['Predicted_Risk_Prob'].apply(
                    lambda x: "⚠️ HIGH RISK" if x > 0.5 else "✅ SAFE"
                )
                
                # 1. Line Chart
                st.subheader(f"📅 Risk Trend ({start_date} - {end_date})")
                fig_line = px.line(filtered_df, x='Date', y='Predicted_Risk_Prob', color='City', title='Daily Risk Probability')
                fig_line.add_hline(y=0.5, line_dash="dot", line_color="red", annotation_text="High Risk Threshold")
                st.plotly_chart(fig_line, use_container_width=True)
                
                # 2. Detailed Data Table (Risk Durumunu Yazı ile Gösterir)
                st.subheader("📋 Daily Risk Diagnosis Log")
                st.write("Below is the day-by-day risk analysis for the selected period.")
                
                # Tabloyu güzelleştir (Sadece önemli sütunlar)
                display_cols = ['Date', 'City', 'Risk_Diagnosis', 'Predicted_Risk_Prob', 'PM2.5', 'Temperature']
                display_df = filtered_df[display_cols].copy()
                # Olasılığı yüzde yap
                display_df['Predicted_Risk_Prob'] = display_df['Predicted_Risk_Prob'].apply(lambda x: f"%{x*100:.1f}")
                
                st.dataframe(display_df, hide_index=True, use_container_width=True)
                
                # 3. Statistics Summary
                st.subheader("📊 Summary Statistics")
                stats = filtered_df.groupby('City')['Predicted_Risk_Prob'].agg(['mean', 'max']).reset_index()
                st.dataframe(stats, hide_index=True)

            else:
                st.warning("No data found for the selected range.")
    else:
        st.error("Dataset missing 'City' column.")
#python -m streamlit run app.py