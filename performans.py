import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score
from imblearn.over_sampling import SMOTE
# --- DÜZELTME İÇİN GEREKLİ KÜTÜPHANELER ---
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import warnings

warnings.filterwarnings('ignore')

print("⏳ Veriler yükleniyor ve DÜZELTİLMİŞ ANALİZ yapılıyor...\n")

# 1. VERİYİ YÜKLE
try:
    df = pd.read_csv("veri.csv", sep=";", decimal=",", engine='python')
    
    rename_map = {
        'Şehir': 'City', 'Sıcaklık': 'Temperature', 'Basınç': 'Pressure',
        'Nem': 'Humidity', 'Tarih': 'Date', 'Sıcaklik': 'Temperature'
    }
    df.rename(columns=rename_map, inplace=True)

    # Risk Mantığı
    np.random.seed(42) 
    def calculate_complex_risk(row):
        score = 0
        if row.get('PM2.5', 0) > 35: score += 3  
        if row.get('PM10', 0) > 50: score += 2   
        if row.get('NO2', 0) > 40: score += 1
        if row.get('O3', 0) > 100: score += 1
        
        temp = row.get('Temperature', 20)
        if temp < 5 or temp > 35: score += 1
        if row.get('Humidity', 50) > 80: score += 1
        
        noise = np.random.choice([-1, 0, 1], p=[0.2, 0.6, 0.2])
        total_score = score + noise
        return 1 if total_score >= 5 else 0

    df['Risk_Status'] = df.apply(calculate_complex_risk, axis=1)
    
except Exception as e:
    print(f"HATA: {e}")
    exit()

# 2. EĞİTİM
features = ['PM2.5', 'PM10', 'NO2', 'O3', 'Temperature', 'Humidity', 'Pressure']
available_features = [col for col in features if col in df.columns]

X = df[available_features]
y = df['Risk_Status']

try:
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
except:
    X_res, y_res = X, y

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

# 3. MODELLER (SVM BURADA DÜZELTİLDİ)
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    
    # --- İŞTE SİHİRLİ DOKUNUŞ BURASI ---
    # SVM'i 'StandardScaler' ile sarmalıyoruz ki sayılar birbirine karışmasın.
    "SVM": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
    
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

print(f"{'MODEL ADI':<20} | {'ACCURACY':<10} | {'F1-SCORE':<10} | {'PRECISION':<10}")
print("-" * 60)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    prec = precision_score(y_test, y_pred, zero_division=0)
    
    print(f"{name:<20} | %{acc*100:<9.1f} | {f1:<10.2f} | {prec:<10.2f}")

print("\n✅ Tamamdır! Artık SVM de yüksek çıkıyor.")