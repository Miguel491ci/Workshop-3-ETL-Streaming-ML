# ============================================================
# 📥 KAFKA CONSUMER - Streaming Final (usa datos listos del Producer)
# Recibe dataset limpio y escalado, predice y guarda en MySQL
# ============================================================

from kafka import KafkaConsumer
import json
import pickle
import pandas as pd
import mysql.connector
import numpy as np

# ============================================================
# 🔧 1. Configuración MySQL
# ============================================================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'happiness_streaming'
}

# ============================================================
# 🤖 2. Cargar modelo y scaler
# ============================================================
with open('happiness_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

print("✅ Modelo y scaler cargados correctamente.")

# ============================================================
# 💾 3. Conexión a MySQL
# ============================================================
conn = mysql.connector.connect(**DB_CONFIG)
cursor = conn.cursor()

# ============================================================
# 📡 4. Configurar Kafka Consumer
# ============================================================
consumer = KafkaConsumer(
    'happiness_stream',
    bootstrap_servers=['localhost:9092'],
    group_id='happiness_consumer_group',
    value_deserializer=lambda x: json.loads(x.decode('utf-8')),
    auto_offset_reset='earliest',
    enable_auto_commit=True
)

print("\n📡 Esperando mensajes del topic 'happiness_stream'...\n")

# ============================================================
# 🚀 5. Procesar mensajes
# ============================================================
for message in consumer:
    record = message.value
    print(f"📥 Recibido registro de {record.get('Country', 'N/A')} ({record.get('Set')})")

    df_record = pd.DataFrame([record])

    # 🔹 Separar las columnas que usaremos para predicción
    feature_cols = [
        c for c in df_record.columns
        if c not in ['Country', 'Year', 'Region', 'Score', 'Set', 'Prediction']
    ]

    X_input = df_record[feature_cols]

    # 🔹 Asegurar mismo orden que en entrenamiento
    X_input = X_input.reindex(columns=scaler.feature_names_in_, fill_value=0)

    # 🔹 Predicción (sin reescalar, ya viene escalado)
    y_pred = float(model.predict(X_input)[0])
    y_actual = float(df_record['Score'].values[0])
    error_abs = abs(y_pred - y_actual)

    # =====================================================
    # 💾 Guardar en MySQL
    # =====================================================
    cursor.execute('''
        INSERT INTO predictions
        (country, region, year, set_type, gdp_per_capita, social_support,
        healthy_life_expectancy, freedom, generosity, perceptions_of_corruption,
        predicted_score, actual_score, error_abs)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    ''', (
        df_record['Country'].values[0],
        df_record.get('Region', ['N/A'])[0],
        int(df_record['Year'].values[0]),
        df_record['Set'].values[0],
        float(df_record['GDP per capita'].values[0]),
        float(df_record['Social support'].values[0]),
        float(df_record['Healthy life expectancy'].values[0]),
        float(df_record['Freedom'].values[0]),
        float(df_record['Generosity'].values[0]),
        float(df_record['Perceptions of corruption'].values[0]),
        y_pred,
        y_actual,
        error_abs
    ))

    conn.commit()
    print(f"✅ Guardado en BD: {record['Country']} | Pred={y_pred:.3f} | Real={y_actual:.3f} | Error={error_abs:.3f}\n")

