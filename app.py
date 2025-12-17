from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error
import os

app = Flask(__name__)
CORS(app)

# Variable global para el MAE
mae_valor = 0

# --- CARGAR COMPONENTES Y CALCULAR MÉTRICAS ---
try:
    print("⏳ Cargando modelo y calculando métricas...")
    model = joblib.load('model.pkl')
    model_columns = joblib.load('columnas.pkl')
    
    # Encoders
    enc_gender = joblib.load('encoder_gender.pkl')
    enc_course = joblib.load('encoder_course.pkl')
    enc_internet = joblib.load('encoder_internet.pkl')
    enc_sleep = joblib.load('encoder_sleep.pkl')
    enc_study = joblib.load('encoder_study.pkl')
    enc_facil = joblib.load('encoder_facil.pkl')
    enc_exam = joblib.load('encoder_exam.pkl')

    # Calcular MAE usando el dataset original
    df = pd.read_csv('Exam_Score_Prediction.csv')
    df_proc = df.copy()
    
    # Preprocesamiento rápido para el cálculo del MAE
    df_proc['gender'] = enc_gender.transform(df[['gender']])
    df_proc['course'] = enc_course.transform(df[['course']])
    df_proc['internet_access'] = enc_internet.transform(df[['internet_access']])
    df_proc['sleep_quality'] = enc_sleep.transform(df[['sleep_quality']])
    df_proc['study_method'] = enc_study.transform(df[['study_method']])
    df_proc['facility_rating'] = enc_facil.transform(df[['facility_rating']])
    df_proc['exam_difficulty'] = enc_exam.transform(df[['exam_difficulty']])
    
    X_test = df_proc[model_columns]
    y_true = df['exam_score']
    y_pred = model.predict(X_test)
    
    mae_valor = round(mean_absolute_error(y_true, y_pred), 4)
    print(f"✅ Modelo listo. MAE calculado: {mae_valor}")

except Exception as e:
    print(f"❌ Error al iniciar: {e}")

@app.route('/predict_score', methods=['POST'])
def predict_score():
    try:
        datos = request.json
        input_df = pd.DataFrame([datos])

        # Transformaciones
        input_df['gender'] = enc_gender.transform(input_df[['gender']])
        input_df['course'] = enc_course.transform(input_df[['course']])
        input_df['internet_access'] = enc_internet.transform(input_df[['internet_access']])
        input_df['sleep_quality'] = enc_sleep.transform(input_df[['sleep_quality']])
        input_df['study_method'] = enc_study.transform(input_df[['study_method']])
        input_df['facility_rating'] = enc_facil.transform(input_df[['facility_rating']])
        input_df['exam_difficulty'] = enc_exam.transform(input_df[['exam_difficulty']])

        final_df = input_df[model_columns]
        score_predicho = model.predict(final_df)[0]

        return jsonify({
            'exam_score': round(float(score_predicho), 2),
            'mae': mae_valor # Enviamos el MAE también
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=5009)