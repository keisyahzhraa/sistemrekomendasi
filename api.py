from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)
CORS(app)

# ================= LOAD MODEL =================
try:
    model_harga = joblib.load('model_harga.pkl')              # regresi
    model_rekom = joblib.load('model_rekomendasi.pkl')        # promo / klasifikasi lama

    # ✅ MODEL BARU: rekomendasi barang (ML terpisah)
    try:
        model_barang = joblib.load('model_rekomendasi.pkl')
        model_barang_ready = True
        print("✅ Model rekomendasi barang loaded")
    except:
        model_barang = None
        model_barang_ready = False
        print("⚠️ Model rekomendasi barang belum ada")

    scaler = joblib.load('scaler.pkl')
    feature_columns = joblib.load('feature_columns.pkl')

    print("✅ Semua model utama berhasil diload")

except Exception as e:
    print(f"❌ ERROR LOAD MODEL: {e}")


# ================= HELPER =================
def ml_explanation(model, X_scaled):
    proba = model.predict_proba(X_scaled)[0]
    confidence = float(np.max(proba))
    label = model.classes_[np.argmax(proba)]
    return label, confidence


# ================= PREPROCESS =================
def preprocess(data):
    df = pd.DataFrame([{
        'nama_barang': data['nama_barang'],
        'durasi_sewa': int(data['durasi_sewa']),
        'stok_saat_itu': int(data['stok_saat_itu']),
        'bulan': int(data['bulan']),
        'hari': data['hari']
    }])

    df = df.reindex(columns=feature_columns, fill_value=0)
    return scaler.transform(df)


# ================= EXISTING: PREDICT (TIDAK DIUBAH) =================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)

        required = ['nama_barang', 'durasi_sewa', 'stok_saat_itu', 'bulan', 'hari']
        for r in required:
            if r not in data:
                return jsonify({"status": "error", "message": f"Missing {r}"}), 400

        X_scaled = preprocess(data)

        harga_pred = model_harga.predict(X_scaled)[0]
        rekom_label, confidence = ml_explanation(model_rekom, X_scaled)

        return jsonify({
            "status": "success",
            "harga_prediksi": int(harga_pred),
            "rekomendasi": rekom_label,
            "confidence": round(confidence, 4),
            "alasan": f"Model menghasilkan keputusan berdasarkan pola historis dengan confidence {confidence:.2f}"
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ================= OPTIONAL: PROMO REKOMENDASI =================
@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        data = request.get_json(force=True)
        X_scaled = preprocess(data)

        label, confidence = ml_explanation(model_rekom, X_scaled)

        return jsonify({
            "status": "success",
            "rekomendasi": label,
            "confidence": round(confidence, 4)
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ================= 🔥 BARU: REKOMENDASI BARANG =================
@app.route('/recommend-barang', methods=['POST'])
def recommend_barang():
    try:
        data = request.get_json(force=True)
        X_scaled = preprocess(data)

        # ================= ML PREDICTION =================
        proba = model_rekom.predict_proba(X_scaled)[0]
        confidence = float(np.max(proba))

        label = model_rekom.classes_[np.argmax(proba)]

        # ================= INPUT BUSINESS SIGNAL =================
        stok = int(data['stok_saat_itu'])

        # demand proxy dari ML confidence
        demand_score = confidence * 100

        # stok pressure (semakin kecil stok, semakin butuh restock)
        stock_pressure = max(0, 100 - stok)

        # ================= FINAL SCORING =================
        final_score = (demand_score * 0.7) + (stock_pressure * 0.3)

        if final_score >= 70:
            keputusan = "RESTOCK_TINGGI"
        elif final_score >= 40:
            keputusan = "RESTOCK_SEDANG"
        else:
            keputusan = "TIDAK_RESTOCK"

        # ================= RESPONSE =================
        return jsonify({
            "status": "success",
            "rekomendasi_barang": keputusan,
            "confidence": round(confidence, 4),
            "demand_score": round(demand_score, 2),
            "stock_pressure": round(stock_pressure, 2),
            "final_score": round(final_score, 2),
            "explanation": f"Demand {demand_score:.1f} + stok pressure {stock_pressure:.1f}"
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# ================= HEALTH =================
@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({
        "status": "success",
        "message": "ML API aktif"
    })


# ================= RUN =================
if __name__ == '__main__':
    app.run(debug=True, port=5000)
    
    
    
# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import joblib
# import pandas as pd
# import numpy as np

# app = Flask(__name__)
# CORS(app)

# # ================= LOAD MODEL =================
# try:
#     model_harga = joblib.load('model_harga.pkl')              # regresi
#     model_rekom = joblib.load('model_rekomendasi.pkl')        # klasifikasi
#     scaler = joblib.load('scaler.pkl')
#     feature_columns = joblib.load('feature_columns.pkl')

#     print("✅ Semua model berhasil diload")

# except Exception as e:
#     print(f"❌ ERROR LOAD MODEL: {e}")


# # ================= HELPER (ML-BASED EXPLANATION) =================
# def ml_explanation(model, X_scaled):
#     """
#     Tidak pakai rule-based.
#     Hanya confidence dari model.
#     """
#     proba = model.predict_proba(X_scaled)[0]
#     confidence = float(np.max(proba))
#     label = model.classes_[np.argmax(proba)]

#     return label, confidence


# # ================= PREPROCESS FUNCTION =================
# def preprocess(data):
#     df = pd.DataFrame([{
#         'nama_barang': data['nama_barang'],
#         'durasi_sewa': int(data['durasi_sewa']),
#         'stok_saat_itu': int(data['stok_saat_itu']),
#         'bulan': int(data['bulan']),
#         'hari': data['hari']
#     }])

#     # one hot encoding
#     # df = pd.get_dummies(df)

#     # samakan dengan training
#     df = df.reindex(columns=feature_columns, fill_value=0)

#     return scaler.transform(df)


# # ================= MAIN PREDICT (DISKON + HARGA) =================
# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         data = request.get_json(force=True)

#         # VALIDASI
#         required = ['nama_barang', 'durasi_sewa', 'stok_saat_itu', 'bulan', 'hari']
#         for r in required:
#             if r not in data:
#                 return jsonify({"status": "error", "message": f"Missing {r}"}), 400

#         # PREPROCESS
#         X_scaled = preprocess(data)

#         # ================= ML PREDICTION =================
#         harga_pred = model_harga.predict(X_scaled)[0]

#         rekom_label, confidence = ml_explanation(model_rekom, X_scaled)

#         # ================= PURE ML RESPONSE =================
#         return jsonify({
#             "status": "success",
#             "harga_prediksi": int(harga_pred),
#             "rekomendasi": rekom_label,
#             "confidence": round(confidence, 4),
#             "alasan": f"Model menghasilkan keputusan berdasarkan pola historis dengan confidence {confidence:.2f}"
#         })

#     except Exception as e:
#         return jsonify({"status": "error", "message": str(e)}), 500


# # ================= OPTIONAL: ONLY RECOMMENDATION =================
# @app.route('/recommend', methods=['POST'])
# def recommend():
#     try:
#         data = request.get_json(force=True)

#         X_scaled = preprocess(data)

#         label, confidence = ml_explanation(model_rekom, X_scaled)

#         return jsonify({
#             "status": "success",
#             "rekomendasi": label,
#             "confidence": round(confidence, 4)
#         })

#     except Exception as e:
#         return jsonify({"status": "error", "message": str(e)}), 500


# # ================= HEALTH CHECK =================
# @app.route('/ping', methods=['GET'])
# def ping():
#     return jsonify({
#         "status": "success",
#         "message": "ML API aktif"
#     })


# # ================= RUN =================
# if __name__ == '__main__':
#     app.run(debug=True, port=5000)