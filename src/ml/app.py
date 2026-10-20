import os
import json
import logging
import traceback
import threading
import numpy as np
import pandas as pd
import pymysql
import joblib
from flask import Flask, request, jsonify, render_template
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import Callback, EarlyStopping
from sklearn.utils import shuffle
from sklearn.ensemble import RandomForestRegressor

import pymysql
import dtblock
import requests

# Configuración de Logs
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ml-simulator")

app = Flask(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Estado global de los entrenamientos
training_states = {} # { model_name: { status: 'idle'|'training'|'trained'|'error', progress: 0, logs: [], error: None } }


def run_training(model_name, inputs, output, db_config, algorithm="neural_network"):
    state = training_states.setdefault(model_name, {"status": "training", "progress": 0, "logs": [], "error": None})
    state["status"] = "training"
    state["progress"] = 5
    if algorithm == "random_forest":
        state["logs"] = ["Iniciando entrenamiento del Simulador (Random Forest)..."]
    elif algorithm == "xgboost":
        state["logs"] = ["Iniciando entrenamiento del Simulador (XGBoost)..."]
    else:
        state["logs"] = ["Iniciando entrenamiento del Simulador (Red Neuronal)..."]
    state["error"] = None
    
    try:
        all_tags = list(set(inputs + [output]))
        
        days = db_config.get("days", 30)
        from datetime import datetime, timedelta
        since = (datetime.now() - timedelta(days=int(days))).isoformat()
        
        state["logs"].append(f"Pidiendo {days} días de histórico al Collector API para {len(all_tags)} variables...")
        state["progress"] = 15
        
        collector_url = os.getenv("COLLECTOR_URL", "http://collector_api:7700")
        import requests
        
        try:
            resp = requests.post(
                f"{collector_url}/api/get-history",
                json={"tags": all_tags, "since": since},
                timeout=300
            )
            resp.raise_for_status()
            rows = resp.json()
            
            if isinstance(rows, dict) and "error" in rows:
                raise ValueError(f"Error del Collector API: {rows['error']}")
                
        except Exception as e:
            raise ValueError(f"Error al contactar con el Collector API ({collector_url}): {e}")
            

        
        if len(rows) < 100:
            raise ValueError(f"Datos históricos insuficientes. Se encontraron {len(rows)} registros.")
            
        state["logs"].append(f"Se descargaron {len(rows)} filas. Pivoteando datos...")
        state["progress"] = 30
        
        df = pd.DataFrame(rows)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df = df.dropna(subset=['value'])
        
        df_pivot = df.pivot_table(index='timestamp', columns='node_id', values='value', aggfunc='mean')
        
        missing = [tag for tag in all_tags if tag not in df_pivot.columns]
        if missing:
            raise ValueError(f"Faltan datos históricos para las siguientes variables: {missing}")

        state["logs"].append("Limpiando valores atípicos y resampleando a 1 min...")
        # Filtrado de outliers (1% - 99%)
        lower_bounds = df_pivot.quantile(0.01)
        upper_bounds = df_pivot.quantile(0.99)
        df_pivot = df_pivot.clip(lower=lower_bounds, upper=upper_bounds, axis=1)

        # Rellenar huecos
        df_pivot = df_pivot.resample('1Min').mean().ffill().bfill().dropna()
        state["progress"] = 50
        
        is_classification = len(np.unique(df_pivot[output].dropna().values)) <= 5
        
        if is_classification:
            X = df_pivot[inputs].values
            y = df_pivot[output].values
            if len(X) < 50:
                 raise ValueError("Después de limpiar los datos, no hay suficientes muestras válidas para entrenar.")
            from sklearn.preprocessing import LabelEncoder
            scaler_y = LabelEncoder()
            y_scaled = scaler_y.fit_transform(y)
        else:
            y_t1 = df_pivot[output].shift(-1)
            y_t2 = df_pivot[output].shift(-2)
            y_t3 = df_pivot[output].shift(-3)
            target_df = pd.DataFrame({'t1': y_t1, 't2': y_t2, 't3': y_t3})
            valid_indices = target_df.dropna().index
            df_pivot = df_pivot.loc[valid_indices]
            target_df = target_df.loc[valid_indices]
            
            X = df_pivot[inputs].values
            y = target_df.values
            
            if len(X) < 50:
                 raise ValueError("Después de limpiar los datos, no hay suficientes muestras válidas para entrenar.")
                 
            scaler_y = StandardScaler()
            y_scaled = scaler_y.fit_transform(y)
            
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        y_metrics = y
            
        epochs_req = int(db_config.get("epochs", 2000))
        
        actual_algorithm = algorithm
        if algorithm == "automl":
            if len(X) < 50000:
                actual_algorithm = "random_forest"
            elif len(X) < 500000:
                actual_algorithm = "xgboost"
            else:
                actual_algorithm = "neural_network"
        
        if actual_algorithm == "random_forest":
            state["logs"].append("Entrenando Random Forest (Scikit-Learn)...")
            rf_estimators = min(epochs_req, 100)
            if is_classification:
                from sklearn.ensemble import RandomForestClassifier
                model = RandomForestClassifier(n_estimators=rf_estimators, max_depth=15, n_jobs=-1, random_state=42)
            else:
                from sklearn.ensemble import RandomForestRegressor
                model = RandomForestRegressor(n_estimators=rf_estimators, max_depth=15, n_jobs=-1, random_state=42)
            model.fit(X_scaled, y_scaled)
            state["progress"] = 90
            
            y_pred_scaled = model.predict(X_scaled)
        elif actual_algorithm == "xgboost":
            import xgboost as xgb
            from sklearn.multioutput import MultiOutputRegressor, MultiOutputClassifier
            state["logs"].append("Entrenando Gradient Boosting (XGBoost)...")
            if is_classification:
                base_model = xgb.XGBClassifier(n_estimators=epochs_req, max_depth=10, learning_rate=0.1, random_state=42)
                model = base_model
            else:
                base_model = xgb.XGBRegressor(n_estimators=epochs_req, max_depth=10, learning_rate=0.1, random_state=42)
                model = MultiOutputRegressor(base_model)
            model.fit(X_scaled, y_scaled)
            state["progress"] = 90
            
            y_pred_scaled = model.predict(X_scaled)
        elif actual_algorithm in ["neural_network", "lstm"]:
            is_lstm = (actual_algorithm == "lstm")
            if is_lstm:
                state["logs"].append("Entrenando red neuronal recurrente (Keras LSTM)...")
            else:
                state["logs"].append("Entrenando red neuronal profunda (Keras Dense)...")
            
            # Callback para progreso
            class TrainingProgressCallback(Callback):
                def __init__(self, state_dict, total_epochs):
                    super().__init__()
                    self.state_dict = state_dict
                    self.total_epochs = total_epochs

                def on_epoch_end(self, epoch, logs=None):
                    if (epoch + 1) % 100 == 0 or epoch == 0:
                        loss = logs.get('loss', 0)
                        val_loss = logs.get('val_loss', 0)
                        if is_classification:
                            acc = logs.get('accuracy', 0) * 100
                            val_acc = logs.get('val_accuracy', 0) * 100
                        else:
                            mape = logs.get('mape', 0)
                            val_mape = logs.get('val_mape', 0)
                            acc = max(0, 100 - mape)
                            val_acc = max(0, 100 - val_mape)
                        self.state_dict["logs"].append(f"Época {epoch + 1}/{self.total_epochs} - Loss: {loss:.4f} | Acc: {acc:.2f}%")
                        self.state_dict["progress"] = 50 + int(((epoch + 1) / self.total_epochs) * 40)

            model = keras.Sequential()
            
            time_steps = int(db_config.get("lstm_steps", 10))
            if is_lstm:
                if len(X_scaled) <= time_steps:
                    raise ValueError(f"No hay suficientes datos para el tamaño de ventana LSTM ({time_steps}).")
                
                # Crear ventanas deslizantes (sliding windows)
                Xs, ys = [], []
                for i in range(len(X_scaled) - time_steps):
                    Xs.append(X_scaled[i:(i + time_steps)])
                    ys.append(y_scaled[i + time_steps])
                X_train = np.array(Xs)
                y_train = np.array(ys)
                
                model.add(layers.LSTM(64, activation='relu', input_shape=(time_steps, X_train.shape[2]), return_sequences=True))
                model.add(layers.LSTM(32, activation='relu'))
                
                # Para validación final
                y_scaled_metrics = y_train
                y_metrics = scaler_y.inverse_transform(y_train) if is_classification else scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
            else:
                model.add(layers.Dense(128, activation='relu', input_shape=(X_scaled.shape[1],)))
                model.add(layers.Dense(64, activation='relu'))
                model.add(layers.Dense(32, activation='relu'))
                
                X_train, y_train = shuffle(X_scaled, y_scaled, random_state=42)
                y_scaled_metrics = y_scaled
                y_metrics = y
            
            if is_classification:
                model.add(layers.Dense(len(np.unique(y)), activation='softmax'))
                model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
            else:
                model.add(layers.Dense(y_scaled.shape[1] if len(y_scaled.shape) > 1 else 1))
                model.compile(optimizer='adam', loss='mae', metrics=['mae', 'mape'])
            
            epochs = epochs_req
            progress_cb = TrainingProgressCallback(state, epochs)
            early_stop = EarlyStopping(monitor='val_loss', patience=100, restore_best_weights=True)
            
            model.fit(X_train, y_train, epochs=epochs, batch_size=64, verbose=0, validation_split=0.2, callbacks=[progress_cb, early_stop])
            state["progress"] = 90
            
            if is_lstm:
                X_test_metrics = np.array(Xs)
            else:
                X_test_metrics = X_scaled
                
            if is_classification:
                y_pred_scaled = np.argmax(model.predict(X_test_metrics), axis=-1)
            else:
                y_pred_scaled = model.predict(X_test_metrics)
            
        if is_classification:
            y_pred = scaler_y.inverse_transform(y_pred_scaled)
            from sklearn.metrics import accuracy_score
            accuracy = accuracy_score(y_metrics if actual_algorithm in ["neural_network", "lstm"] else y, y_pred) * 100
            mae_train = 0.0
            mape_train = 0.0
            loss = 0.0
            state["logs"].append(f"Métricas del Modelo -> Accuracy: {accuracy:.2f}% (Clasificación)")
        else:
            y_pred = scaler_y.inverse_transform(y_pred_scaled)
            from sklearn.metrics import mean_absolute_error
            # Calculate mean MAE across all 3 steps
            mae_train = mean_absolute_error(y_metrics, y_pred)
            mape_train = 0.0 # MAPE is unreliable with multi-output 0 values
            accuracy = max(0, 100 - (mae_train / (np.mean(np.abs(y_metrics)) + 1e-9) * 100))
            loss = mae_train
            state["logs"].append(f"Métricas del Modelo -> MAE: {mae_train:.4f} | Loss: {loss:.4f}")
        
        # Guardar artefactos
        model_dir = os.path.join(MODELS_DIR, model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        if actual_algorithm in ["random_forest", "xgboost"]:
            joblib.dump(model, os.path.join(model_dir, "model.pkl"))
        else:
            model.save(os.path.join(model_dir, "model.keras"))
            
        joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
        joblib.dump(scaler_y, os.path.join(model_dir, "scaler_y.pkl"))
        
        config_data = {
            "inputs": inputs,
            "output": output,
            "algorithm": actual_algorithm,
            "is_classification": bool(is_classification),
            "metrics": {
                "mae": float(mae_train), 
                "mape": float(mape_train),
                "loss": float(loss),
                "accuracy": float(accuracy)
            }
        }
        
        if actual_algorithm == "lstm":
            config_data["lstm_steps"] = int(db_config.get("lstm_steps", 10))
            
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config_data, f, indent=2)
            
        state["status"] = "trained"
        state["progress"] = 100
        state["logs"].append("✅ Modelo entrenado y guardado correctamente.")
        
    except Exception as e:
        logger.error(f"Error entrenando modelo {model_name}: {traceback.format_exc()}")
        state["status"] = "error"
        state["error"] = str(e)
        state["logs"].append(f"❌ Error: {str(e)}")
    finally:
        pass


@app.route("/", methods=["GET"])
def index():
    # Obtener la configuración del dtblock y el mapeo
    required, outputs = dtblock.load_block_config()
    try:
        mapping = dtblock.load_mapping(required, retries=1, delay=1)
    except Exception:
        mapping = {}
        
    mapped_inputs = [mapping.get(k, k) for k in required if k != "SIM_TARGET"]
    mapped_target = mapping.get("SIM_TARGET", "SIM_TARGET")
    
    # Obtener tags disponibles de la base de datos o del configurador
    available_tags = []
    
    # 1. Intentar cargar del Tag Configurator (URL directa de Tags.json)
    try:
        mapping_url = os.getenv("ML_MAPPING_URL", "http://tag_configurator:9000/Tags.json")
        resp = requests.get(mapping_url, timeout=3)
        if resp.status_code == 200:
            tags_json = resp.json()
            available_tags = sorted(list(tags_json.keys()))
    except Exception as e:
        logger.warning(f"No se pudo cargar Tags.json: {e}")
        
    # 2. Si falla o está vacío, buscar en la BD (histórico)
    if not available_tags:
        try:
            db_connection = pymysql.connect(
                host=os.getenv("DB_HOST", "mariadb"),
                port=int(os.getenv("DB_PORT", 3306)),
                user=os.getenv("DB_USER", "ceamsa_user"),
                password=os.getenv("DB_PASSWORD", "admin"),
                database=os.getenv("DB_NAME", "platgdia_ceamsa"),
                cursorclass=pymysql.cursors.DictCursor
            )
            with db_connection.cursor() as cursor:
                # En la tabla opcua_data están todos los tags almacenados
                cursor.execute("SELECT DISTINCT node_id FROM opcua_data")
                rows = cursor.fetchall()
                available_tags = sorted([row['node_id'] for row in rows])
            db_connection.close()
        except Exception as e:
            logger.warning(f"No se pudieron cargar los tags desde la BD para la UI: {e}")
            
    # 3. Si todo falla, usar los que estuvieran en required_tags (mapped_inputs)
    if not available_tags:
        available_tags = sorted(list(set(mapped_inputs + [mapped_target])))

    return render_template("index.html",
                           db_host=os.getenv("DB_HOST", "mariadb"),
                           db_port=int(os.getenv("DB_PORT", 3306)),
                           db_user=os.getenv("DB_USER", "ceamsa_user"),
                           db_password=os.getenv("DB_PASSWORD", "admin"),
                           db_name=os.getenv("DB_NAME", "platgdia_ceamsa"),
                           mapped_inputs=",".join(mapped_inputs),
                           mapped_target=mapped_target,
                           available_tags=available_tags)


@app.route("/api/train", methods=["POST"])
def api_train():
    data = request.json
    model_name = data.get("model_name", "default_model")
    inputs = data.get("inputs", [])
    output = data.get("output", "")
    db_config = data.get("db_config", {})
    algorithm = data.get("algorithm", "neural_network")
    
    if not inputs or not output:
        return jsonify({"error": "Debe proporcionar al menos un input y un output"}), 400
        
    thread = threading.Thread(target=run_training, args=(model_name, inputs, output, db_config, algorithm))
    thread.start()
    
    return jsonify({"message": f"Entrenamiento para {model_name} iniciado en segundo plano."})


@app.route("/api/status/<model_name>", methods=["GET"])
def api_status(model_name):
    state = training_states.get(model_name, {"status": "idle", "progress": 0, "logs": []})
    return jsonify(state)


@app.route("/api/models", methods=["GET"])
def api_models():
    models_info = {}
    
    if os.path.exists(MODELS_DIR):
        for m_name in os.listdir(MODELS_DIR):
            m_dir = os.path.join(MODELS_DIR, m_name)
            config_path = os.path.join(m_dir, "config.json")
            if os.path.isdir(m_dir) and os.path.exists(config_path):
                try:
                    with open(config_path, "r") as f:
                        config = json.load(f)
                    
                    history = []
                    history_path = os.path.join(m_dir, "history.json")
                    if os.path.exists(history_path):
                        try:
                            with open(history_path, "r") as f:
                                history = json.load(f)
                        except Exception:
                            pass
                            
                    models_info[m_name] = {
                        "name": m_name,
                        "status": "trained",
                        "config": config,
                        "history": history,
                        "progress": 100,
                        "logs": ["✅ Modelo cargado desde disco"]
                    }
                except Exception:
                    pass
                
    for m_name, state in training_states.items():
        if state["status"] in ["training", "error"] or m_name not in models_info:
            models_info[m_name] = {
                "name": m_name,
                "status": state["status"],
                "progress": state["progress"],
                "logs": state["logs"],
                "error": state.get("error"),
                "config": {},
                "history": []
            }
            
    return jsonify(list(models_info.values()))


@app.route("/api/models/<model_name>", methods=["DELETE"])
def api_delete_model(model_name):
    import shutil
    m_dir = os.path.join(MODELS_DIR, model_name)
    try:
        if os.path.exists(m_dir):
            shutil.rmtree(m_dir)
        if model_name in training_states:
            del training_states[model_name]
        return jsonify({"message": "deleted"})
    except Exception as e:
        return jsonify({"error": f"No se pudo eliminar: {str(e)}"}), 500


@app.route("/api/latest_tag", methods=["POST"])
def api_latest_tag():
    data = request.json
    tag_name = data.get("tag")
    if not tag_name:
        return jsonify({"error": "Tag name is required"}), 400
        
    try:
        db_connection = pymysql.connect(
            host=os.getenv("DB_HOST", "mariadb"),
            port=int(os.getenv("DB_PORT", 3306)),
            user=os.getenv("DB_USER", "ceamsa_user"),
            password=os.getenv("DB_PASSWORD", "admin"),
            database=os.getenv("DB_NAME", "platgdia_ceamsa"),
            cursorclass=pymysql.cursors.DictCursor
        )
        with db_connection.cursor() as cursor:
            cursor.execute("SELECT value FROM opcua_data WHERE node_id = %s ORDER BY timestamp DESC LIMIT 1", (tag_name,))
            row = cursor.fetchone()
        db_connection.close()
        
        if row is not None:
            return jsonify({"tag": tag_name, "value": row["value"]})
        else:
            return jsonify({"error": "No data found for tag"}), 404
            
    except Exception as e:
        logger.error(f"Error fetching latest tag: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict/<model_name>", methods=["POST"])
def api_predict(model_name):
    data = request.json
    input_values = data.get("values", {})
    
    model_dir = os.path.join(MODELS_DIR, model_name)
    config_path = os.path.join(model_dir, "config.json")
    model_keras_path = os.path.join(model_dir, "model.keras")
    model_rf_path = os.path.join(model_dir, "model.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    scaler_y_path = os.path.join(model_dir, "scaler_y.pkl")
    
    if not os.path.exists(config_path):
        return jsonify({"error": f"El modelo {model_name} no existe o no ha sido entrenado."}), 404
        
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
            
        inputs_order = config["inputs"]
        algorithm = config.get("algorithm", "neural_network")
        is_classification = config.get("is_classification", False)
        
        if algorithm == "neural_network" and not os.path.exists(model_keras_path):
            return jsonify({"error": f"El modelo {model_name} (Keras) no se encontró."}), 404
        if algorithm in ["random_forest", "xgboost"] and not os.path.exists(model_rf_path):
            return jsonify({"error": f"El modelo {model_name} ({algorithm}) no se encontró."}), 404
        
        # Construir array de entrada
        X_test = []
        is_lstm = (algorithm == "lstm")
        
        if is_lstm:
            time_steps = config.get("lstm_steps", 10) 
            # Para LSTM, input_values[inp] debe ser una lista de valores
            for inp in inputs_order:
                if inp not in input_values:
                    return jsonify({"error": f"Falta el valor para la entrada: {inp}"}), 400
                
                val = input_values[inp]
                if isinstance(val, list):
                    X_test.append([float(v) for v in val])
                else:
                    # Si solo envían 1 valor, lo repetimos 'time_steps' veces
                    X_test.append([float(val)] * time_steps)
            
            # Transponer para que shape sea (time_steps, features)
            X_test = np.array(X_test).T
            X_test = np.array([X_test]) # (1, time_steps, features)
        else:
            for inp in inputs_order:
                if inp not in input_values:
                    return jsonify({"error": f"Falta el valor para la entrada: {inp}"}), 400
                X_test.append(float(input_values[inp]))
            X_test = np.array([X_test]) # (1, features)
        
        scaler = joblib.load(scaler_path)
        
        if is_lstm:
            # Escalar feature a feature a través de los timesteps
            X_test_scaled = np.zeros_like(X_test)
            for t in range(X_test.shape[1]):
                X_test_scaled[0, t, :] = scaler.transform(X_test[0, t, :].reshape(1, -1))
        else:
            X_test_scaled = scaler.transform(X_test)
        
        if algorithm in ["random_forest", "xgboost"]:
            model = joblib.load(model_rf_path)
            y_pred_scaled = model.predict(X_test_scaled)
        else:
            model = keras.models.load_model(model_keras_path)
            if is_classification:
                y_pred_scaled = np.argmax(model.predict(X_test_scaled, verbose=0), axis=-1)
            else:
                y_pred_scaled = model.predict(X_test_scaled, verbose=0).flatten()
        
        if os.path.exists(scaler_y_path):
            scaler_y = joblib.load(scaler_y_path)
            if is_classification:
                if algorithm in ["random_forest", "xgboost"]:
                    y_pred = scaler_y.inverse_transform([y_pred_scaled[0]])
                else:
                    y_pred = scaler_y.inverse_transform(y_pred_scaled)
            else:
                y_pred = scaler_y.inverse_transform(y_pred_scaled)
        else:
            y_pred = y_pred_scaled
            
        if is_classification:
            prediction_val = float(y_pred[0])
        else:
            prediction_val = [float(v) for v in y_pred[0]]
        
        save_history = data.get("save_history", True)
        if save_history:
            history_path = os.path.join(model_dir, "history.json")
            history = []
            if os.path.exists(history_path):
                try:
                    with open(history_path, "r") as f:
                        history = json.load(f)
                except Exception:
                    pass
                    
            from datetime import datetime
            history.insert(0, {
                "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                "inputs": input_values,
                "prediction": prediction_val
            })
            history = history[:10] # Keep last 10
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)
        
        return jsonify({
            "prediction": prediction_val,
            "output_tag": config["output"]
        })
        
    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Error al predecir: {str(e)}"}), 500

@app.route("/api/prescribe/<model_name>", methods=["POST"])
def api_prescribe(model_name):
    try:
        data = request.json
        target_value = float(data.get("target_value", 0))
        current_inputs = data.get("current_inputs", {})
        bounds_dict = data.get("bounds", {})
        
        model_dir = os.path.join(MODELS_DIR, model_name)
        config_path = os.path.join(model_dir, "config.json")
        scaler_path = os.path.join(model_dir, "scaler.pkl")
        scaler_y_path = os.path.join(model_dir, "scaler_y.pkl")
        model_rf_path = os.path.join(model_dir, "model.pkl")
        model_keras_path = os.path.join(model_dir, "model.keras")
        
        if not os.path.exists(config_path):
            return jsonify({"error": "Modelo no encontrado."}), 404
            
        with open(config_path, "r") as f:
            config = json.load(f)
            
        algorithm = config.get("algorithm")
        is_classification = config.get("is_classification", False)
        
        if is_classification:
            return jsonify({"error": "La prescripción solo soporta modelos de regresión, no de clasificación."}), 400
        if algorithm == "lstm":
            return jsonify({"error": "La prescripción no soporta modelos LSTM por su naturaleza secuencial temporal."}), 400
            
        inputs_order = config["inputs"]
        
        scaler = joblib.load(scaler_path)
        scaler_y = joblib.load(scaler_y_path)
        
        if algorithm in ["random_forest", "xgboost"]:
            model = joblib.load(model_rf_path)
        else:
            model = keras.models.load_model(model_keras_path)
            
        # Target scaled dynamically based on what the scaler expects
        expected_features = scaler_y.n_features_in_ if hasattr(scaler_y, 'n_features_in_') else 1
        if expected_features == 3:
            target_array = np.array([[target_value, target_value, target_value]])
        else:
            target_array = np.array([[target_value]])
            
        target_scaled = scaler_y.transform(target_array)[0]
        
        # Separate fixed vs free variables
        fixed_values = {}
        free_indices = []
        x0_free = []
        bounds_free = []
        
        for i, inp in enumerate(inputs_order):
            if inp in current_inputs and str(current_inputs[inp]).strip() != "":
                # User provided a value -> FIXED
                fixed_values[i] = float(current_inputs[inp])
            else:
                # User left it blank -> FREE (to be optimized)
                free_indices.append(i)
                val = float(scaler.mean_[i])
                std = float(scaler.scale_[i])
                x0_free.append(val)
                b = bounds_dict.get(inp, [val - 3*std, val + 3*std])
                bounds_free.append((min(b), max(b)))
                
        x0_free = np.array(x0_free)
        
        def objective(x_free):
            x_free = np.atleast_1d(x_free)
            x_full = np.zeros(len(inputs_order))
            for idx, val in fixed_values.items():
                x_full[idx] = val
            for idx, val in zip(free_indices, x_free):
                x_full[idx] = val
                
            x_scaled = scaler.transform([x_full])
            if algorithm in ["random_forest", "xgboost"]:
                pred_scaled = model.predict(x_scaled)[0]
            else:
                pred_scaled = model.predict(x_scaled, verbose=0)[0]
            return np.mean((pred_scaled - target_scaled) ** 2)
            
        from scipy.optimize import minimize, differential_evolution
        
        if len(free_indices) > 0:
            if algorithm in ["random_forest", "xgboost"]:
                res = differential_evolution(objective, bounds=bounds_free, maxiter=5, popsize=3, tol=0.01)
                optimal_free = np.atleast_1d(res.x)
                opt_success = bool(res.success)
                opt_message = str(res.message)
            else:
                res = minimize(objective, x0_free, bounds=bounds_free, method='L-BFGS-B', options={'maxiter': 50})
                optimal_free = np.atleast_1d(res.x)
                opt_success = bool(res.success)
                opt_message = str(res.message)
        else:
            optimal_free = []
            opt_success = True
            opt_message = "Todos los campos estaban fijos, no se realizó optimización."
        
        prescribed_inputs = {}
        final_x = np.zeros(len(inputs_order))
        
        for idx, val in fixed_values.items():
            final_x[idx] = val
            prescribed_inputs[inputs_order[idx]] = float(val)
            
        for idx, val in zip(free_indices, optimal_free):
            final_x[idx] = val
            prescribed_inputs[inputs_order[idx]] = float(val)
            
        # Calc final prediction with prescribed
        final_x_scaled = scaler.transform([final_x])
        if algorithm in ["random_forest", "xgboost"]:
            final_pred_scaled = model.predict(final_x_scaled)
        else:
            final_pred_scaled = model.predict(final_x_scaled, verbose=0)
            
        final_pred = scaler_y.inverse_transform(final_pred_scaled)[0]
        
        return jsonify({
            "target_value": target_value,
            "prescribed_inputs": prescribed_inputs,
            "expected_output": [float(v) for v in final_pred],
            "success": opt_success,
            "message": opt_message
        })
        
    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Error en prescripción: {str(e)}"}), 500


if __name__ == "__main__":
    # Arrancar el servidor HTTP del patrón DTBlock (Puerto 9600)
    dtblock.start_block_server()
    
    # Arrancar la interfaz del Simulador (Puerto 5000)
    app.run(host="0.0.0.0", port=5000)
