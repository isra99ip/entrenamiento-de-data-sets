#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Entrena Árbol de Decisión y Random Forest en tres datasets (Titanic, Iris, Fraude).
Genera métricas, gráficos (matriz de confusión, curva ROC) e infografía HTML.

Uso:
    python src/train_models.py
"""
import os
import json
import math
import datetime as dt
from pathlib import Path
from typing import Tuple, Dict, Any, List
import matplotlib
matplotlib.use("Agg")  # backend no GUI, evita Tkinter
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix, roc_auc_score,
                             RocCurveDisplay)

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.datasets import load_iris

# Opcional: OpenML para descargar datasets si no hay CSVs locales
try:
    import openml
    HAS_OPENML = True
except Exception:
    HAS_OPENML = False

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

def load_titanic() -> Tuple[pd.DataFrame, pd.Series]:
    """Carga Titanic desde data/titanic.csv o desde OpenML si está disponible."""
    local_csv = DATA / "titanic.csv"
    if local_csv.exists():
        df = pd.read_csv(local_csv)
    elif HAS_OPENML:
        # Dataset de Titanic en OpenML (id clásico: 40945 o nombre 'titanic')
        try:
            d = openml.datasets.get_dataset("titanic", version=1)
            df, *_ = d.get_data(dataset_format="dataframe", target=d.default_target_attribute)
        except Exception:
            # Intento alterno por id
            d = openml.datasets.get_dataset(40945)
            df, *_ = d.get_data(dataset_format="dataframe", target=d.default_target_attribute)
    else:
        raise FileNotFoundError("No se encuentra data/titanic.csv y no hay OpenML disponible.")
    # Normalizar target
    target_col = None
    for c in df.columns:
        if c.lower() in ["survived", "is_survived", "class_survived"]:
            target_col = c
            break
    if target_col is None:
        raise ValueError("No se encontró columna objetivo para Titanic (esperado 'survived').")
    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])
    return X, y

def load_fraud() -> Tuple[pd.DataFrame, pd.Series]:
    """Carga Credit Card Fraud desde data/creditcard.csv o OpenML."""
    local_csv = DATA / "creditcard.csv"
    if local_csv.exists():
        df = pd.read_csv(local_csv)
    elif HAS_OPENML:
        try:
            d = openml.datasets.get_dataset("creditcard", version=1)  # puede existir con este nombre
            df, *_ = d.get_data(dataset_format="dataframe", target=d.default_target_attribute)
        except Exception:
            # Fallback por ID conocido de algunas réplicas (no garantizado)
            d = openml.datasets.get_dataset(42175)
            df, *_ = d.get_data(dataset_format="dataframe", target=d.default_target_attribute)
    else:
        raise FileNotFoundError("No se encuentra data/creditcard.csv y no hay OpenML disponible.")
    # target
    if "Class" not in df.columns:
        # buscar por heurística
        candidates = [c for c in df.columns if c.lower() == "class"]
        if not candidates:
            raise ValueError("No se encontró columna objetivo 'Class' en fraude.")
        df = df.rename(columns={c: "Class" for c in candidates})
    y = df["Class"].astype(int)
    X = df.drop(columns=["Class"])
    return X, y

def load_iris_df() -> Tuple[pd.DataFrame, pd.Series]:
    """Carga Iris desde sklearn y lo convierte a DataFrame."""
    iris = load_iris(as_frame=True)
    X = iris.frame.drop(columns=["target"])
    y = iris.frame["target"]
    # Mapear a nombres de especie para legibilidad (opcional)
    y = y.map(dict(enumerate(iris.target_names)))
    return X, y

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    # Imputación: num -> mediana; cat -> más frecuente
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False))  # robusto para sparse
        ]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols))
    return ColumnTransformer(transformers)

def evaluate_and_plot(name: str, model_name: str, y_true, y_pred, y_prob, labels, out_prefix: str) -> Dict[str, Any]:
    """Calcula métricas, guarda plots de confusión y ROC, retorna resumen."""
    acc = accuracy_score(y_true, y_pred)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    # Matriz de confusión
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig_cm = FIGS / f"{out_prefix}_confusion.png"
    plt.figure()
    import itertools
    plt.imshow(cm, interpolation='nearest')
    plt.title(f"{name} - {model_name}\nMatriz de confusión")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45)
    plt.yticks(tick_marks, labels)
    fmt = 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('Real')
    plt.xlabel('Predicho')
    plt.tight_layout()
    plt.savefig(fig_cm, dpi=160)
    plt.close()

    # ROC/AUC
    auc_macro = None
    fig_roc = FIGS / f"{out_prefix}_roc.png"
    try:
        # Manejar binario vs multiclase
        y_true_arr = np.array(y_true)
        # Convertir labels a 0..K-1 si son strings
        label_to_int = {lab: i for i, lab in enumerate(labels)}
        y_int = np.array([label_to_int[v] for v in y_true_arr])
        if y_prob is not None:
            if len(labels) == 2:
                # Binario
                RocCurveDisplay.from_predictions(y_int, y_prob[:, 1])
                auc_macro = roc_auc_score(y_int, y_prob[:, 1])
                plt.title(f"{name} - {model_name}\nCurva ROC (AUC={auc_macro:.3f})")
                plt.savefig(fig_roc, dpi=160)
                plt.close()
            else:
                # Multiclase OvR
                from sklearn.metrics import roc_curve, auc
                Y_bin = label_binarize(y_int, classes=list(range(len(labels))))
                # Graficar cada clase
                plt.figure()
                aucs = []
                for k in range(Y_bin.shape[1]):
                    RocCurveDisplay.from_predictions(Y_bin[:, k], y_prob[:, k], name=f"Clase {labels[k]}")
                    try:
                        from sklearn.metrics import roc_auc_score as _roc_auc
                        aucs.append(_roc_auc(Y_bin[:, k], y_prob[:, k]))
                    except Exception:
                        pass
                auc_macro = float(np.mean(aucs)) if aucs else None
                plt.title(f"{name} - {model_name}\nCurvas ROC (macro AUC={auc_macro if auc_macro is not None else 'N/A'})")
                plt.savefig(fig_roc, dpi=160)
                plt.close()
        else:
            # Si no hay probabilidades, no graficamos ROC
            plt.figure()
            plt.text(0.5, 0.5, "Sin probabilidades -> ROC no disponible", ha="center")
            plt.axis("off")
            plt.savefig(fig_roc, dpi=160)
            plt.close()
    except Exception:
        # Fallback silencioso
        plt.figure()
        plt.text(0.5, 0.5, "ROC/AUC no disponible", ha="center")
        plt.axis("off")
        plt.savefig(fig_roc, dpi=160)
        plt.close()

    return {
        "accuracy": acc, "precision_weighted": pr, "recall_weighted": rc,
        "f1_weighted": f1, "auc_macro": (None if auc_macro is None else float(auc_macro)),
        "fig_cm": str(fig_cm.relative_to(REPORTS)),
        "fig_roc": str(fig_roc.relative_to(REPORTS))
    }

def run_dataset(name: str, X: pd.DataFrame, y: pd.Series, positive_class: Any = None) -> Dict[str, Any]:
    """Entrena y evalúa Árbol vs RF. Devuelve resumen y guarda métricas/figs."""
    # Partición
    stratify = y if (len(pd.unique(y)) > 1) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
    )

    pre = build_preprocessor(X_train)

    # Modelos
    dt = DecisionTreeClassifier(
        max_depth=None,
        random_state=RANDOM_STATE
    )
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample" if positive_class is not None else None
    )

    # Pipelines
    pipe_dt = Pipeline([("prep", pre), ("clf", dt)])
    pipe_rf = Pipeline([("prep", pre), ("clf", rf)])

    # Entrenar
    pipe_dt.fit(X_train, y_train)
    pipe_rf.fit(X_train, y_train)

    # Predicciones y proba
    y_pred_dt = pipe_dt.predict(X_test)
    y_pred_rf = pipe_rf.predict(X_test)

    y_prob_dt = None
    y_prob_rf = None
    try:
        y_prob_dt = pipe_dt.predict_proba(X_test)
    except Exception:
        pass
    try:
        y_prob_rf = pipe_rf.predict_proba(X_test)
    except Exception:
        pass

    labels = sorted(pd.unique(y), key=lambda v: str(v))

    # Evaluar
    m_dt = evaluate_and_plot(name, "DecisionTree", y_test, y_pred_dt, y_prob_dt, labels, f"{name}_dt")
    m_rf = evaluate_and_plot(name, "RandomForest", y_test, y_pred_rf, y_prob_rf, labels, f"{name}_rf")

    # Guardar métricas CSV
    rows = []
    for model_name, m in [("DecisionTree", m_dt), ("RandomForest", m_rf)]:
        rows.append({
            "dataset": name,
            "model": model_name,
            "accuracy": m["accuracy"],
            "precision_weighted": m["precision_weighted"],
            "recall_weighted": m["recall_weighted"],
            "f1_weighted": m["f1_weighted"],
            "auc_macro": m["auc_macro"],
            "confusion_png": m["fig_cm"],
            "roc_png": m["fig_roc"]
        })
    df_metrics = pd.DataFrame(rows)
    df_metrics.to_csv(REPORTS / f"metrics_{name}.csv", index=False)

    # Elegir mejor por F1 (weighted)
    best = max(rows, key=lambda r: r["f1_weighted"] if not math.isnan(r["f1_weighted"]) else -1)
    return {
        "best_model": best["model"],
        "metrics": {
            "accuracy": float(best["accuracy"]),
            "f1_weighted": float(best["f1_weighted"]),
            "auc_macro": (None if best["auc_macro"] is None else float(best["auc_macro"]))
        },
        "figures": {
            "confusion_matrix": best["confusion_png"],
            "roc_curve": best["roc_png"]
        }
    }

def main():
    summary = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "datasets": [],
        "results": []
    }

    # TITANIC (binario, categorías + num)
    try:
        X_ti, y_ti = load_titanic()
        res_ti = run_dataset("titanic", X_ti, y_ti, positive_class=1)
        summary["datasets"].append("Titanic")
        summary["results"].append({"dataset": "Titanic", **res_ti})
        print("[OK] Titanic procesado.")
    except Exception as e:
        print(f"[WARN] Titanic omitido: {e}")

    # IRIS (multiclase 3 clases)
    try:
        X_ir, y_ir = load_iris_df()
        res_ir = run_dataset("iris", X_ir, y_ir, positive_class=None)
        summary["datasets"].append("Iris")
        summary["results"].append({"dataset": "Iris", **res_ir})
        print("[OK] Iris procesado.")
    except Exception as e:
        print(f"[WARN] Iris omitido: {e}")

    # FRAUDE (binario, desbalance)
    try:
        X_fr, y_fr = load_fraud()
        res_fr = run_dataset("fraude", X_fr, y_fr, positive_class=1)
        summary["datasets"].append("Fraude")
        summary["results"].append({"dataset": "Fraude", **res_fr})
        print("[OK] Fraude procesado.")
    except Exception as e:
        print(f"[WARN] Fraude omitido: {e}")

    # Guardar summary.json y generar infografía a partir de plantilla
    (REPORTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Escribir infografía final (copiar plantilla y renombrar)
    tpl = (REPORTS / "infografia_template.html").read_text(encoding="utf-8")
    (REPORTS / "infografia.html").write_text(tpl.replace("summary.json", "summary.json"), encoding="utf-8")

    print("\n=== RESUMEN ===")
    for r in summary["results"]:
        print(f"- {r['dataset']}: mejor = {r['best_model']} | acc={r['metrics']['accuracy']:.4f} | f1w={r['metrics']['f1_weighted']:.4f} | auc={r['metrics']['auc_macro']}")
    print(f"\nArchivos generados en: {REPORTS}")

if __name__ == "__main__":
    main()
