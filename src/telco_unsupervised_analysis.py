"""
Análisis no supervisado para segmentación de clientes Telco.

Este script reproduce el flujo principal del notebook:
1. Carga y limpieza del dataset.
2. Preprocesamiento de variables numéricas y categóricas.
3. Reducción de dimensionalidad con PCA.
4. Clustering con K-means y DBSCAN.
5. Exportación de métricas, perfiles y gráficos.

Nota metodológica:
La variable Churn se excluye del entrenamiento porque es una etiqueta real.
Se usa únicamente como variable de referencia para interpretar los clusters.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
K_OPTIMO = 4
EPS_FINAL = 0.7
MIN_SAMPLES_FINAL = 10

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
FIGURES_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def cargar_datos() -> pd.DataFrame:
    """Carga el dataset original y corrige TotalCharges a formato numérico."""
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    return df


def preparar_features(df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, StandardScaler]:
    """Prepara variables para clustering.

    Se eliminan customerID y Churn. customerID no aporta valor analítico y Churn
    es la etiqueta real, por lo que usarla en clustering provocaría fuga de información.
    """
    X = df.drop(columns=["customerID", "Churn"]).copy()
    X = pd.get_dummies(X, drop_first=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    return X_scaled, X_scaled_df, scaler


def ejecutar_pca(X_scaled: np.ndarray) -> tuple[PCA, np.ndarray, pd.DataFrame]:
    """Ajusta PCA completo y PCA 2D para visualización."""
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_scaled)

    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca_2d.fit_transform(X_scaled)
    return pca_full, X_pca, pca_2d


def entrenar_kmeans(X_scaled: np.ndarray) -> tuple[KMeans, np.ndarray, pd.DataFrame]:
    """Evalúa varios K y entrena K-means final con K=4."""
    k_values = range(2, 7)
    filas = []
    for k in k_values:
        model = KMeans(n_clusters=k, init="k-means++", n_init=5, max_iter=300, random_state=RANDOM_STATE)
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels, sample_size=500, random_state=RANDOM_STATE)
        filas.append({"k": k, "inertia": model.inertia_, "silhouette": sil})

    df_k = pd.DataFrame(filas)
    df_k.to_csv(METRICS_DIR / "kmeans_k_selection.csv", index=False)

    km_final = KMeans(n_clusters=K_OPTIMO, init="k-means++", n_init=5, max_iter=300, random_state=RANDOM_STATE)
    km_labels = km_final.fit_predict(X_scaled)
    return km_final, km_labels, df_k


def entrenar_dbscan(X_pca: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Busca combinaciones de DBSCAN y entrena el modelo final."""
    eps_vals = [0.3, 0.5, 0.7, 1.0]
    min_samples_vals = [5, 10, 15]
    filas = []

    for eps in eps_vals:
        for min_samples in min_samples_vals:
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_pca)
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = int((labels == -1).sum())
            if 2 <= n_clusters < len(labels) - 1:
                sil = silhouette_score(X_pca, labels, sample_size=500, random_state=RANDOM_STATE)
            else:
                sil = np.nan
            filas.append({
                "eps": eps,
                "min_samples": min_samples,
                "n_clusters": n_clusters,
                "n_noise": n_noise,
                "pct_noise": round(n_noise / len(labels) * 100, 2),
                "silhouette": sil,
            })

    df_db = pd.DataFrame(filas)
    df_db.to_csv(METRICS_DIR / "dbscan_grid_search.csv", index=False)

    db_labels = DBSCAN(eps=EPS_FINAL, min_samples=MIN_SAMPLES_FINAL).fit_predict(X_pca)
    return db_labels, df_db


def crear_perfiles(df: pd.DataFrame, km_labels: np.ndarray) -> pd.DataFrame:
    """Crea una tabla de perfiles por cluster K-means."""
    perfil = df.copy()
    perfil["Cluster_KMeans"] = km_labels

    tabla = perfil.groupby("Cluster_KMeans")[["tenure", "MonthlyCharges", "TotalCharges"]].mean().round(2)
    tabla["Churn_%"] = perfil.groupby("Cluster_KMeans")["Churn"].apply(lambda x: round((x == "Yes").mean() * 100, 1))
    tabla["Contrato_Mensual_%"] = perfil.groupby("Cluster_KMeans")["Contract"].apply(lambda x: round((x == "Month-to-month").mean() * 100, 1))
    tabla["Internet_Fibra_%"] = perfil.groupby("Cluster_KMeans")["InternetService"].apply(lambda x: round((x == "Fiber optic").mean() * 100, 1))
    tabla["N_Clientes"] = perfil.groupby("Cluster_KMeans").size()
    tabla.to_csv(METRICS_DIR / "kmeans_cluster_profiles.csv")
    return tabla


def exportar_metricas(km_labels, db_labels, X_scaled, X_pca, pca_full) -> pd.DataFrame:
    """Exporta tabla comparativa de métricas."""
    n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    n_noise_db = int((db_labels == -1).sum())

    sil_km = silhouette_score(X_scaled, km_labels, sample_size=500, random_state=RANDOM_STATE)
    sil_db = silhouette_score(X_pca, db_labels, sample_size=500, random_state=RANDOM_STATE) if n_clusters_db >= 2 else np.nan

    resumen = pd.DataFrame({
        "modelo": ["K-means", "DBSCAN"],
        "clusters": [K_OPTIMO, n_clusters_db],
        "puntos_ruido": [0, n_noise_db],
        "silhouette": [round(sil_km, 4), round(sil_db, 4) if not np.isnan(sil_db) else np.nan],
        "espacio_evaluado": ["features escaladas", "PCA 2D"],
    })
    resumen.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    pca_metrics = pd.DataFrame({
        "metrica": ["componentes_80_varianza", "componentes_95_varianza", "varianza_2_componentes"],
        "valor": [
            int(np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.80) + 1),
            int(np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.95) + 1),
            round(float(np.cumsum(pca_full.explained_variance_ratio_)[1] * 100), 2),
        ],
    })
    pca_metrics.to_csv(METRICS_DIR / "pca_metrics.csv", index=False)
    return resumen


def guardar_graficos(df_k, tabla_perfil, X_pca, km_labels, db_labels, pca_full):
    """Genera gráficos principales en formato PNG."""
    # PCA variance
    var_acum = np.cumsum(pca_full.explained_variance_ratio_)
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(var_acum) + 1), var_acum * 100, marker="o")
    plt.axhline(80, linestyle="--", label="80%")
    plt.axhline(95, linestyle="--", label="95%")
    plt.title("PCA - Varianza acumulada")
    plt.xlabel("Número de componentes")
    plt.ylabel("Varianza acumulada (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pca_variance.png", dpi=150)
    plt.close()

    # Elbow + silhouette
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(df_k["k"], df_k["inertia"], marker="o")
    axes[0].set_title("K-means - Método del codo")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Inercia")
    axes[0].grid(alpha=0.3)
    axes[1].plot(df_k["k"], df_k["silhouette"], marker="s")
    axes[1].set_title("K-means - Silhouette por K")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Silhouette")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "kmeans_elbow_silhouette.png", dpi=150)
    plt.close()

    # PCA K-means and DBSCAN
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for k in sorted(set(km_labels)):
        mask = km_labels == k
        axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], s=6, alpha=0.45, label=f"Cluster {k}")
    axes[0].set_title("K-means en PCA 2D")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(markerscale=2)
    axes[0].grid(alpha=0.2)

    for label in sorted(set(db_labels)):
        mask = db_labels == label
        name = "Ruido" if label == -1 else f"Cluster {label}"
        axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1], s=6, alpha=0.45, label=name)
    axes[1].set_title("DBSCAN en PCA 2D")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(markerscale=2)
    axes[1].grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_pca.png", dpi=150)
    plt.close()

    # Cluster profiles heatmap-like chart with imshow
    vars_profile = ["tenure", "MonthlyCharges", "TotalCharges", "Churn_%", "Contrato_Mensual_%", "Internet_Fibra_%"]
    values = tabla_perfil[vars_profile]
    norm = (values - values.min()) / (values.max() - values.min())
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(norm.T, aspect="auto")
    ax.set_xticks(range(len(tabla_perfil.index)))
    ax.set_xticklabels([f"Cluster {i}" for i in tabla_perfil.index])
    ax.set_yticks(range(len(vars_profile)))
    ax.set_yticklabels(vars_profile)
    for i in range(len(tabla_perfil.index)):
        for j, var in enumerate(vars_profile):
            ax.text(i, j, str(values.iloc[i, j]), ha="center", va="center", fontsize=8)
    ax.set_title("Perfiles por cluster K-means")
    fig.colorbar(im, ax=ax, label="Valor normalizado")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "kmeans_cluster_profiles.png", dpi=150)
    plt.close()


def main():
    df = cargar_datos()
    X_scaled, X_scaled_df, scaler = preparar_features(df)
    pca_full, X_pca, pca_2d = ejecutar_pca(X_scaled)
    km_model, km_labels, df_k = entrenar_kmeans(X_scaled)
    db_labels, df_db = entrenar_dbscan(X_pca)
    tabla_perfil = crear_perfiles(df, km_labels)
    resumen = exportar_metricas(km_labels, db_labels, X_scaled, X_pca, pca_full)
    guardar_graficos(df_k, tabla_perfil, X_pca, km_labels, db_labels, pca_full)

    print("Análisis completado.")
    print("Métricas principales:")
    print(resumen.to_string(index=False))
    print("\nPerfiles K-means:")
    print(tabla_perfil.to_string())


if __name__ == "__main__":
    main()
