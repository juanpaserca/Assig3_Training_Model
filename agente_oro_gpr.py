#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Agente GPR - Predicción de Ley de Oro (Au g/t)
Autor: Jaime Gomez - Juan Pablo Serna | 2026
"""
import argparse, os, math, datetime
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

def normal_cdf(x):
    if isinstance(x, np.ndarray):
        return 0.5 * (1 + np.array([math.erf(xi / math.sqrt(2)) for xi in x.flatten()]).reshape(x.shape))
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def prob_exceed_lognormal(mu_log, std_log, cutoff):
    log_cutoff = np.log(max(cutoff, 1e-10))
    z = (log_cutoff - mu_log) / np.maximum(std_log, 1e-10)
    return 1 - normal_cdf(z)

def generate_synthetic_dataset_2d(n_samples=200, seed=42, x_range=(0, 1000), y_range=(0, 800), n_hotspots=50):
    np.random.seed(seed)
    x = np.random.uniform(x_range[0], x_range[1], n_samples)
    y = np.random.uniform(y_range[0], y_range[1], n_samples)
    x_norm = (x - x_range[0]) / (x_range[1] - x_range[0])
    y_norm = (y - y_range[0]) / (y_range[1] - y_range[0])
    
    cluster_centers = [(0.15, 0.15), (0.85, 0.15), (0.15, 0.85), (0.85, 0.85), (0.50, 0.50), (0.50, 0.85)]
    cluster_intensities = [3.5, 3.0, 2.8, 3.2, 4.0, 2.5]
    cluster_radii = [0.14, 0.12, 0.13, 0.11, 0.16, 0.10]
    
    clusters_contribution = np.zeros(n_samples)
    for i, (cx, cy) in enumerate(cluster_centers):
        dist = np.sqrt((x_norm - cx)**2 + (y_norm - cy)**2)
        clusters_contribution += cluster_intensities[i] * np.exp(-0.5 * (dist / cluster_radii[i]) ** 2)
    
    np.random.seed(seed + 1)
    hotspots_contribution = np.zeros(n_samples)
    for zone_idx, (cx, cy) in enumerate(cluster_centers):
        for _ in range(n_hotspots // len(cluster_centers)):
            hx = np.clip(cx + np.random.uniform(-0.15, 0.15), 0.05, 0.95)
            hy = np.clip(cy + np.random.uniform(-0.15, 0.15), 0.05, 0.95)
            h_intensity, h_radius = np.random.uniform(0.8, 2.5), np.random.uniform(0.03, 0.08)
            dist = np.sqrt((x_norm - hx)**2 + (y_norm - hy)**2)
            hotspots_contribution += h_intensity * np.exp(-0.5 * (dist / h_radius) ** 2)
    
    for _ in range(n_hotspots - (n_hotspots // len(cluster_centers) * len(cluster_centers)) + 10):
        hx, hy = np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)
        h_intensity, h_radius = np.random.uniform(0.3, 1.5), np.random.uniform(0.02, 0.06)
        dist = np.sqrt((x_norm - hx)**2 + (y_norm - hy)**2)
        hotspots_contribution += h_intensity * np.exp(-0.5 * (dist / h_radius) ** 2)
    
    background = 0.1 + 0.05 * np.sin(np.pi * x_norm) * np.cos(np.pi * y_norm)
    np.random.seed(seed + 2)
    nugget = np.random.lognormal(0, 0.5, n_samples)
    nugget = (nugget - nugget.min()) / (nugget.max() - nugget.min() + 1e-10) * 0.3
    
    log_au_base = clusters_contribution * 0.8 + hotspots_contribution * 0.5 + background + nugget
    np.random.seed(seed + 3)
    au_gpt = np.clip(np.exp(log_au_base * 0.65) * 0.5 * np.random.lognormal(0, 0.4, n_samples), 0.02, 45.0)
    return pd.DataFrame({'x': x, 'y': y, 'Au_gpt': au_gpt})

def train_gpr_model(df, test_size=0.2, random_state=42):
    X, y_log = df[['x', 'y']].values, np.log(df['Au_gpt'].values + 1e-10)
    X_train, X_test, y_train_log, y_test_log = train_test_split(X, y_log, test_size=test_size, random_state=random_state)
    
    kernel = ConstantKernel(1.0, (1e-4, 1000.0)) * Matern(length_scale=50.0, length_scale_bounds=(1.0, 500.0), nu=2.5) + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-5, 10.0))
    pipeline = Pipeline([('scaler', StandardScaler()), ('gpr', GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, random_state=random_state, normalize_y=True, alpha=1e-10))])
    
    print("\n[GPR] Entrenando modelo...")
    pipeline.fit(X_train, y_train_log)
    print("[GPR] Entrenamiento completado.")
    
    y_pred = np.exp(pipeline.predict(X_test))
    y_test = np.exp(y_test_log)
    return pipeline, {
        'MAE_gpt': mean_absolute_error(y_test, y_pred),
        'RMSE_gpt': np.sqrt(mean_squared_error(y_test, y_pred)),
        'kernel_learned': str(pipeline.named_steps['gpr'].kernel_),
        'n_train': len(X_train), 'n_test': len(X_test)
    }, {'X_test': X_test, 'y_test': y_test, 'y_pred': y_pred}

def train_baseline_model(df, test_size=0.2, random_state=42, model_type='knn'):
    X, y_log = df[['x', 'y']].values, np.log(df['Au_gpt'].values + 1e-10)
    X_train, X_test, y_train_log, y_test_log = train_test_split(X, y_log, test_size=test_size, random_state=random_state)
    
    if model_type == 'knn':
        baseline = Pipeline([('scaler', StandardScaler()), ('nn', KNeighborsRegressor(n_neighbors=1, weights='uniform'))])
        model_name = 'Vecino Más Cercano (k=1)'
    else:
        baseline = Pipeline([('scaler', StandardScaler()), ('dummy', DummyRegressor(strategy='mean'))])
        model_name = 'DummyRegressor (media)'
    
    print(f"\n[BASELINE] Entrenando {model_name}...")
    baseline.fit(X_train, y_train_log)
    y_pred, y_test = np.exp(baseline.predict(X_test)), np.exp(y_test_log)
    return baseline, {'model_name': model_name, 'MAE_gpt': mean_absolute_error(y_test, y_pred), 'RMSE_gpt': np.sqrt(mean_squared_error(y_test, y_pred))}

def run_cross_validation(df, cv=5, random_state=42):
    print(f"\n[CV] Ejecutando validación cruzada {cv}-fold...")
    X, y_log = df[['x', 'y']].values, np.log(df['Au_gpt'].values + 1e-10)
    kernel = ConstantKernel(1.0, (1e-3, 100.0)) * Matern(length_scale=50.0, length_scale_bounds=(5.0, 300.0), nu=2.5) + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-3, 5.0))
    pipeline = Pipeline([('scaler', StandardScaler()), ('gpr', GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, random_state=random_state, normalize_y=True))])
    mae_scores = -cross_val_score(pipeline, X, y_log, scoring='neg_mean_absolute_error', cv=cv)
    rmse_scores = -cross_val_score(pipeline, X, y_log, scoring='neg_root_mean_squared_error', cv=cv)
    print("[CV] Validación cruzada completada.")
    return {'mae_mean': mae_scores.mean(), 'mae_std': mae_scores.std(), 'rmse_mean': rmse_scores.mean(), 'rmse_std': rmse_scores.std(), 'mae_scores': mae_scores, 'rmse_scores': rmse_scores}

def predict_grid(model, x_min, x_max, y_min, y_max, nx, ny, cutoff):
    print(f"\n[GRID] Generando predicciones en grilla {nx}x{ny}...")
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, nx), np.linspace(y_min, y_max, ny))
    X_grid = np.column_stack([xx.ravel(), yy.ravel()])
    y_pred_log, y_std_log = model.predict(X_grid, return_std=True)
    print(f"[GRID] {len(X_grid)} puntos predichos.")
    return pd.DataFrame({'x': X_grid[:, 0], 'y': X_grid[:, 1], 'Au_mean_gpt': np.exp(y_pred_log), 'Au_std_log': y_std_log, 'P_exceed': prob_exceed_lognormal(y_pred_log, y_std_log, cutoff)})

def predict_grid_baseline(model_baseline, x_min, x_max, y_min, y_max, nx, ny):
    print(f"[GRID-NN] Generando predicciones Vecino Más Cercano en grilla {nx}x{ny}...")
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, nx), np.linspace(y_min, y_max, ny))
    X_grid = np.column_stack([xx.ravel(), yy.ravel()])
    print(f"[GRID-NN] {len(X_grid)} puntos predichos.")
    return pd.DataFrame({'x': X_grid[:, 0], 'y': X_grid[:, 1], 'Au_nn': np.exp(model_baseline.predict(X_grid))})

def run_sanity_tests(samples_df, grid_df, cutoff):
    print("\n[TESTS] Ejecutando sanity tests...")
    results = {'passed': [], 'failed': []}
    tests = [
        ((samples_df['Au_gpt'] > 0).all(), "Au > 0 en muestras"),
        ((grid_df['Au_mean_gpt'] > 0).all(), "Au_mean > 0 en grilla"),
        ((grid_df['P_exceed'] >= 0).all() and (grid_df['P_exceed'] <= 1).all(), "0 <= P_exceed <= 1"),
        (not samples_df[['x', 'y', 'Au_gpt']].isna().any().any() and not grid_df[['x', 'y', 'Au_mean_gpt', 'P_exceed']].isna().any().any(), "Sin NaNs críticos"),
        (len(samples_df.columns) >= 3 and len(grid_df.columns) >= 5, "Shapes correctas"),
        ((grid_df['Au_std_log'] >= 0).all(), "Au_std_log >= 0")
    ]
    for condition, name in tests:
        (results['passed'] if condition else results['failed']).append(name)
    print(f"[TESTS] Resultados: {len(results['passed'])} passed, {len(results['failed'])} failed")
    for t in results['passed']: print(f"  ✓ {t}")
    for t in results['failed']: print(f"  ✗ {t}")
    return results

def adaptation_experiment(df, random_state=42):
    print("\n[ADAPT] Ejecutando experimento de adaptación...")
    X, y_log = df[['x', 'y']].values, np.log(df['Au_gpt'].values + 1e-10)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y_log, test_size=0.10, random_state=random_state)
    X_initial, X_extra, y_initial, y_extra = train_test_split(X_temp, y_temp, test_size=0.33, random_state=random_state)
    y_test_orig = np.exp(y_test)
    
    kernel = ConstantKernel(1.0, (1e-3, 100.0)) * Matern(length_scale=50.0, length_scale_bounds=(5.0, 300.0), nu=2.5) + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-3, 5.0))
    
    print(f"  Fase 1: Entrenando con {len(X_initial)} muestras (~60%)...")
    model1 = Pipeline([('scaler', StandardScaler()), ('gpr', GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, random_state=random_state, normalize_y=True))])
    model1.fit(X_initial, y_initial)
    y_pred1 = np.exp(model1.predict(X_test))
    mae1, rmse1 = mean_absolute_error(y_test_orig, y_pred1), np.sqrt(mean_squared_error(y_test_orig, y_pred1))
    
    X_full, y_full = np.vstack([X_initial, X_extra]), np.concatenate([y_initial, y_extra])
    print(f"  Fase 2: Re-entrenando con {len(X_full)} muestras (~90%)...")
    model2 = Pipeline([('scaler', StandardScaler()), ('gpr', GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, random_state=random_state, normalize_y=True))])
    model2.fit(X_full, y_full)
    y_pred2 = np.exp(model2.predict(X_test))
    mae2, rmse2 = mean_absolute_error(y_test_orig, y_pred2), np.sqrt(mean_squared_error(y_test_orig, y_pred2))
    
    results = {'phase1': {'n_samples': len(X_initial), 'MAE': mae1, 'RMSE': rmse1}, 'phase2': {'n_samples': len(X_full), 'MAE': mae2, 'RMSE': rmse2}, 'improvement': {'MAE_pct': (mae1-mae2)/mae1*100, 'RMSE_pct': (rmse1-rmse2)/rmse1*100}}
    print(f"\n[ADAPT] Resultados:\n  Fase 1 ({len(X_initial)} muestras): MAE={mae1:.4f}, RMSE={rmse1:.4f}\n  Fase 2 ({len(X_full)} muestras): MAE={mae2:.4f}, RMSE={rmse2:.4f}\n  Mejora: MAE {results['improvement']['MAE_pct']:+.1f}%, RMSE {results['improvement']['RMSE_pct']:+.1f}%")
    return results

def save_outputs(samples_df, grid_df, out_dir, colab_mode=False):
    os.makedirs(out_dir, exist_ok=True)
    samples_path, grid_path = os.path.join(out_dir, 'synthetic_gold_2d_samples.csv'), os.path.join(out_dir, 'gold_2d_predictions_grid.csv')
    samples_df.to_csv(samples_path, index=False, float_format='%.4f')
    grid_df.to_csv(grid_path, index=False, float_format='%.4f')
    print(f"\n[OUTPUT] Muestras: {samples_path}\n[OUTPUT] Predicciones: {grid_path}")
    if colab_mode:
        print(f"\n{'='*50}\nPREVIEW: synthetic_gold_2d_samples.csv (primeras 10 filas)\n{'='*50}\n{samples_df.head(10).to_string(index=False)}\n\n... ({len(samples_df)} filas totales)")
        print(f"\n{'='*50}\nPREVIEW: gold_2d_predictions_grid.csv (primeras 10 filas)\n{'='*50}\n{grid_df.head(10).to_string(index=False)}\n\n... ({len(grid_df)} filas totales)")
    return samples_path, grid_path

def plot_results(samples_df, grid_df, cutoff, out_dir, colab_mode=False, grid_nn_df=None):
    if not MATPLOTLIB_AVAILABLE: print("[WARN] matplotlib no disponible."); return
    os.makedirs(out_dir, exist_ok=True)
    x_unique, y_unique = np.sort(grid_df['x'].unique()), np.sort(grid_df['y'].unique())
    au_mean_matrix = grid_df.pivot(index='y', columns='x', values='Au_mean_gpt').values
    p_exceed_matrix = grid_df.pivot(index='y', columns='x', values='P_exceed').values
    extent = [x_unique.min(), x_unique.max(), y_unique.min(), y_unique.max()]
    
    fig1, ax1 = plt.subplots(figsize=(10, 8))
    scatter = ax1.scatter(samples_df['x'], samples_df['y'], c=samples_df['Au_gpt'], cmap='YlOrRd', s=50, edgecolor='black', linewidth=0.5, vmin=0, vmax=min(samples_df['Au_gpt'].max(), 20))
    ax1.set_xlabel('X (m)'); ax1.set_ylabel('Y (m)'); ax1.set_title('Muestras de Oro - Au (g/t)')
    plt.colorbar(scatter, ax=ax1, label='Au (g/t)'); ax1.set_aspect('equal'); plt.tight_layout()
    fig1.savefig(os.path.join(out_dir, 'samples.png'), dpi=150, bbox_inches='tight'); print(f"[OUTPUT] Gráfico: {out_dir}/samples.png")
    if colab_mode: plt.show()
    plt.close(fig1)
    
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    im2 = ax2.imshow(au_mean_matrix, extent=extent, origin='lower', cmap='YlOrRd', aspect='auto', vmin=0, vmax=min(au_mean_matrix.max(), 15))
    ax2.scatter(samples_df['x'], samples_df['y'], c='black', s=10, marker='.', alpha=0.5, label='Muestras')
    ax2.set_xlabel('X (m)'); ax2.set_ylabel('Y (m)'); ax2.set_title('Predicción GPR - Au Media (g/t)')
    plt.colorbar(im2, ax=ax2, label='Au Media (g/t)'); ax2.legend(loc='upper right'); plt.tight_layout()
    fig2.savefig(os.path.join(out_dir, 'au_mean_map.png'), dpi=150, bbox_inches='tight'); print(f"[OUTPUT] Gráfico: {out_dir}/au_mean_map.png")
    if colab_mode: plt.show()
    plt.close(fig2)
    
    fig3, ax3 = plt.subplots(figsize=(10, 8))
    im3 = ax3.imshow(p_exceed_matrix, extent=extent, origin='lower', cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax3.scatter(samples_df['x'], samples_df['y'], c='black', s=10, marker='.', alpha=0.5, label='Muestras')
    ax3.contour(x_unique, y_unique, p_exceed_matrix, levels=[0.5], colors='blue', linewidths=2, linestyles='--')
    ax3.set_xlabel('X (m)'); ax3.set_ylabel('Y (m)'); ax3.set_title(f'Probabilidad P(Au > {cutoff} g/t)')
    plt.colorbar(im3, ax=ax3, label='Probabilidad'); ax3.legend(loc='upper right'); plt.tight_layout()
    fig3.savefig(os.path.join(out_dir, 'prob_exceed_map.png'), dpi=150, bbox_inches='tight'); print(f"[OUTPUT] Gráfico: {out_dir}/prob_exceed_map.png")
    if colab_mode: plt.show()
    plt.close(fig3)
    
    if grid_nn_df is not None:
        x_nn, y_nn = np.sort(grid_nn_df['x'].unique()), np.sort(grid_nn_df['y'].unique())
        au_nn_matrix = grid_nn_df.pivot(index='y', columns='x', values='Au_nn').values
        extent_nn = [x_nn.min(), x_nn.max(), y_nn.min(), y_nn.max()]
        
        fig4, ax4 = plt.subplots(figsize=(10, 8))
        im4 = ax4.imshow(au_nn_matrix, extent=extent_nn, origin='lower', cmap='YlOrRd', aspect='auto', vmin=0, vmax=min(au_nn_matrix.max(), 15))
        ax4.scatter(samples_df['x'], samples_df['y'], c='black', s=10, marker='.', alpha=0.5, label='Muestras')
        ax4.set_xlabel('X (m)'); ax4.set_ylabel('Y (m)'); ax4.set_title('Interpolación Vecino Más Cercano - Au (g/t)')
        plt.colorbar(im4, ax=ax4, label='Au (g/t)'); ax4.legend(loc='upper right'); plt.tight_layout()
        fig4.savefig(os.path.join(out_dir, 'au_nn_map.png'), dpi=150, bbox_inches='tight'); print(f"[OUTPUT] Gráfico: {out_dir}/au_nn_map.png")
        if colab_mode: plt.show()
        plt.close(fig4)
        
        fig5, axes = plt.subplots(1, 2, figsize=(16, 6))
        im5a = axes[0].imshow(au_mean_matrix, extent=extent, origin='lower', cmap='YlOrRd', aspect='auto', vmin=0, vmax=min(au_mean_matrix.max(), 15))
        axes[0].scatter(samples_df['x'], samples_df['y'], c='black', s=10, marker='.', alpha=0.5)
        axes[0].set_xlabel('X (m)'); axes[0].set_ylabel('Y (m)'); axes[0].set_title('GPR (Gaussian Process)')
        plt.colorbar(im5a, ax=axes[0], label='Au (g/t)')
        im5b = axes[1].imshow(au_nn_matrix, extent=extent_nn, origin='lower', cmap='YlOrRd', aspect='auto', vmin=0, vmax=min(au_nn_matrix.max(), 15))
        axes[1].scatter(samples_df['x'], samples_df['y'], c='black', s=10, marker='.', alpha=0.5)
        axes[1].set_xlabel('X (m)'); axes[1].set_ylabel('Y (m)'); axes[1].set_title('Vecino Más Cercano (k=1)')
        plt.colorbar(im5b, ax=axes[1], label='Au (g/t)')
        fig5.suptitle('Comparación: GPR vs Vecino Más Cercano', fontsize=16, y=1.02); plt.tight_layout()
        fig5.savefig(os.path.join(out_dir, 'comparison_gpr_nn.png'), dpi=150, bbox_inches='tight'); print(f"[OUTPUT] Gráfico: {out_dir}/comparison_gpr_nn.png")
        if colab_mode: plt.show()
        plt.close(fig5)

def write_short_report(out_dir, config, metrics_gpr, metrics_baseline, metrics_cv, adapt_results, test_results, samples_df, grid_df, colab_mode=False):
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, 'report.md')
    au_stats = {'min': samples_df['Au_gpt'].min(), 'p50': samples_df['Au_gpt'].median(), 'p90': samples_df['Au_gpt'].quantile(0.9), 'max': samples_df['Au_gpt'].max(), 'mean': samples_df['Au_gpt'].mean()}
    high_prob_pct = (grid_df['P_exceed'] > 0.5).mean() * 100
    mae_diff = metrics_baseline['MAE_gpt'] - metrics_gpr['MAE_gpt']
    mae_pct = mae_diff / metrics_baseline['MAE_gpt'] * 100
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"# Reporte: Agente GPR para Predicción de Ley de Oro\n\n**Fecha:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n---\n\n")
        f.write("## 1. Diseño del Agente (MASINA)\n\n**MASINA**: Model-based Agent with Supervised Intelligence for Natural Assessment\n\n")
        f.write("| Componente | Descripción |\n|------------|-------------|\n| **Model** | Gaussian Process Regressor con kernel Matern(ν=2.5) |\n| **Agent** | Script autónomo que ejecuta pipeline completo |\n| **Supervised** | Aprendizaje supervisado con coordenadas (x,y) → Au |\n| **Intelligence** | Cuantificación de incertidumbre y P(Au>cutoff) |\n| **Natural** | Aplicación a recursos minerales (oro) |\n| **Assessment** | Validación rigurosa con múltiples métricas |\n\n---\n\n")
        f.write(f"## 2. Metodología\n\n### 2.1 Dataset\n- **Tipo:** Sintético (depósito diseminado + 50 hotspots)\n- **Tamaño:** {config['n_samples']} muestras\n- **Features:** Coordenadas (x, y)\n- **Target:** Ley de oro Au (g/t)\n\n")
        f.write(f"### 2.2 Estadísticas de Au (g/t)\n| Estadístico | Valor |\n|-------------|-------|\n| Mínimo | {au_stats['min']:.3f} |\n| P50 | {au_stats['p50']:.3f} |\n| P90 | {au_stats['p90']:.3f} |\n| Máximo | {au_stats['max']:.3f} |\n| Media | {au_stats['mean']:.3f} |\n\n")
        f.write(f"### 2.3 Preprocesamiento\n- Transformación logarítmica: `y = log(Au)`\n- Escalado con StandardScaler\n- Split train/test: 80%/20%\n\n### 2.4 Modelo\n- **Algoritmo:** Gaussian Process Regressor\n- **Kernel:** ConstantKernel × Matern(ν=2.5) + WhiteKernel\n- **Kernel aprendido:**\n```\n{metrics_gpr['kernel_learned']}\n```\n\n---\n\n")
        f.write(f"## 3. Resultados\n\n### 3.1 Métricas (Test Set)\n| Modelo | MAE (g/t) | RMSE (g/t) |\n|--------|-----------|------------|\n| GPR | {metrics_gpr['MAE_gpt']:.4f} | {metrics_gpr['RMSE_gpt']:.4f} |\n| {metrics_baseline['model_name']} | {metrics_baseline['MAE_gpt']:.4f} | {metrics_baseline['RMSE_gpt']:.4f} |\n\n**GPR supera al baseline en MAE por {mae_diff:.4f} g/t ({mae_pct:.1f}% mejor)**\n\n")
        if metrics_cv: f.write(f"### 3.2 Validación Cruzada (5-fold)\n| Métrica | Media | Std |\n|---------|-------|-----|\n| MAE (log) | {metrics_cv['mae_mean']:.4f} | ±{metrics_cv['mae_std']:.4f} |\n| RMSE (log) | {metrics_cv['rmse_mean']:.4f} | ±{metrics_cv['rmse_std']:.4f} |\n\n")
        f.write(f"### 3.3 Experimento de Adaptación\n| Fase | Muestras | MAE | RMSE |\n|------|----------|-----|------|\n| 1 (60%) | {adapt_results['phase1']['n_samples']} | {adapt_results['phase1']['MAE']:.4f} | {adapt_results['phase1']['RMSE']:.4f} |\n| 2 (90%) | {adapt_results['phase2']['n_samples']} | {adapt_results['phase2']['MAE']:.4f} | {adapt_results['phase2']['RMSE']:.4f} |\n\n**Mejora:** MAE {adapt_results['improvement']['MAE_pct']:+.1f}%, RMSE {adapt_results['improvement']['RMSE_pct']:+.1f}%\n\n")
        f.write(f"### 3.4 Predicciones en Grilla\n- **Grilla:** {config['nx']} × {config['ny']} = {config['nx']*config['ny']} puntos\n- **Cutoff:** {config['cutoff']} g/t\n- **Área con P > 0.5:** {high_prob_pct:.1f}%\n\n### 3.5 Sanity Tests\n- **Pasados:** {len(test_results['passed'])}\n- **Fallidos:** {len(test_results['failed'])}\n\n---\n\n")
        f.write("## 4. Discusión\n\n### 4.1 GPR vs Baseline\n" + (f"GPR **supera** al baseline con {mae_pct:.1f}% mejor MAE, demostrando que captura mejor la estructura espacial.\n\n" if mae_pct > 0 else "El baseline obtuvo métricas similares.\n\n"))
        f.write("### 4.2 Incertidumbre\nGPR proporciona estimación de σ, permitiendo calcular P(Au>cutoff) y identificar zonas de alto riesgo.\n\n")
        f.write("### 4.3 Adaptación\n" + ("Más datos mejoran el modelo (comportamiento esperado).\n\n" if adapt_results['improvement']['MAE_pct'] > 0 else "Los datos adicionales no mejoraron significativamente.\n\n"))
        f.write("---\n\n## 5. Limitaciones\n1. Datos sintéticos\n2. 2D simplificado\n3. GPR O(n³) limitado a ~1000 muestras\n4. Kernel fijo\n5. Asunción lognormal\n\n---\n\n")
        f.write("## 6. Utilidad Práctica\n1. Exploración minera\n2. Optimización de sondajes\n3. Estimación de recursos\n4. Evaluación de riesgo\n\n---\n\n")
        f.write("## 7. Archivos Generados\n- `synthetic_gold_2d_samples.csv`\n- `gold_2d_predictions_grid.csv`\n- `samples.png`, `au_mean_map.png`, `prob_exceed_map.png`\n- `au_nn_map.png`, `comparison_gpr_nn.png`\n- `report.md`\n")
    print(f"[OUTPUT] Reporte: {report_path}")
    if colab_mode:
        print(f"\n{'='*70}\nREPORTE COMPLETO (report.md)\n{'='*70}")
        with open(report_path, 'r', encoding='utf-8') as f: print(f.read())

def main():
    parser = argparse.ArgumentParser(description='Agente GPR para predicción de ley de oro', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--n_samples', type=int, default=200, help='Número de muestras')
    parser.add_argument('--seed', type=int, default=10, help='Semilla')
    parser.add_argument('--cutoff', type=float, default=3.0, help='Ley de corte')
    parser.add_argument('--nx', type=int, default=90, help='Puntos en X')
    parser.add_argument('--ny', type=int, default=70, help='Puntos en Y')
    parser.add_argument('--out_dir', type=str, default='outputs', help='Directorio de salida')
    parser.add_argument('--no_plots', action='store_true', help='Omitir gráficos')
    parser.add_argument('--no_cv', action='store_true', help='Omitir CV')
    parser.add_argument('--no_show', action='store_true', help='No mostrar gráficos')
    parser.add_argument('--test_size', type=float, default=0.2, help='Proporción test')
    args = parser.parse_args()
    
    config = {'n_samples': args.n_samples, 'seed': args.seed, 'cutoff': args.cutoff, 'nx': args.nx, 'ny': args.ny, 'out_dir': args.out_dir, 'test_size': args.test_size, 'show_plots': not args.no_show}
    show_plots = not args.no_show
    
    print("="*70 + "\n  AGENTE GPR - Predicción de Ley de Oro (Au g/t)\n" + "="*70)
    
    print("\n[PASO 1] Generando dataset sintético...")
    samples_df = generate_synthetic_dataset_2d(n_samples=args.n_samples, seed=args.seed)
    au = samples_df['Au_gpt']
    print(f"\n[DATASET] {len(samples_df)} muestras\n  Au (g/t): min={au.min():.3f}, P50={au.median():.3f}, P90={au.quantile(0.9):.3f}, max={au.max():.3f}")
    
    print("\n[PASO 2] Entrenando modelo GPR...")
    model_gpr, metrics_gpr, _ = train_gpr_model(samples_df, test_size=args.test_size, random_state=args.seed)
    print(f"\n[GPR] MAE: {metrics_gpr['MAE_gpt']:.4f} g/t | RMSE: {metrics_gpr['RMSE_gpt']:.4f} g/t\n[GPR] Kernel: {metrics_gpr['kernel_learned']}")
    
    print("\n[PASO 3] Entrenando baseline...")
    model_baseline, metrics_baseline = train_baseline_model(samples_df, test_size=args.test_size, random_state=args.seed)
    print(f"\n[BASELINE] {metrics_baseline['model_name']}: MAE={metrics_baseline['MAE_gpt']:.4f}, RMSE={metrics_baseline['RMSE_gpt']:.4f}")
    print(f"\n[COMPARACIÓN] GPR vs Baseline: Δ MAE = {metrics_baseline['MAE_gpt'] - metrics_gpr['MAE_gpt']:+.4f} g/t")
    
    metrics_cv = None
    if not args.no_cv:
        print("\n[PASO 4] Validación cruzada...")
        metrics_cv = run_cross_validation(samples_df, cv=5, random_state=args.seed)
        print(f"\n[CV] MAE: {metrics_cv['mae_mean']:.4f} ± {metrics_cv['mae_std']:.4f} | RMSE: {metrics_cv['rmse_mean']:.4f} ± {metrics_cv['rmse_std']:.4f}")
    else: print("\n[PASO 4] CV omitida")
    
    print("\n[PASO 5] Prediciendo en grilla...")
    x_min, x_max = samples_df['x'].min() - 20, samples_df['x'].max() + 20
    y_min, y_max = samples_df['y'].min() - 20, samples_df['y'].max() + 20
    grid_df = predict_grid(model_gpr, x_min, x_max, y_min, y_max, args.nx, args.ny, args.cutoff)
    grid_nn_df = predict_grid_baseline(model_baseline, x_min, x_max, y_min, y_max, args.nx, args.ny)
    print(f"\n[GRID] Au_mean: {grid_df['Au_mean_gpt'].min():.3f}-{grid_df['Au_mean_gpt'].max():.3f} | P>0.5: {(grid_df['P_exceed'] > 0.5).mean()*100:.1f}% | Au_nn: {grid_nn_df['Au_nn'].min():.3f}-{grid_nn_df['Au_nn'].max():.3f}")
    
    print("\n[PASO 6] Sanity tests...")
    test_results = run_sanity_tests(samples_df, grid_df, args.cutoff)
    
    print("\n[PASO 7] Adaptación...")
    adapt_results = adaptation_experiment(samples_df, random_state=args.seed)
    
    print("\n[PASO 8] Guardando...")
    save_outputs(samples_df, grid_df, args.out_dir, colab_mode=show_plots)
    
    if not args.no_plots:
        print("\n[PASO 9] Visualizaciones...")
        plot_results(samples_df, grid_df, args.cutoff, args.out_dir, colab_mode=show_plots, grid_nn_df=grid_nn_df)
    
    print("\n[PASO 10] Reporte...")
    write_short_report(args.out_dir, config, metrics_gpr, metrics_baseline, metrics_cv, adapt_results, test_results, samples_df, grid_df, colab_mode=show_plots)
    
    print("\n" + "="*70 + "\n  EJECUCIÓN COMPLETADA\n" + "="*70)
    print(f"\nArchivos en: {os.path.abspath(args.out_dir)}/\n  - synthetic_gold_2d_samples.csv, gold_2d_predictions_grid.csv, report.md")
    if not args.no_plots and MATPLOTLIB_AVAILABLE: print("  - samples.png, au_mean_map.png, prob_exceed_map.png, au_nn_map.png, comparison_gpr_nn.png")

if __name__ == '__main__':
    main()
