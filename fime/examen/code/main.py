"""
=============================================================================
  REACTIVO 3 — Calibración de Sensor LiDAR   (implementación desde cero)
  Licenciatura en Ingeniería de Datos e Inteligencia Artificial
  Optimización — Parcial

  Librerías usadas: numpy · pandas · matplotlib   (sin sklearn ni scipy)
=============================================================================

PIPELINE:
  1. Segmentación  → Umbralización empírica sobre intensidades
  2. Clusterización→ K-Means++ desde cero
  3. Calibración   → Gradiente Numérico + Descenso con Backtracking + Multistart
                     Evolución Diferencial desde cero (búsqueda global)
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

CSV_PATH = "/home/ldan/Documents/0_uni/4to_sem/optimizacion/fime/examen/code/point_cloud_with_background.csv"

# Máscara de referencia — centroides ideales CORRECTOS
MASK_REF = np.array([
    [ 0.495,  0.511, 2.000],   # Target 1
    [-0.503,  0.500, 2.000],   # Target 2
    [-0.006, -0.499, 2.000],   # Target 3
])


# =============================================================================
# ──────────────────────────── PASO 1: SEGMENTACIÓN ───────────────────────────
# =============================================================================

def segmentar(df: pd.DataFrame, tau: float) -> pd.DataFrame:
    """Retiene solo los puntos con intensidad >= τ (los targets)."""
    return df[df["intensity"] >= tau].copy()


def validar_segmentacion(df_seg, df_total):
    """Muestra estadísticas básicas de la segmentación para validar el corte."""
    n, n_seg = len(df_total), len(df_seg)
    print(f"  Puntos totales       : {n}")
    print(f"  Puntos segmentados   : {n_seg}  ({n_seg/n*100:.1f}%)")
    if n_seg > 0:
        print(f"  Intensidad [min,max] : [{df_seg['intensity'].min():.2f}, "
              f"{df_seg['intensity'].max():.2f}]")
    else:
        print("  ¡ADVERTENCIA! Ningún punto superó el umbral. Revisa el valor empírico.")


# =============================================================================
# ──────────────────────────── PASO 2: K-MEANS ────────────────────────────────
# =============================================================================

def _kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Inicialización K-Means++ (desde cero) para evitar malos mínimos."""
    n = X.shape[0]
    idx = rng.integers(0, n)
    centroides = [X[idx].copy()]

    for _ in range(k - 1):
        dists = np.array([
            min(np.sum((x - c) ** 2) for c in centroides)
            for x in X
        ])
        probs = dists / dists.sum()
        idx = rng.choice(n, p=probs)
        centroides.append(X[idx].copy())

    return np.array(centroides)


def _asignar_clusters(X: np.ndarray, centroides: np.ndarray) -> np.ndarray:
    """Paso de asignación de K-Means vectorizado."""
    diff = X[:, np.newaxis, :] - centroides[np.newaxis, :, :]   # (N,k,3)
    dist2 = np.sum(diff ** 2, axis=2)                           # (N,k)
    return np.argmin(dist2, axis=1)                             # (N,)


def _actualizar_centroides(X: np.ndarray, labels: np.ndarray,
                           k: int) -> np.ndarray:
    """Paso de actualización de K-Means. Reinicializa clusters vacíos."""
    nuevos = np.zeros((k, X.shape[1]))
    for i in range(k):
        miembros = X[labels == i]
        if len(miembros) == 0:
            nuevos[i] = X[np.random.randint(len(X))]   # cluster vacío
        else:
            nuevos[i] = miembros.mean(axis=0)
    return nuevos


def kmeans(X: np.ndarray, k: int = 3,
           n_init: int = 20, max_iter: int = 300,
           tol: float = 1e-6, seed: int = 42) -> tuple:
    """
    K-Means desde cero minimizando la inercia (distancias cuadradas).
    Corre n_init veces y devuelve la mejor solución.
    """
    mejor_inercia  = np.inf
    mejor_centroides = None
    mejor_labels     = None
    mejor_historial  = None

    for corrida in range(n_init):
        rng = np.random.default_rng(seed + corrida)
        centroides = _kmeans_pp_init(X, k, rng)
        historial  = []

        for it in range(max_iter):
            labels = _asignar_clusters(X, centroides)

            diff   = X - centroides[labels]
            inercia = float(np.sum(diff ** 2))
            historial.append(inercia)

            nuevos = _actualizar_centroides(X, labels, k)

            if np.max(np.linalg.norm(nuevos - centroides, axis=1)) < tol:
                centroides = nuevos
                break
            centroides = nuevos

        if inercia < mejor_inercia:
            mejor_inercia    = inercia
            mejor_centroides = centroides.copy()
            mejor_labels     = labels.copy()
            mejor_historial  = historial[:]

    return mejor_centroides, mejor_labels, mejor_inercia, mejor_historial


# =============================================================================
# ──────────────────────────── PASO 3: ROTACIONES 3D ──────────────────────────
# =============================================================================

def Rx(phi: float) -> np.ndarray:
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]])

def Ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]])

def Rz(psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])

def R_total(phi: float, theta: float, psi: float) -> np.ndarray:
    """Matriz de rotación R = Rz(ψ) · Ry(θ) · Rx(φ)"""
    return Rz(psi) @ Ry(theta) @ Rx(phi)


def costo(angulos: np.ndarray,
          c_obs: np.ndarray,
          c_ref: np.ndarray) -> float:
    """Función objetivo: J(φ,θ,ψ) = Σᵢ ‖ R(φ,θ,ψ)·ĉᵢ − cᵢʳᵉᶠ ‖²"""
    R = R_total(*angulos)
    return float(np.sum((c_obs @ R.T - c_ref) ** 2))


# =============================================================================
# ──────────────────── ALGORITMOS DE OPTIMIZACIÓN (desde cero) ────────────────
# =============================================================================

def gradiente_numerico(f, x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Aproxima ∇f(x) con diferencias centradas O(h²)."""
    grad = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        ei      = np.zeros_like(x, dtype=float)
        ei[i]   = h
        grad[i] = (f(x + ei) - f(x - ei)) / (2.0 * h)
    return grad


def backtracking(f, x: np.ndarray, d: np.ndarray, grad: np.ndarray,
                 alpha0: float = 1.0, rho: float = 0.5,
                 c1: float = 1e-4) -> float:
    """Backtracking para asegurar descenso suficiente."""
    alpha    = alpha0
    f0       = f(x)
    slope    = c1 * np.dot(grad, d) 
    for _ in range(100):
        if f(x + alpha * d) <= f0 + alpha * slope:
            break
        alpha *= rho
    return alpha


def descenso_gradiente(f, x0: np.ndarray,
                       max_iter: int = 5000,
                       tol_grad: float = 1e-8,
                       h_fd: float = 1e-5) -> tuple:
    """Descenso de gradiente con tamaño de paso adaptativo."""
    x        = x0.copy().astype(float)
    historial = []

    for _ in range(max_iter):
        grad = gradiente_numerico(f, x, h=h_fd)
        g_norm = np.linalg.norm(grad)
        historial.append(f(x))

        if g_norm < tol_grad:
            break

        d     = -grad
        alpha = backtracking(f, x, d, grad)
        x     = x + alpha * d

    return x, f(x), historial


def multistart_descenso(f, n_vars: int = 3,
                        n_starts: int = 150,
                        bounds: tuple = (-np.pi, np.pi),
                        seed: int = 0) -> dict:
    """Mitiga mínimos locales lanzando el descenso desde múltiples puntos."""
    rng = np.random.default_rng(seed)
    mejor = {"fun": np.inf, "x": None, "historial": None}

    for _ in range(n_starts):
        x0  = rng.uniform(bounds[0], bounds[1], n_vars)
        x_opt, f_opt, hist = descenso_gradiente(f, x0)
        if f_opt < mejor["fun"]:
            mejor = {"fun": f_opt, "x": x_opt, "historial": hist}

    return mejor


def evolucion_diferencial(f, bounds: list,
                          pop_size: int = 20,
                          F: float = 0.8,
                          CR: float = 0.9,
                          max_gen: int = 1000,
                          tol: float = 1e-10,
                          seed: int = 42) -> dict:
    """Algoritmo evolutivo robusto para funciones no convexas."""
    rng    = np.random.default_rng(seed)
    n_dim  = len(bounds)
    lo     = np.array([b[0] for b in bounds])
    hi     = np.array([b[1] for b in bounds])

    pop    = rng.uniform(lo, hi, (pop_size, n_dim))
    aptitud = np.array([f(ind) for ind in pop])

    historial = [aptitud.min()]

    for gen in range(max_gen):
        for j in range(pop_size):
            candidatos = [i for i in range(pop_size) if i != j]
            r1, r2, r3 = rng.choice(candidatos, size=3, replace=False)

            v = pop[r1] + F * (pop[r2] - pop[r3])
            v = np.clip(v, lo, hi)

            mascara  = rng.random(n_dim) < CR
            mascara[rng.integers(n_dim)] = True
            u = np.where(mascara, v, pop[j])

            f_u = f(u)
            if f_u < aptitud[j]:
                pop[j]     = u
                aptitud[j] = f_u

        historial.append(aptitud.min())

        if aptitud.max() - aptitud.min() < tol:
            break

    idx_mejor = np.argmin(aptitud)
    return {
        "x":        pop[idx_mejor].copy(),
        "fun":      float(aptitud[idx_mejor]),
        "historial": historial,
        "generaciones": gen + 1,
    }


def asignar_correspondencias(c_obs: np.ndarray,
                             c_ref: np.ndarray) -> np.ndarray:
    """Asigna cada centroide medido al ideal más cercano."""
    disponibles = list(range(len(c_ref)))
    asignacion  = []
    for obs in c_obs:
        dists  = [np.linalg.norm(obs - c_ref[j]) for j in disponibles]
        mejor  = disponibles[int(np.argmin(dists))]
        asignacion.append(mejor)
        disponibles.remove(mejor)
    orden = np.argsort(asignacion)
    return c_obs[orden]


# =============================================================================
# ──────────────────────────── FUNCIONES AUXILIARES ───────────────────────────
# =============================================================================

def norm_deg(rad: float) -> float:
    """Normaliza un ángulo en radianes a grados en el rango [-180, 180]."""
    return (np.degrees(rad) + 180) % 360 - 180


# =============================================================================
# ──────────────────────────── VISUALIZACIONES ────────────────────────────────
# =============================================================================

def plot_intensidades(df, tau):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].hist(df["intensity"], bins=80, color="#4C72B0",
                 edgecolor="white", alpha=0.85)
    axes[0].axvline(tau, color="crimson", lw=2, ls="--",
                    label=f"τ (Empírico) = {tau:.1f}")
    axes[0].set_title("Distribución de Intensidades")
    axes[0].set_xlabel("Intensidad"); axes[0].set_ylabel("Frecuencia")
    axes[0].legend()

    sc = axes[1].scatter(df["x"], df["y"], c=df["intensity"],
                         cmap="plasma", s=4, alpha=0.7)
    plt.colorbar(sc, ax=axes[1], label="Intensidad")
    axes[1].set_title("Vista XY — Color por Intensidad")
    axes[1].set_xlabel("x (m)"); axes[1].set_ylabel("y (m)")
    axes[1].set_aspect("equal")

    plt.tight_layout()
    plt.savefig("fig1_intensidades.png", dpi=130, bbox_inches="tight")
    plt.show()
    print("  [fig1_intensidades.png]")


def plot_kmeans_inertia(historial):
    plt.figure(figsize=(8, 4))
    plt.plot(historial, color="#E63946", lw=2, marker="o",
             markersize=4, label="Inercia J_km")
    plt.xlabel("Iteración"); plt.ylabel("Inercia")
    plt.title("Convergencia de K-Means — Evolución de J_km")
    plt.grid(True, alpha=0.3); plt.legend()
    plt.tight_layout()
    plt.savefig("fig2_kmeans_convergencia.png", dpi=130, bbox_inches="tight")
    plt.show()
    print("  [fig2_kmeans_convergencia.png]")


def plot_kmeans_3d(puntos, labels, centroides, c_ref):
    fig = plt.figure(figsize=(14, 5))
    colores = ["#E63946", "#2A9D8F", "#F4A261"]

    ax1 = fig.add_subplot(121)
    for i in range(3):
        m = labels == i
        ax1.scatter(puntos[m, 0], puntos[m, 1],
                    c=colores[i], s=8, alpha=0.5, label=f"Cluster {i+1}")
    ax1.scatter(centroides[:, 0], centroides[:, 1],
                c="black", marker="X", s=180, zorder=5, label="Centroides obs.")
    ax1.scatter(c_ref[:, 0], c_ref[:, 1],
                c="gold", marker="*", s=250, zorder=6,
                edgecolors="k", label="Centroides ref.")
    ax1.set_title("K-Means — Vista XY"); ax1.set_xlabel("x"); ax1.set_ylabel("y")
    ax1.legend(fontsize=8); ax1.set_aspect("equal")

    ax2 = fig.add_subplot(122, projection="3d")
    for i in range(3):
        m = labels == i
        ax2.scatter(puntos[m, 0], puntos[m, 1], puntos[m, 2],
                    c=colores[i], s=5, alpha=0.4)
    ax2.scatter(centroides[:, 0], centroides[:, 1], centroides[:, 2],
                c="black", marker="X", s=150, zorder=5)
    ax2.scatter(c_ref[:, 0], c_ref[:, 1], c_ref[:, 2],
                c="gold", marker="*", s=200, zorder=6, edgecolors="k")
    ax2.set_title("K-Means — Vista 3D")

    plt.tight_layout()
    plt.savefig("fig3_kmeans_3d.png", dpi=130, bbox_inches="tight")
    plt.show()
    print("  [fig3_kmeans_3d.png]")


def plot_convergencia_opt(hist_gd, hist_de):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].plot(hist_gd, color="#4C72B0", lw=2)
    axes[0].set_title("Descenso de Gradiente (mejor corrida)")
    axes[0].set_xlabel("Iteración"); axes[0].set_ylabel("J(φ,θ,ψ)")
    axes[0].grid(True, alpha=0.3); axes[0].set_yscale("log")

    axes[1].plot(hist_de, color="#E63946", lw=2)
    axes[1].set_title("Evolución Diferencial — mejor aptitud")
    axes[1].set_xlabel("Generación"); axes[1].set_ylabel("J mínimo")
    axes[1].grid(True, alpha=0.3); axes[1].set_yscale("log")

    plt.tight_layout()
    plt.savefig("fig4_convergencia_opt.png", dpi=130, bbox_inches="tight")
    plt.show()
    print("  [fig4_convergencia_opt.png]")


def plot_calibracion(c_obs, c_ref, angulos_opt):
    R   = R_total(*angulos_opt)
    c_rot = (R @ c_obs.T).T

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colores   = ["#E63946", "#2A9D8F", "#F4A261"]

    for ax, titulo, pts in zip(axes,
                               ["Antes de calibración", "Después de calibración"],
                               [c_obs, c_rot]):
        for i in range(3):
            ax.scatter(*pts[i, :2], c=colores[i], s=200,
                       label=f"Obs {i+1}", zorder=4)
            ax.scatter(*c_ref[i, :2], c=colores[i], marker="*",
                       s=300, edgecolors="k", zorder=5,
                       label=f"Ref {i+1}" if titulo.startswith("Antes") else "")
            ax.annotate("", xy=c_ref[i, :2], xytext=pts[i, :2],
                        arrowprops=dict(arrowstyle="->", color="gray", lw=1.5))
        ax.set_title(titulo); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.legend(fontsize=8); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)

    err_antes  = costo(np.zeros(3), c_obs, c_ref)
    err_despues = costo(angulos_opt, c_obs, c_ref)
    fig.suptitle(
        f"J antes={err_antes:.4f}  →  J después={err_despues:.4f}",
        fontsize=12, y=1.01
    )
    plt.tight_layout()
    plt.savefig("fig5_calibracion.png", dpi=130, bbox_inches="tight")
    plt.show()
    print("  [fig5_calibracion.png]")


def plot_no_convexidad(c_obs, c_ref):
    """Muestra múltiples mínimos locales evaluando J(φ,ψ) con θ=0."""
    phi_v = np.linspace(-np.pi, np.pi, 120)
    psi_v = np.linspace(-np.pi, np.pi, 120)
    PHI, PSI = np.meshgrid(phi_v, psi_v)
    J = np.array([[costo([p, 0.0, s], c_obs, c_ref)
                   for p, s in zip(row_p, row_s)]
                  for row_p, row_s in zip(PHI, PSI)])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cp = axes[0].contourf(np.degrees(PHI), np.degrees(PSI), J,
                          levels=40, cmap="viridis")
    plt.colorbar(cp, ax=axes[0])
    axes[0].set_title("J(φ, ψ) con θ=0  — Mapa de calor")
    axes[0].set_xlabel("φ (°)"); axes[0].set_ylabel("ψ (°)")

    ax3d = fig.add_subplot(122, projection="3d")
    ax3d.plot_surface(np.degrees(PHI), np.degrees(PSI), J,
                      cmap="viridis", alpha=0.85, linewidth=0)
    ax3d.set_title("J(φ,ψ) — Superficie (No-Convexa)")
    ax3d.set_xlabel("φ (°)"); ax3d.set_ylabel("ψ (°)"); ax3d.set_zlabel("J")

    plt.tight_layout()
    plt.savefig("fig6_no_convexidad.png", dpi=130, bbox_inches="tight")
    plt.show()
    print("  [fig6_no_convexidad.png]")


# =============================================================================
# ──────────────────────────────────── MAIN ───────────────────────────────────
# =============================================================================

def main():
    sep = "=" * 65
    print(sep)
    print("  REACTIVO 3 — Calibración LiDAR  (desde cero)")
    print(sep)

    # ── Cargar datos ──────────────────────────────────────────────────────────
    print("\n[0] Cargando nube de puntos…")
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo '{CSV_PATH}'.")
        return
        
    print(f"  Puntos cargados : {len(df)}")
    print(f"  Intensidad      : min={df['intensity'].min():.1f}  "
          f"max={df['intensity'].max():.1f}  media={df['intensity'].mean():.1f}")

    # =========================================================================
    # PASO 1 — SEGMENTACIÓN
    # =========================================================================
    print(f"\n{'─'*65}")
    print("[1] SEGMENTACIÓN — Umbralización Empírica")
    print("    Supuesto: distribución bimodal, separada mediante observación visual.")

    # ─────────────────────────────────────────────────────────
    # UMBRAL EMPÍRICO IGUALADO AL DE TUS COMPAÑEROS
    tau = 400.0  
    # ─────────────────────────────────────────────────────────
    
    print(f"    τ (Umbral Empírico) = {tau:.2f}")

    df_seg = segmentar(df, tau)
    validar_segmentacion(df_seg, df)
    plot_intensidades(df, tau)

    if len(df_seg) == 0:
        return 

    X = df_seg[["x", "y", "z"]].values    

    # =========================================================================
    # PASO 2 — K-MEANS
    # =========================================================================
    print(f"\n{'─'*65}")
    print("[2] CLUSTERIZACIÓN — K-Means++ desde cero  (k=3)")
    print("    Justificación k=3: existen 3 discos físicos en la escena.")

    centroides_raw, labels, inercia, hist_km = kmeans(
        X, k=3, n_init=20, max_iter=300, seed=42
    )
    print(f"\n    Inercia J_km convergida : {inercia:.6f}")
    print("    Centroides observados (sin ordenar):")
    for i, c in enumerate(centroides_raw):
        print(f"      Cluster {i+1}: ({c[0]:.5f}, {c[1]:.5f}, {c[2]:.5f})")

    plot_kmeans_inertia(hist_km)

    c_obs = asignar_correspondencias(centroides_raw, MASK_REF)
    print("\n    Centroides → correspondencia con referencia:")
    for i, (co, cr) in enumerate(zip(c_obs, MASK_REF)):
        d = np.linalg.norm(co - cr)
        print(f"      Disco {i+1}: obs=({co[0]:.4f},{co[1]:.4f},{co[2]:.4f})"
              f"  ref=({cr[0]:.4f},{cr[1]:.4f},{cr[2]:.4f})  Δ={d:.4f} m")

    plot_kmeans_3d(X, labels, c_obs, MASK_REF)

    # =========================================================================
    # PASO 3 — CALIBRACIÓN
    # =========================================================================
    print(f"\n{'─'*65}")
    print("[3] CALIBRACIÓN — Estimación de φ, θ, ψ")
    print("\n    Problema de optimización no convexo.")
    print("    Estrategia anti-local: Multistart GD + Evolución Diferencial.")

    f = lambda ang: costo(np.array(ang), c_obs, MASK_REF)

    # ── A) Descenso de gradiente con backtracking — multistart ───────────────
    print("\n    [A] Descenso de Gradiente + Backtracking (150 inicios aleatorios)…")
    res_gd = multistart_descenso(f, n_vars=3, n_starts=150,
                                 bounds=(-np.pi, np.pi), seed=0)
    phi_gd, theta_gd, psi_gd = res_gd["x"]
    # AQUÍ USAMOS LA FUNCIÓN DE NORMALIZACIÓN
    print(f"      φ = {norm_deg(phi_gd):+.4f}°   "
          f"θ = {norm_deg(theta_gd):+.4f}°   "
          f"ψ = {norm_deg(psi_gd):+.4f}°")
    print(f"      J = {res_gd['fun']:.8e}")

    # ── B) Evolución Diferencial ──────────────────────────────────────────────
    print("\n    [B] Evolución Diferencial (búsqueda global)…")
    bounds_de = [(-np.pi, np.pi)] * 3
    res_de = evolucion_diferencial(f, bounds=bounds_de,
                                   pop_size=20, F=0.8, CR=0.9,
                                   max_gen=1000, tol=1e-12, seed=42)
    phi_de, theta_de, psi_de = res_de["x"]
    # AQUÍ USAMOS LA FUNCIÓN DE NORMALIZACIÓN
    print(f"      φ = {norm_deg(phi_de):+.4f}°   "
          f"θ = {norm_deg(theta_de):+.4f}°   "
          f"ψ = {norm_deg(psi_de):+.4f}°")
    print(f"      J = {res_de['fun']:.8e}")

    plot_convergencia_opt(res_gd["historial"], res_de["historial"])

    # ── Selección del mejor resultado ─────────────────────────────────────────
    if res_de["fun"] <= res_gd["fun"]:
        angulos_opt = res_de["x"]
        ganador = "Evolución Diferencial"
    else:
        angulos_opt = res_gd["x"]
        ganador = "Descenso de Gradiente (multistart)"

    phi_opt, theta_opt, psi_opt = angulos_opt
    J_opt = costo(angulos_opt, c_obs, MASK_REF)

    print(f"\n    ✓  Mejor método : {ganador}")
    # AQUÍ USAMOS LA FUNCIÓN DE NORMALIZACIÓN
    print(f"       φ* = {norm_deg(phi_opt):+.4f}°   "
          f"θ* = {norm_deg(theta_opt):+.4f}°   "
          f"ψ* = {norm_deg(psi_opt):+.4f}°")
    print(f"       J* = {J_opt:.8e}")

    R_opt = R_total(phi_opt, theta_opt, psi_opt)
    print("\n    Verificación post-calibración:")
    for i, (co, cr) in enumerate(zip(c_obs, MASK_REF)):
        c_rot = R_opt @ co
        err   = np.linalg.norm(c_rot - cr)
        print(f"      Disco {i+1}: rotado=({c_rot[0]:.5f},{c_rot[1]:.5f},{c_rot[2]:.5f})"
              f"  ref=({cr[0]:.5f},{cr[1]:.5f},{cr[2]:.5f})  error={err:.5f} m")

    plot_calibracion(c_obs, MASK_REF, angulos_opt)
    plot_no_convexidad(c_obs, MASK_REF)

    # ── Resumen ───────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  RESUMEN FINAL")
    print(sep)
    print(f"  τ (Umbral Empírico) = {tau:.2f}")
    print(f"  Puntos segmentados  = {len(df_seg)}")
    print(f"  Inercia K-Means     = {inercia:.4f}")
    # AQUÍ USAMOS LA FUNCIÓN DE NORMALIZACIÓN PARA EL RESUMEN
    print(f"  Roll  φ* = {norm_deg(phi_opt):+.4f}°")
    print(f"  Pitch θ* = {norm_deg(theta_opt):+.4f}°")
    print(f"  Yaw   ψ* = {norm_deg(psi_opt):+.4f}°")
    print(f"  J* (error final)    = {J_opt:.4e}")
    print(sep)


if __name__ == "__main__":
    main()