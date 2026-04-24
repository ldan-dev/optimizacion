"""
LEONARDO DANIEL AVIÑA NERI
Fecha: 24/04/2026  (dd/mm/aaaa)
MAJOR: LIDIA
Universidad de Guanajuato - Campus Irapuato-Salamanca
Email: ld.avinaneri@ugto.mx
UDA: Optimización
DESCRIPTION: 
Reactivo 3 Calibracion LiDAR
Script para segmentar, agrupar y ajustar la nube de puntos
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(DIR, "point_cloud_with_background.csv")
FIG_DIR = os.path.join(DIR, "..", "doc", "sections", "img", "reactivo_3")
os.makedirs(FIG_DIR, exist_ok=True)

tau = 400.0  

MASK_REF = np.array([
    [ 0.495,  0.511, 2.000],
    [-0.503,  0.500, 2.000],
    [-0.006, -0.499, 2.000],
])


def main():

    print("\n[0] Cargando nube de puntos...")
    if not os.path.exists(CSV_PATH):
        print(f"ERROR: no se encontro el archivo '{os.path.basename(CSV_PATH)}'")
        return

    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        print(f"ERROR: no se pudo leer '{os.path.basename(CSV_PATH)}'.")
        return
        
    print(f"Puntos cargados : {len(df)}")
    print(f"Intensidad      : min={df['intensity'].min():.1f}  "
        f"max={df['intensity'].max():.1f}  media={df['intensity'].mean():.1f}")

    print(f"\n{'-'*65}")
    print("[1] SEGMENTACION - Umbralizacion empirica")
    print("Supuesto: distribucion bimodal, separada mediante observacion visual.")

    print(f"tau (umbral empirico) = {tau:.2f}")

    df_seg = segmentar(df, tau)
    validar_segmentacion(df_seg, df)
    plot_intensidades(df, tau)

    if len(df_seg) == 0:
        return 

    X = df_seg[["x", "y", "z"]].values    

    print(f"\n{'-'*65}")
    print("[2] CLUSTERIZACION - K-Means desde cero  (k=3)")
    print("Justificacion k=3: existen 3 discos fisicos en la escena.")

    centroides_raw, labels, inercia, hist_km = kmeans(
        X, k=3, n_init=20, max_iter=300, seed=42
    )
    print(f"\nInercia J_km convergida : {inercia:.6f}")
    print("Centroides observados (sin ordenar):")
    for i, c in enumerate(centroides_raw):
        print(f"      Cluster {i+1}: ({c[0]:.5f}, {c[1]:.5f}, {c[2]:.5f})")

    plot_inercia(hist_km)

    c_obs = set_correspodencias(centroides_raw, MASK_REF)
    print("\nCentroides -> correspondencia con referencia:")
    for i, (co, cr) in enumerate(zip(c_obs, MASK_REF)):
        d = np.linalg.norm(co - cr)
        print(f"      Disco {i+1}: obs=({co[0]:.4f},{co[1]:.4f},{co[2]:.4f})"
              f"  ref=({cr[0]:.4f},{cr[1]:.4f},{cr[2]:.4f})  d={d:.4f} m")

    plot_kmeans_3d(X, labels, c_obs, MASK_REF)

    print(f"\n{'-'*65}")
    print("[3] CALIBRACION - Estimacion de phi, theta, psi")
    print("\nProblema de optimizacion no convexo.")
    print("Estrategia: multistart con descenso de gradiente.")

    f = lambda ang: costo_j(np.array(ang), c_obs, MASK_REF)

    print("\n[A] Descenso de Gradiente + Backtracking (150 inicios aleatorios)...")
    res_gd = multistart_angulos(f, n_vars=3, n_starts=150,
                                 bounds=(-np.pi, np.pi), seed=0)
    phi_gd, theta_gd, psi_gd = res_gd["x"]
    print(f"phi = {norm_deg(phi_gd):+.4f}   "
          f"theta = {norm_deg(theta_gd):+.4f}   "
          f"psi = {norm_deg(psi_gd):+.4f}")
    print(f"J = {res_gd['fun']:.8e}")
    plot_convergencia_opt(res_gd["historial"])

    angulos_opt = res_gd["x"]
    ganador = "Descenso de Gradiente (multistart)"

    phi_opt, theta_opt, psi_opt = angulos_opt
    J_opt = costo_j(angulos_opt, c_obs, MASK_REF)

    print(f"\nMetodo elegido : {ganador}")
    print(f"phi* = {norm_deg(phi_opt):+.4f}   "
          f"theta* = {norm_deg(theta_opt):+.4f}   "
          f"psi* = {norm_deg(psi_opt):+.4f}")
    print(f"J* = {J_opt:.8e}")

    R_opt = R_total(phi_opt, theta_opt, psi_opt)
    print("\nVerificacion post-calibracion:")
    for i, (co, cr) in enumerate(zip(c_obs, MASK_REF)):
        c_rot = R_opt @ co
        err = np.linalg.norm(c_rot - cr)
        print(f"Disco {i+1}: rotado=({c_rot[0]:.5f},{c_rot[1]:.5f},{c_rot[2]:.5f})"
              f"  ref=({cr[0]:.5f},{cr[1]:.5f},{cr[2]:.5f})  error={err:.5f} m")

    plot_calibracion(c_obs, MASK_REF, angulos_opt)
    plot_no_convex(c_obs, MASK_REF)

    print("------ RESULTADOS ----")
    print(f"tau (umbral empirico) ={tau:.2f}")
    print(f"Puntos segmentados ={len(df_seg)}")
    print(f"Inercia K-Means= {inercia:.4f}")
    print(f"Roll phi* = {norm_deg(phi_opt):+.4f}")
    print(f"Pitch theta* = {norm_deg(theta_opt):+.4f}")
    print(f"Yaw psi* = {norm_deg(psi_opt):+.4f}")
    print(f"J* (error final)= {J_opt:.4e}")



def segmentar(df: pd.DataFrame, tau: float) -> pd.DataFrame:
    return df[df["intensity"] >= tau].copy()


def validar_segmentacion(df_seg, df_total):
    n, n_seg = len(df_total), len(df_seg)
    print(f"Puntos totales       : {n}")
    print(f"Puntos segmentados   : {n_seg}  ({n_seg/n*100:.1f}%)")
    if n_seg > 0:
        print(f"Intensidad [min,max] : [{df_seg['intensity'].min():.2f}, "
              f"{df_seg['intensity'].max():.2f}]")
    else:
        print("ADVERTENCIA: ningun punto supero el umbral. Revisa el valor empirico.")


def kmeans_init(X, k, rng):
    idx = rng.choice(X.shape[0], size=k, replace=False)
    return X[idx].copy()


def set_clusters(X, centroides):
    diff = X[:, np.newaxis, :] - centroides[np.newaxis, :, :]
    dist2 = np.sum(diff ** 2, axis=2)
    return np.argmin(dist2, axis=1)


def update_centroides(X, labels, k):
    nuevos = np.zeros((k, X.shape[1]))
    for i in range(k):
        miembros = X[labels == i]
        if len(miembros) == 0:
            nuevos[i] = X[np.random.randint(len(X))]
        else:
            nuevos[i] = miembros.mean(axis=0)
    return nuevos


def kmeans(X, k=3, n_init=20, max_iter=300, tol=1e-6, seed=42):
    mejor_inercia = np.inf
    mejor_centroides = None
    mejor_labels = None
    mejor_historial = None

    for corrida in range(n_init):
        rng = np.random.default_rng(seed + corrida)
        centroides = kmeans_init(X, k, rng)
        historial = []

        for it in range(max_iter):
            labels = set_clusters(X, centroides)

            diff = X - centroides[labels]
            inercia = float(np.sum(diff ** 2))
            historial.append(inercia)

            nuevos = update_centroides(X, labels, k)

            if np.max(np.linalg.norm(nuevos - centroides, axis=1)) < tol:
                centroides = nuevos
                break
            centroides = nuevos

        if inercia < mejor_inercia:
            mejor_inercia = inercia
            mejor_centroides = centroides.copy()
            mejor_labels = labels.copy()
            mejor_historial = historial[:]

    return mejor_centroides, mejor_labels, mejor_inercia, mejor_historial


def Rx(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]])

def Ry(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]])

def Rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])

def R_total(phi, theta, psi):
    return Rz(psi) @ Ry(theta) @ Rx(phi) 

def costo_j(angulos: np.ndarray, c_obs: np.ndarray, c_ref: np.ndarray) -> float:
    R = R_total(*angulos)
    error = c_obs @ R.T - c_ref
    return np.sum(error**2)


def grad_numerico(f, x, h=1e-5):
    grad = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        ei = np.zeros_like(x, dtype=float)
        ei[i] = h
        grad[i] = (f(x + ei) - f(x - ei)) / (2.0 * h)
    return grad


def backtracking(f, x, d, grad, alpha0=1.0, rho=0.5, c1=1e-4):
    alpha = alpha0
    f0 = f(x)
    slope = c1 * np.dot(grad, d)
    for _ in range(100):
        if f(x + alpha * d) <= f0 + alpha * slope:
            break
        alpha *= rho
    return alpha


def descenso_gradiente(f, x0, max_iter=5000, tol_grad=1e-8, h_fd=1e-5):
    x = x0.copy().astype(float)
    historial = []

    for _ in range(max_iter):
        grad = grad_numerico(f, x, h=h_fd)
        g_norm = np.linalg.norm(grad)
        historial.append(f(x))

        if g_norm < tol_grad: break

        d = -grad
        alpha = backtracking(f, x, d, grad)
        x = x + alpha * d

    return x, f(x), historial


def multistart_angulos(f, n_vars=3, n_starts=150, bounds=(-np.pi, np.pi), seed=0):
    rng = np.random.default_rng(seed)
    mejor = {"fun": np.inf, "x": None, "historial": None}

    for _ in range(n_starts):
        x0 = rng.uniform(bounds[0], bounds[1], n_vars)
        x_opt, f_opt, hist = descenso_gradiente(f, x0)
        if f_opt < mejor["fun"]:
            mejor = {"fun": f_opt, "x": x_opt, "historial": hist}

    return mejor


def set_correspodencias(c_obs, c_ref):
    disponibles = list(range(len(c_ref)))
    asignacion = []
    for obs in c_obs:
        dists = [np.linalg.norm(obs - c_ref[j]) for j in disponibles]
        mejor = disponibles[int(np.argmin(dists))]
        asignacion.append(mejor)
        disponibles.remove(mejor)
    orden = np.argsort(asignacion)
    return c_obs[orden]


def norm_deg(rad):
    return (np.degrees(rad) + 180) % 360 - 180


def plot_intensidades(df, tau):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].hist(df["intensity"], bins=80, color="#4C72B0",
                 edgecolor="white", alpha=0.85)
    axes[0].axvline(tau, color="crimson", lw=2, ls="--",
                    label=f"tau = {tau:.1f}")
    axes[0].set_title("Distribucion de intensidades")
    axes[0].set_xlabel("Intensidad"); axes[0].set_ylabel("Frecuencia")
    axes[0].legend()

    sc = axes[1].scatter(df["x"], df["y"], c=df["intensity"],
                         cmap="plasma", s=4, alpha=0.7)
    plt.colorbar(sc, ax=axes[1], label="Intensidad")
    axes[1].set_title("Vista XY - Color por intensidad")
    axes[1].set_xlabel("x (m)"); axes[1].set_ylabel("y (m)")
    axes[1].set_aspect("equal")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_intensidades.png"), dpi=130, bbox_inches="tight")
    plt.show()
    print("[fig1_intensidades.png]")


def plot_inercia(historial):
    plt.figure(figsize=(8, 4))
    plt.plot(historial, "o-", color="#E63946", lw=2, ms=4, label="Inercia J_km")
    plt.xlabel("Iteracion")
    plt.ylabel("Inercia")
    plt.title("Convergencia de K-Means")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_kmeans_convergencia.png"), dpi=130, bbox_inches="tight")
    plt.show()
    print("[fig2_kmeans_convergencia.png]")


def plot_convergencia_opt(historial):
    plt.figure(figsize=(8, 4))
    plt.plot(historial, "o-", color="#2A9D8F", lw=2, ms=4, label="J")
    plt.xlabel("Iteracion")
    plt.ylabel("Costo")
    plt.title("Descenso de Gradiente")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_convergencia_opt.png"), dpi=130, bbox_inches="tight")
    plt.show()
    print("[fig4_convergencia_opt.png]")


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
    ax1.set_title("K-Means - Vista XY"); ax1.set_xlabel("x"); ax1.set_ylabel("y")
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
    ax2.set_title("K-Means - Vista 3D")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_kmeans_3d.png"), dpi=130, bbox_inches="tight")
    plt.show()
    print("[fig3_kmeans_3d.png]")


def plot_calibracion(c_obs, c_ref, angulos_opt):
    R = R_total(*angulos_opt)
    c_rot = (R @ c_obs.T).T

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colores = ["#E63946", "#2A9D8F", "#F4A261"]

    for ax, titulo, pts in zip(axes,
                               ["Antes de calibracion", "Despues de calibracion"],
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

    err_antes = costo_j(np.zeros(3), c_obs, c_ref)
    err_despues = costo_j(angulos_opt, c_obs, c_ref)
    fig.suptitle(
        f"J antes={err_antes:.4f} -> J despues={err_despues:.4f}",
        fontsize=12, y=1.01
    )
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_calibracion.png"), dpi=130, bbox_inches="tight")
    plt.show()
    print("[fig5_calibracion.png]")


def plot_no_convex(c_obs, c_ref):
    phi = np.linspace(-np.pi, np.pi, 120)
    psi = np.linspace(-np.pi, np.pi, 120)
    PHI, PSI = np.meshgrid(phi, psi)
    J = np.array([[costo_j([p, 0.0, s], c_obs, c_ref) for s in psi] for p in phi])

    fig = plt.figure(figsize=(13, 5))

    ax1 = fig.add_subplot(121)
    hm = ax1.contourf(np.degrees(PHI), np.degrees(PSI), J, levels=40, cmap="viridis")
    fig.colorbar(hm, ax=ax1)
    ax1.set_title("J(phi, psi) con theta=0")
    ax1.set_xlabel("phi (deg)")
    ax1.set_ylabel("psi (deg)")

    ax2 = fig.add_subplot(122, projection="3d")
    ax2.plot_surface(np.degrees(PHI), np.degrees(PSI), J, cmap="viridis", alpha=0.85, linewidth=0)
    ax2.set_title("J(phi,psi) - superficie no convexa")
    ax2.set_xlabel("phi (deg)")
    ax2.set_ylabel("psi (deg)")
    ax2.set_zlabel("J")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_no_convexidad.png"), dpi=130, bbox_inches="tight")
    plt.show()
    print("[fig6_no_convexidad.png]")



if __name__ == "__main__":
    main()