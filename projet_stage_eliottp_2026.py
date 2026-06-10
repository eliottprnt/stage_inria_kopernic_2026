import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ruptures as rpt
from scipy.stats import genextreme

# =====================================================================
# 1. CHARGEMENT
# =====================================================================
df = pd.read_csv("PX4-RTDataExternalMethod.csv")
df.columns = df.columns.str.strip()
df["task_name"] = df["task_name"].astype(str).str.strip()

task_name = "ekf2"
if task_name not in df["task_name"].values:
    task_name = df["task_name"].value_counts().index[0]
    print(f"⚠️ 'ekf2' non trouvé. Analyse de la tâche : '{task_name}'")

sub_df = df[df["task_name"] == task_name]
signal = sub_df["execution_time"].to_numpy()

# Limite optionnelle pour la lisibilité
signal = signal[:5000]
print(f"▶️ Analyse de la tâche '{task_name}' : {len(signal)} exécutions.")

if len(signal) > 100:
    # =====================================================================
    # 2. SEGMENTATION PAR RUPTURES
    # =====================================================================
    algo = rpt.Pelt(model="rbf").fit(signal)
    result = algo.predict(pen=10)

    fig, ax = rpt.display(signal, result)
    plt.title(f"Segmentation des phases d'exécution : '{task_name}'")
    plt.xlabel("Occurrences (Chronologique)")
    plt.ylabel("Temps d'exécution (µs)")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.savefig("ruptures_px4rt.png", dpi=300, bbox_inches="tight")
    plt.show()

    # =====================================================================
    # 3. THÉORIE DES VALEURS EXTRÊMES
    # =====================================================================
    # On définit une taille de bloc (ex: des fenêtres de 50 exécutions de la tâche)
    taille_bloc = 50
    nombre_blocs = len(signal) // taille_bloc
    
    # Extraction stricte des maxima de chaque bloc
    maxima_blocs = []
    for i in range(nombre_blocs):
        bloc = signal[i * taille_bloc : (i + 1) * taille_bloc]
        maxima_blocs.append(np.max(bloc))
    maxima_blocs = np.array(maxima_blocs)
    
    print(f"📌 EVT : Extraction de {len(maxima_blocs)} maxima (taille de bloc = {taille_bloc}).")

    # Ajustement de la loi GEV UNIQUEMENT sur la série des maxima
    shape, loc, scale = genextreme.fit(maxima_blocs)
    
    # Calcul du WCET statistique (Probabilité de dépassement cible : 10^-4)
    wcet_stat = genextreme.ppf(1 - 1e-9, shape, loc, scale)
    
    print("-" * 40)
    print(f"📊 RÉSULTATS RIGOUREUX POUR LA TÂCHE '{task_name}' :")
    print(f"   - Pire cas mesuré en vol (Brut) : {max(signal)} µs")
    print(f"   - Pire cas statistique (GEV BM) : {wcet_stat:.2f} µs")
    print("-" * 40)

    # =====================================================================
    # 4. GRAPHIQUE EVT
    # =====================================================================
    plt.figure(figsize=(9, 5))
    
    # L'histogramme affiche maintenant la distribution des MAXIMA, pas du signal global
    plt.hist(maxima_blocs, bins=15, density=True, alpha=0.6, color="g", label="Maxima par blocs")
    
    # Tracé de la courbe GEV ajustée aux maxima
    x = np.linspace(min(maxima_blocs) * 0.8, max(maxima_blocs) * 1.3, 300)
    plt.plot(x, genextreme.pdf(x, shape, loc, scale), "r-", lw=2, label="Loi GEV (Ajustée)")
    
    # Ligne du WCET
    plt.axvline(wcet_stat, color="blue", linestyle="--", lw=1.5, label=f"WCET estimé ({wcet_stat:.1f} µs)")
    
    # Ajout du pire cas brut pour comparaison visuelle
    plt.axvline(max(signal), color="orange", linestyle=":", lw=1.5, label=f"Max observé ({max(signal)} µs)")

    plt.title(f"Analyse EVT (Block Maxima) sur la tâche '{task_name}'")
    plt.xlabel("Temps d'exécution (µs)")
    plt.ylabel("Densité des maxima")
    plt.legend()
    plt.grid(axis="both", linestyle=":", alpha=0.5)
    plt.savefig("evt_px4rt_corrige.png", dpi=300, bbox_inches="tight")
    plt.show()

else:
    print("❌ Pas assez d'occurrences pour cette tâche.")