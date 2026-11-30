import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Chargement des fichiers
stations = pd.read_csv("data/processed/stations_propres.csv")
trajets = pd.read_csv("data/processed/trajets_propres.csv")

print("Nombre de stations :", len(stations))
print("Nombre de trajets :", len(trajets))

# Calcul du nombre de départs et d'arrivées pour chaque station
departures = trajets["station_depart"].value_counts()
arrivals = trajets["station_arrivee"].value_counts()

stations["nb_depart"] = stations["station_id"].map(departures).fillna(0)
stations["nb_arrivee"] = stations["station_id"].map(arrivals).fillna(0)

# Choix des variables utilisées pour regrouper les stations
variables = [
    "capacite",
    "altitude_m",
    "interventions_mois",
    "nb_depart",
    "nb_arrivee"
]

X = stations[variables].fillna(stations[variables].median())

# Mise à la même échelle des variables
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Test de plusieurs nombres de groupes pour trouver le plus adapté
scores = {}

for k in range(2, 8):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, labels)
    scores[k] = score

    print(f"Pour {k} groupes, le score silhouette est : {score:.3f}")

k_optimal = max(scores, key=scores.get)

print("\nNombre de groupes retenu :", k_optimal)

# Regroupement final des stations
kmeans = KMeans(n_clusters=k_optimal, random_state=42, n_init=10)
stations["Cluster"] = kmeans.fit_predict(X_scaled)

# Calcul des caractéristiques moyennes de chaque groupe
profil = stations.groupby("Cluster").agg(
    nombre_stations=("station_id", "count"),
    capacite_moyenne=("capacite", "mean"),
    altitude_moyenne=("altitude_m", "mean"),
    interventions_moyennes=("interventions_mois", "mean"),
    departs_moyens=("nb_depart", "mean"),
    arrivees_moyennes=("nb_arrivee", "mean")
).round(2)

# Identification du type de quartier le plus fréquent dans chaque groupe
quartiers = stations.groupby("Cluster")["type_quartier"].agg(
    lambda x: x.mode().iloc[0] if not x.mode().empty else "Inconnu"
)

profil["quartier_dominant"] = quartiers

print("\nProfil des groupes de stations :")
print(profil.to_string())

# Sauvegarde des résultats
os.makedirs("resultats/questions", exist_ok=True)

stations.to_csv("resultats/questions/q7_stations_clusters.csv", index=False)
profil.to_csv("resultats/questions/q7_profils_clusters.csv")

pd.DataFrame(
    list(scores.items()),
    columns=["nombre_clusters", "silhouette"]
).to_csv("resultats/questions/q7_scores.csv", index=False)

# Affichage des groupes selon les départs et les arrivées
plt.figure(figsize=(9, 6))

plt.scatter(
    stations["nb_depart"],
    stations["nb_arrivee"],
    c=stations["Cluster"],
    cmap="viridis",
    s=60
)

plt.xlabel("Nombre de départs")
plt.ylabel("Nombre d'arrivées")
plt.title("Les différents types de stations City Cycle")
plt.colorbar(label="Groupe")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig("resultats/questions/q7_typologie.png", dpi=300)
plt.show()

print("\nAnalyse de la question 7 terminée !")
print("Nombre de groupes :", k_optimal)
print("Score silhouette :", round(scores[k_optimal], 3))
print("Les résultats sont enregistrés dans resultats/questions/")
