
import pandas as pd

# Charger les données
trajets = pd.read_csv("data/processed/trajets_propres.csv")
clusters = pd.read_csv("resultats/questions/q7_stations_clusters.csv")

# Extraire l'heure
trajets["heure"] = pd.to_numeric(trajets["heure"], errors="coerce")

# Associer les clusters aux stations de départ
departs = trajets.merge(
    clusters[["station_id", "Cluster"]],
    left_on="station_depart",
    right_on="station_id"
)

# Compter les départs par cluster et par heure
departs = departs.groupby(["Cluster", "heure"]).size()

# Associer les clusters aux stations d'arrivée
arrivees = trajets.merge(
    clusters[["station_id", "Cluster"]],
    left_on="station_arrivee",
    right_on="station_id"
)

# Compter les arrivées par cluster et par heure
arrivees = arrivees.groupby(["Cluster", "heure"]).size()

# Calculer le solde : arrivées - départs
resultats = pd.concat(
    [arrivees.rename("arrivees"), departs.rename("departs")],
    axis=1
).fillna(0)

resultats["solde"] = resultats["arrivees"] - resultats["departs"]

print("\nSOLDE PAR CLUSTER ET PAR HEURE")
print(resultats)

print("\nHEURES AVEC LE PLUS GRAND DESEQUILIBRE")
print(resultats.loc[resultats.groupby(level=0)["solde"].apply(
    lambda x: x.abs().idxmax()
)])



import matplotlib.pyplot as plt

# Préparer les données pour le graphique
tableau = resultats.reset_index()

# Créer un graphique pour chaque cluster
for cluster in sorted(tableau["Cluster"].unique()):
    donnees = tableau[tableau["Cluster"] == cluster]

    plt.figure(figsize=(9, 5))

    plt.plot(donnees["heure"], donnees["departs"],
             marker="o", label="Départs")

    plt.plot(donnees["heure"], donnees["arrivees"],
             marker="o", label="Arrivées")

    plt.title(f"Départs et arrivées - Cluster {cluster}")
    plt.xlabel("Heure")
    plt.ylabel("Nombre de trajets")
    plt.xticks(range(24))
    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.savefig(f"resultats/questions/q8_cluster_{cluster}.png")
    plt.show()
