
import pandas as pd
import matplotlib.pyplot as plt

# Chargement des données
stations = pd.read_csv("data/processed/stations_propres.csv")
trajets = pd.read_csv("data/processed/trajets_propres.csv")

# Compter les départs et les arrivées par station
departs = trajets["station_depart"].value_counts()
arrivees = trajets["station_arrivee"].value_counts()

# Ajout des nombres aux stations
stations["nb_depart"] = stations["station_id"].map(departs).fillna(0)
stations["nb_arrivee"] = stations["station_id"].map(arrivees).fillna(0)

# Création de la carte
plt.figure(figsize=(10, 7))

plt.scatter(
    stations["longitude_km"],
    stations["latitude_km"],
    s=stations["nb_depart"] * 15 + 20,
    c=stations["nb_depart"],
    cmap="Blues",
    alpha=0.7,
    label="Stations : départs"
)

plt.colorbar(label="Nombre de départs")
plt.title("Carte des départs par station")
plt.xlabel("Longitude (km)")
plt.ylabel("Latitude (km)")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("resultats/questions/q9_carte_stations.png")
plt.show()

# Affichage des stations les plus utilisées
print("\nTOP 10 DES STATIONS DE DEPART")
print(stations.nlargest(10, "nb_depart")[
    ["station_id", "type_quartier", "nb_depart", "nb_arrivee"]
])

print("\nTOP 10 DES STATIONS D'ARRIVEE")
print(stations.nlargest(10, "nb_arrivee")[
    ["station_id", "type_quartier", "nb_depart", "nb_arrivee"]
])

# Carte des arrivées
plt.figure(figsize=(10, 7))

plt.scatter(
    stations["longitude_km"],
    stations["latitude_km"],
    s=stations["nb_arrivee"] * 15 + 20,
    c=stations["nb_arrivee"],
    cmap="Oranges",
    alpha=0.7
)

plt.colorbar(label="Nombre d'arrivées")
plt.title("Carte des arrivées par station")
plt.xlabel("Longitude (km)")
plt.ylabel("Latitude (km)")
plt.grid()
plt.tight_layout()

plt.savefig("resultats/questions/q9_carte_arrivees.png")
plt.show()

# Comparaison de la demande et le nombre de stations par quartier

nb_stations = stations.groupby("type_quartier").size()

flux_depart = trajets["quartier_depart"].value_counts()
flux_arrivee = trajets["quartier_arrivee"].value_counts()

comparaison = pd.DataFrame({
    "stations": nb_stations,
    "departs": flux_depart,
    "arrivees": flux_arrivee
}).fillna(0)

comparaison["total_flux"] = (
    comparaison["departs"] + comparaison["arrivees"]
)

comparaison["flux_par_station"] = (
    comparaison["total_flux"] / comparaison["stations"]
)

print("\nCOMPARAISON PAR QUARTIER")
print(comparaison.round(2))

comparaison.to_csv(
    "resultats/questions/q9_comparaison_quartiers.csv"
)
