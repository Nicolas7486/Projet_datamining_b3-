
import pandas as pd

stations = pd.read_csv("data/processed/stations_propres.csv")
trajets = pd.read_csv("data/processed/trajets_propres.csv")

resultats = pd.DataFrame({
    "stations": stations["type_quartier"].value_counts(),
    "departs": trajets["quartier_depart"].value_counts(),
    "arrivees": trajets["quartier_arrivee"].value_counts()
}).fillna(0)

resultats["total_flux"] = resultats["departs"] + resultats["arrivees"]
resultats["flux_par_station"] = resultats["total_flux"] / resultats["stations"]

resultats = resultats.round(2)

print(resultats)

resultats.to_csv("resultats/questions/q9_comparaison_quartiers.csv")
print("\nRésultats enregistrés !")
