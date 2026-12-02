from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold, cross_val_predict


DONNEES = Path(__file__).resolve().parents[1] / "data" / "processed"
JOURS = ("lun", "mar", "mer", "jeu", "ven", "sam", "dim")


def compter_departs(trajets, stations):
    trajets = trajets.drop_duplicates()
    if trajets["trajet_id"].isna().any() or trajets["trajet_id"].duplicated().any():
        raise ValueError("Chaque trajet doit avoir un identifiant unique.")
    if stations[["station_id", "type_quartier"]].isna().any().any() or stations["station_id"].duplicated().any():
        raise ValueError("Les stations doivent avoir un identifiant unique et un type de quartier.")
    if not trajets["station_depart"].isin(stations["station_id"]).all() or not trajets["jour"].isin(JOURS).all():
        raise ValueError("Certains trajets ont une station de départ ou un jour invalide.")

    # Un couple absent des trajets correspond à zéro départ observé dans l'échantillon.
    grille = pd.MultiIndex.from_product([stations["station_id"], JOURS], names=["station_id", "jour"])
    departs = trajets.groupby(["station_depart", "jour"]).size().reindex(grille, fill_value=0)
    frequentation = departs.rename("departs").reset_index()
    frequentation = frequentation.merge(stations[["station_id", "type_quartier"]], on="station_id")
    return frequentation, trajets


def comparer_modeles(frequentation):
    variables = ["jour", "type_quartier"]
    cible = frequentation["departs"]
    # Toutes les lignes d'une station restent ensemble dans un même pli.
    plis = list(GroupKFold(n_splits=5).split(frequentation, cible, groups=frequentation["station_id"]))
    configurations = [
        ("Moyenne", DummyRegressor(), []),
        ("Jour seul", LinearRegression(), ["jour"]),
        ("Quartier seul", LinearRegression(), ["type_quartier"]),
        ("Jour et quartier", LinearRegression(), variables),
    ]
    scores = []
    for nom, modele, colonnes in configurations:
        x = pd.get_dummies(frequentation[colonnes or variables], drop_first=True, dtype=float)
        previsions = cross_val_predict(modele, x, cible, cv=plis).clip(min=0)
        scores.append({
            "modele": nom,
            "MAE": mean_absolute_error(cible, previsions),
            "RMSE": mean_squared_error(cible, previsions) ** 0.5,
        })
    return pd.DataFrame(scores).set_index("modele")


def main():
    stations = pd.read_csv(DONNEES / "stations_propres.csv")
    trajets = pd.read_csv(DONNEES / "trajets_propres.csv")
    frequentation, trajets = compter_departs(trajets, stations)
    par_quartier = frequentation.groupby("type_quartier").agg(
        stations=("station_id", "nunique"), departs=("departs", "sum")
    )
    par_quartier["departs_par_station"] = par_quartier["departs"] / par_quartier["stations"]

    print(f"{len(trajets)} départs pour {len(frequentation)} couples station-jour.")
    print("\nDéparts observés par catégorie de jour")
    print(frequentation.groupby("jour")["departs"].sum().reindex(JOURS).to_string())
    print("\nDéparts observés par type de quartier")
    print(par_quartier.sort_values("departs_par_station", ascending=False).round(2).to_string())
    print("\nPluie pour les départs observés (0 = non, 1 = oui)")
    print(trajets["pluie"].value_counts(dropna=False).sort_index().to_string())
    print("\nErreurs en validation croisée, en départs par couple station-jour")
    print(comparer_modeles(frequentation).round(4).to_string())


if __name__ == "__main__":
    main()
