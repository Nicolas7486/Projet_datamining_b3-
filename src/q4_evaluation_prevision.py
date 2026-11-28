import sys

import pandas as pd

from q3_prevision_departs import DONNEES, JOURS, estimer_departs


def evaluer_prevision(trajets, stations):
    lignes = []
    for jour in JOURS:
        # Retirer ce jour du calcul du total et des parts par station.
        jour_test = trajets["jour"].eq(jour)
        previsions, totaux_entrainement = estimer_departs(trajets.loc[~jour_test], stations, jour)
        observations = trajets.loc[jour_test & trajets["heure"].eq(8), "station_depart"]
        observes = previsions["station_id"].map(observations.value_counts()).fillna(0)
        estimes = previsions["departs_estimes_8h"]
        total_observe = len(observations)
        total_estime = estimes.sum()

        lignes.append({
            "jour": jour,
            "departs_observes": total_observe,
            "departs_estimes": total_estime,
            "erreur_absolue_reseau": abs(total_estime - total_observe),
            "erreur_absolue_moyenne_globale": abs(totaux_entrainement.mean() - total_observe),
            "erreur_absolue_moyenne_par_station": (estimes - observes).abs().mean(),
            "stations_actives_estimees_a_zero": (observes.gt(0) & estimes.eq(0)).sum(),
            "stations_actives_observees": observes.gt(0).sum(),
        })

    return pd.DataFrame(lignes)


def main():
    trajets = pd.read_csv(DONNEES / "trajets_propres.csv")
    stations = pd.read_csv(DONNEES / "stations_propres.csv")
    evaluer_prevision(trajets, stations).to_csv(sys.stdout, index=False, float_format="%.4f", lineterminator="\n")


if __name__ == "__main__":
    main()
