from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RESULTATS = Path(__file__).resolve().parents[1] / "resultats"
JOURS = {"lun": "Lun.", "mar": "Mar.", "mer": "Mer.", "jeu": "Jeu.",
         "ven": "Ven.", "sam": "Sam.", "dim": "Dim."}


def main():
    resultats = pd.read_csv(RESULTATS / "resultats_q4.csv").set_index("jour").loc[list(JOURS)]
    positions = range(len(resultats))
    largeur = 0.36
    figure, axe = plt.subplots(figsize=(10, 5.5), layout="constrained")

    # Mettre en évidence les deux jours étudiés dans la Q4.
    axe.axvspan(4.5, 6.5, color="#fff0df", label="Week-end")
    observes = axe.bar([x - largeur / 2 for x in positions], resultats["departs_observes"],
                       largeur, label="Observés", color="#174b77")
    prevus = axe.bar([x + largeur / 2 for x in positions], resultats["departs_estimes"],
                     largeur, label="Prévus", color="#b64b21")

    for barres in (observes, prevus):
        valeurs = [f"{v:g}".replace(".", ",") for v in barres.datavalues]
        axe.bar_label(barres, labels=valeurs, padding=4)

    axe.set_title("Départs à 8 h — observations et prévisions", loc="left", pad=14)
    axe.set_ylabel("Nombre de départs")
    axe.set_xticks(positions, list(JOURS.values()))
    axe.set_xlim(-0.5, 6.5)
    axe.set_ylim(0, 16)
    axe.set_axisbelow(True)
    axe.grid(axis="y", alpha=0.25)
    axe.legend(loc="upper left", ncol=3, frameon=False)
    figure.savefig(RESULTATS / "departs_q4_observes_prevus.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
