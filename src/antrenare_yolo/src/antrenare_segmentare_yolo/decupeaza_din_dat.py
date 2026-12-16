import os
import cv2

from utils import (
    gaseste_poze_mari,
    contururi_din_poza,
    cutie_din_contur,
    decupeaza,
    decupeaza_cu_masca,
)

FOLDER_IESIRE = "data/decupaje_automate"
MARGINE = 0.12        # spatiu in jurul celulei 
APLICA_MASCA = False  # False = dreptunghi ; True = fundal negru


def ruleaza():
    total = 0
    for cale, clasa, nume, grup in gaseste_poze_mari():
        contururi = contururi_din_poza(cale)
        if not contururi:
            continue

        poza = cv2.imread(cale)
        if poza is None:
            continue

        folder_clasa = os.path.join(FOLDER_IESIRE, clasa)
        os.makedirs(folder_clasa, exist_ok=True)

        for numar, contur in contururi:
            if len(contur) < 3:
                continue

            if APLICA_MASCA:
                crop = decupeaza_cu_masca(poza, contur, MARGINE)
            else:
                cutie = cutie_din_contur(contur)
                crop = decupeaza(poza, cutie, MARGINE)

            if crop.size == 0:
                continue

            cale_iesire = os.path.join(folder_clasa, f"{nume}_{str(numar).zfill(2)}.png")
            cv2.imwrite(cale_iesire, crop)
            total += 1

    print(f"Gata! Am decupat automat {total} celule in '{FOLDER_IESIRE}'.")


if __name__ == "__main__":
    ruleaza()
