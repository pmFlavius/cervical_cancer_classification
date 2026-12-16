import glob
import os

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from utils import (
    MARIME_YOLO_SEG,
    MODEL_YOLO_SEG,
    decupeaza,
    decupeaza_cu_masca,
    gaseste_celule,
)

MODEL = MODEL_YOLO_SEG
SURSA = "data/yolo_sipakmed_seg/images/test"   
IESIRE = "results/crops_seg"
INCREDERE = 0.18
IOU_NMS = 0.65
MARGINE = 0.12
FOLOSESTE_MASCA = False  # False = crop dreptunghiular ; True = izolare pe fundal negru


def ruleaza(sursa=SURSA, iesire=IESIRE):
    os.makedirs(f"{iesire}/cells", exist_ok=True)
    os.makedirs(f"{iesire}/vis", exist_ok=True)

    model = YOLO(MODEL)
    poze = sorted(
        glob.glob(f"{sursa}/*.bmp")
        + glob.glob(f"{sursa}/*.png")
        + glob.glob(f"{sursa}/*.jpg")
        + glob.glob(f"{sursa}/*.jpeg")
    )
    tabel = []

    for cale in poze:
        poza = cv2.imread(cale)
        if poza is None:
            continue
        nume = os.path.splitext(os.path.basename(cale))[0]
        desen = poza.copy()

        celule = gaseste_celule(
            model, poza, incredere=INCREDERE, iou_nms=IOU_NMS, imgsz=MARIME_YOLO_SEG
        )

        gasite = 0
        for cutie, scor, poli in celule:
            x1, y1, x2, y2 = cutie
            if FOLOSESTE_MASCA and poli is not None and len(poli) >= 3:
                celula = decupeaza_cu_masca(poza, poli, MARGINE)
            else:
                celula = decupeaza(poza, cutie, MARGINE)

            if celula.size == 0:
                continue

            cale_celula = f"{iesire}/cells/{nume}_{str(gasite).zfill(2)}.png"
            cv2.imwrite(cale_celula, celula)

            tabel.append({
                "path": cale_celula,
                "image": os.path.basename(cale),
                "conf": round(float(scor), 3),
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
            })

            if poli is not None and len(poli) >= 3:
                cv2.polylines(desen, [poli.astype(np.int32)], True, (0, 255, 0), 3)
            else:
                cv2.rectangle(desen, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)

            cv2.putText(
                desen,
                f"{gasite} ({scor:.2f})",
                (int(x1), max(25, int(y1) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )
            gasite += 1

        cv2.imwrite(f"{iesire}/vis/{nume}.jpg", desen)
        print(f"{os.path.basename(cale)}: {gasite} celule")

    pd.DataFrame(tabel).to_csv(f"{iesire}/cells.csv", index=False)
    print(f"\nGata! {len(tabel)} celule salvate in {iesire}/cells")


if __name__ == "__main__":
    ruleaza()
