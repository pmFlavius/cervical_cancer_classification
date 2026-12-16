import os

import cv2
import pandas as pd
from ultralytics import YOLO

from utils import (
    CLASE,
    MARIME_YOLO_SEG,
    MODEL_YOLO_SEG,
    citeste_splituri,
    contururi_din_poza,
    cutie_din_contur,
    decupeaza,
    gaseste_celule,
    gaseste_poze_mari,
    iou,
)

MODEL = MODEL_YOLO_SEG
INCREDERE = 0.18
IOU_NMS = 0.65
MARGINE = 0.12
IOU_MINIM = 0.5


def ruleaza():
    split_grup = citeste_splituri()
    model = YOLO(MODEL)
    os.makedirs("splits_yolo_seg", exist_ok=True)

    randuri = []
    gasite = {"train": 0, "val": 0, "test": 0}
    marcate = {"train": 0, "val": 0, "test": 0}

    for cale, clasa, nume, grup in gaseste_poze_mari():
        if grup not in split_grup:
            continue
        split = split_grup[grup]
        poza = cv2.imread(cale)
        if poza is None:
            continue

        cutii_medici = [cutie_din_contur(contur) for _, contur in contururi_din_poza(cale)]
        deja_folosite = []
        os.makedirs(f"data/yolo_seg_crops/{clasa}", exist_ok=True)

        detectii = gaseste_celule(
            model, poza, incredere=INCREDERE, iou_nms=IOU_NMS, imgsz=MARIME_YOLO_SEG
        )

        for i, (cutie, scor, _poli) in enumerate(detectii):
            cel_mai_bun_iou = 0.0
            potrivire = -1
            for j in range(len(cutii_medici)):
                if j in deja_folosite:
                    continue
                valoare = iou(cutie, cutii_medici[j])
                if valoare > cel_mai_bun_iou:
                    cel_mai_bun_iou = valoare
                    potrivire = j

            if cel_mai_bun_iou < IOU_MINIM:
                continue
            deja_folosite.append(potrivire)

            cale_celula = f"data/yolo_seg_crops/{clasa}/{nume}_{str(i).zfill(2)}.png"
            cv2.imwrite(cale_celula, decupeaza(poza, cutie, MARGINE))

            randuri.append({
                "path": cale_celula,
                "dataset": "sipakmed",
                "class_name": clasa,
                "label": CLASE[clasa],
                "group": grup,
                "split": split,
                "conf": round(float(scor), 3),
                "iou": round(float(cel_mai_bun_iou), 3),
            })

        gasite[split] += len(deja_folosite)
        marcate[split] += len(cutii_medici)

    if not randuri:
        print("Modelul nu a gasit nicio celula marcata. Verifica MODEL si INCREDERE.")
        return

    tabel = pd.DataFrame(randuri)
    tabel.to_csv("splits_yolo_seg/all.csv", index=False)
    for split in ["train", "val", "test"]:
        tabel[tabel["split"] == split].to_csv(f"splits_yolo_seg/{split}.csv", index=False)

    print("Cate din celulele marcate de medici a gasit noul model (Recall):")
    for split in ["train", "val", "test"]:
        if marcate[split] > 0:
            procent = round(100 * gasite[split] / marcate[split], 1)
            print(f"  {split}: {gasite[split]} din {marcate[split]} ({procent}%)")

    print("\nCelule pe split (0 = normal, 1 = anormal):")
    print(pd.crosstab(tabel["split"], tabel["label"], margins=True))
    print("\nSalvat in splits_yolo_seg/")


if __name__ == "__main__":
    ruleaza()
