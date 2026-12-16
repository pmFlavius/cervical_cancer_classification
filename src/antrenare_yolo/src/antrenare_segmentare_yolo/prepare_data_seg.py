import os
import shutil

import cv2
import numpy as np

from utils import citeste_splituri, gaseste_poze_mari, contururi_din_poza

FOLDER_YOLO_SEG = "data/yolo_sipakmed_seg"


def pregateste():
    split_grup = citeste_splituri()

    for split in ["train", "val", "test"]:
        os.makedirs(f"{FOLDER_YOLO_SEG}/images/{split}", exist_ok=True)
        os.makedirs(f"{FOLDER_YOLO_SEG}/labels/{split}", exist_ok=True)
    os.makedirs(f"{FOLDER_YOLO_SEG}/preview", exist_ok=True)

    nr_poze = {"train": 0, "val": 0, "test": 0}
    nr_celule = {"train": 0, "val": 0, "test": 0}
    margini = []

    for cale, clasa, nume, grup in gaseste_poze_mari():
        if grup not in split_grup:
            continue
        split = split_grup[grup]
        contururi = contururi_din_poza(cale)
        if not contururi:
            continue

        poza = cv2.imread(cale)
        if poza is None:
            continue
        inaltime, latime = poza.shape[:2]
        nume_nou = f"{clasa}_{nume}"

        destinatie = f"{FOLDER_YOLO_SEG}/images/{split}/{nume_nou}.bmp"
        if not os.path.exists(destinatie):
            try:
                os.link(cale, destinatie)
            except OSError:
                shutil.copy(cale, destinatie)

        randuri = []
        for numar, contur in contururi:
            if len(contur) < 3:
                continue

            xs = np.clip(contur[:, 0] / latime, 0.0, 1.0)
            ys = np.clip(contur[:, 1] / inaltime, 0.0, 1.0)
            puncte = " ".join(f"{x:.6f} {y:.6f}" for x, y in zip(xs, ys))
            randuri.append(f"0 {puncte}")

            crop_path = os.path.join(
                os.path.dirname(cale), "CROPPED", f"{nume}_{str(numar).zfill(2)}.bmp"
            )
            crop = cv2.imread(crop_path)
            if crop is not None:
                latime_contur = float(contur[:, 0].max() - contur[:, 0].min())
                if latime_contur > 0:
                    margini.append((crop.shape[1] / latime_contur - 1) / 2)

        if not randuri:
            continue

        with open(f"{FOLDER_YOLO_SEG}/labels/{split}/{nume_nou}.txt", "w") as f:
            f.write("\n".join(randuri) + "\n")

        if sum(nr_poze.values()) < 10:
            viz = poza.copy()
            for _, contur in contururi:
                cv2.polylines(viz, [contur.astype(np.int32)], True, (0, 255, 0), 3)
            cv2.imwrite(f"{FOLDER_YOLO_SEG}/preview/{nume_nou}.jpg", cv2.resize(viz, (1024, 768)))

        nr_poze[split] += 1
        nr_celule[split] += len(randuri)

    if nr_poze["train"] == 0:
        raise RuntimeError("Nu am gasit poze cu contururi in data/sipakmed!")

    with open(f"{FOLDER_YOLO_SEG}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(FOLDER_YOLO_SEG)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write("names:\n")
        f.write("  0: cell\n")

    print("Gata! Setul YOLO-seg este in:", FOLDER_YOLO_SEG)
    for split in ["train", "val", "test"]:
        print(f"  {split}: {nr_poze[split]} poze, {nr_celule[split]} celule (poligoane)")
    print("Poze de verificare in:", f"{FOLDER_YOLO_SEG}/preview")

    if margini:
        print(
            "Marginea mediana a decupajelor originale CROPPED:",
            round(float(np.median(margini)), 2),
        )


if __name__ == "__main__":
    pregateste()
