import glob
import os
import random

import cv2
import numpy as np
import pandas as pd

MARIME_YOLO = 640
MARIME_YOLO_SEG = 1024

MODEL_YOLO = "results/yolo/celule/weights/best.pt"
MODEL_YOLO_SEG = "results/yolo_seg/celule/weights/best.pt"

CLASE = {
    "Superficial-Intermediate": 0,
    "Parabasal": 0,
    "Metaplastic": 0,
    "Koilocytotic": 1,
    "Dyskeratotic": 1,
}


def gaseste_poze_mari(radacina="data/sipakmed"):
    poze = []
    vazute = set()
    for folder_cropped in glob.glob(os.path.join(radacina, "**", "CROPPED"), recursive=True):
        if "__MACOSX" in folder_cropped:
            continue
        folder = os.path.dirname(folder_cropped)
        clasa = os.path.basename(folder).replace("im_", "")
        if clasa not in CLASE:
            continue
        for cale in glob.glob(os.path.join(folder, "*.bmp")):
            nume = os.path.basename(cale).replace(".bmp", "")
            if nume.isdigit():
                grup = "sipakmed_" + clasa + "_" + nume
                if grup not in vazute:
                    vazute.add(grup)
                    poze.append((cale, clasa, nume, grup))
    poze.sort()
    return poze


def genereaza_splituri_automat(cale_csv="splits/all.csv", seed=42):
    poze = gaseste_poze_mari()
    if not poze:
        raise FileNotFoundError(
            "Nu am gasit poze in 'data/sipakmed'"
        )

    pe_clasa = {}
    for cale, clasa, nume, grup in poze:
        pe_clasa.setdefault(clasa, []).append((cale, clasa, nume, grup))

    rng = random.Random(seed)
    randuri = []
    split_grup = {}

    for clasa, lista in sorted(pe_clasa.items()):
        rng.shuffle(lista)
        n = len(lista)
        n_train = int(round(0.70 * n))
        n_val = int(round(0.15 * n))

        for idx, (cale, cl, nume, grup) in enumerate(lista):
            if idx < n_train:
                sp = "train"
            elif idx < n_train + n_val:
                sp = "val"
            else:
                sp = "test"
            split_grup[grup] = sp
            randuri.append({
                "path": cale,
                "dataset": "sipakmed",
                "class_name": cl,
                "label": CLASE[cl],
                "group": grup,
                "split": sp,
            })

    os.makedirs(os.path.dirname(cale_csv), exist_ok=True)
    pd.DataFrame(randuri).to_csv(cale_csv, index=False)
    return split_grup


def citeste_splituri(cale_csv="splits/all.csv"):
    # pentru fiecare grup (poza de lama) aflam daca e in train, val sau test
    if not os.path.exists(cale_csv):
        return genereaza_splituri_automat(cale_csv)

    tabel = pd.read_csv(cale_csv)
    split_grup = {}
    for _, rand in tabel.iterrows():
        if rand["dataset"] == "sipakmed":
            split_grup[rand["group"]] = rand["split"]
    return split_grup


def citeste_contur(cale_dat):
    with open(cale_dat) as f:
        text = f.read()
    numere = [float(x) for x in text.replace(",", " ").split()]
    return np.array(numere, dtype=np.float32).reshape(-1, 2)


def contururi_din_poza(cale_poza):
    baza = cale_poza.replace(".bmp", "")
    contururi = []
    for cale_dat in sorted(glob.glob(baza + "_cyt*.dat")):
        numar = int(cale_dat.split("_cyt")[-1].replace(".dat", ""))
        contururi.append((numar, citeste_contur(cale_dat)))
    return contururi


def cutie_din_contur(contur):
    # cel mai mic dreptunghi care cuprinde tot conturul
    x1 = float(contur[:, 0].min())
    y1 = float(contur[:, 1].min())
    x2 = float(contur[:, 0].max())
    y2 = float(contur[:, 1].max())
    return [x1, y1, x2, y2]


def iou(a, b):
    # cat de mult se suprapun doua dreptunghiuri: 1 = identice, 0 = deloc
    latime = min(a[2], b[2]) - max(a[0], b[0])
    inaltime = min(a[3], b[3]) - max(a[1], b[1])
    if latime <= 0 or inaltime <= 0:
        return 0.0
    comun = latime * inaltime
    aria_a = (a[2] - a[0]) * (a[3] - a[1])
    aria_b = (b[2] - b[0]) * (b[3] - b[1])
    return comun / (aria_a + aria_b - comun)


def decupeaza(poza, cutie, margine=0.12):
    # taiem celula din poza mare, cu putin spatiu in jur (margine 0.12 = 12% pe fiecare parte)
    inaltime, latime = poza.shape[:2]
    x1, y1, x2, y2 = cutie
    plus_x = (x2 - x1) * margine
    plus_y = (y2 - y1) * margine

    x1 = int(max(0, x1 - plus_x))
    y1 = int(max(0, y1 - plus_y))
    x2 = int(min(latime, x2 + plus_x))
    y2 = int(min(inaltime, y2 + plus_y))

    return poza[y1:y2, x1:x2]


def decupeaza_cu_masca(poza, contur, margine=0.12):
    # izoleaza strict celula dupa poligonul exact, punand fundal negru in afara ei
    masca = np.zeros(poza.shape[:2], dtype=np.uint8)
    cv2.fillPoly(masca, [contur.astype(np.int32)], 255)
    poza_izolata = cv2.bitwise_and(poza, poza, mask=masca)
    cutie = cutie_din_contur(contur)
    return decupeaza(poza_izolata, cutie, margine)


def gaseste_celule(model, poza, incredere=0.18, iou_nms=0.65, imgsz=MARIME_YOLO_SEG):
    rezultat = model.predict(
        poza,
        conf=incredere,
        iou=iou_nms,
        imgsz=imgsz,
        retina_masks=True,
        verbose=False,
    )[0]

    cutii = rezultat.boxes.xyxy.cpu().numpy().tolist()
    scoruri = rezultat.boxes.conf.cpu().numpy().tolist()
    poligoane = rezultat.masks.xy if rezultat.masks is not None else [None] * len(cutii)

    celule = []
    for cutie, scor, poli in zip(cutii, scoruri, poligoane):
        x1, y1, x2, y2 = cutie
        if x2 - x1 < 20 or y2 - y1 < 20:
            continue
        celule.append((cutie, scor, poli))
    return celule
