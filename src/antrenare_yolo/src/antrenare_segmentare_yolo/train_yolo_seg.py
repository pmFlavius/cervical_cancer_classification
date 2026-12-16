import json
import os

import torch
from ultralytics import YOLO

from utils import MARIME_YOLO_SEG

MODEL = "yolo11s-seg.pt"   
EPOCI = 100                
BATCH = 4                  

DATE = "data/yolo_sipakmed_seg/data.yaml"
FOLDER_RULARE = os.path.abspath("results/yolo_seg/celule")
DEVICE = 0 if torch.cuda.is_available() else "cpu"


def antreneaza():
    model = YOLO(MODEL)

    model.train(
        data=DATE,
        imgsz=MARIME_YOLO_SEG,
        epochs=EPOCI,
        batch=BATCH,
        device=DEVICE,
        workers=2,
        patience=25,
        seed=42,
        project=os.path.dirname(FOLDER_RULARE),
        name=os.path.basename(FOLDER_RULARE),
        exist_ok=True,
        overlap_mask=False,  # pastreaza mastile separate cand celulele se suprapun
        fliplr=0.5,
        flipud=0.5,
        degrees=180,         # sigur la segmentare (roteste poligonul exact)
        scale=0.4,
        copy_paste=0.3,      # copiaza celule intre poze - creste mult recall-ul
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        cos_lr=True,
    )

    cel_mai_bun = YOLO(os.path.join(FOLDER_RULARE, "weights", "best.pt"))
    scoruri = {}
    for split in ["val", "test"]:
        r = cel_mai_bun.val(
            data=DATE,
            split=split,
            imgsz=MARIME_YOLO_SEG,
            batch=BATCH,
            device=DEVICE,
            project=FOLDER_RULARE,
            name="evaluare_" + split,
            exist_ok=True,
        )
        scoruri[split] = {
            "box_precision": round(float(r.box.mp), 4),
            "box_recall": round(float(r.box.mr), 4),
            "box_mAP50": round(float(r.box.map50), 4),
            "mask_precision": round(float(r.seg.mp), 4),
            "mask_recall": round(float(r.seg.mr), 4),
            "mask_mAP50": round(float(r.seg.map50), 4),
        }
        print(split, scoruri[split])

    with open(os.path.join(FOLDER_RULARE, "metrics.json"), "w") as f:
        json.dump(scoruri, f, indent=2)

    print("\nGata! Modelul antrenat este in:", os.path.join(FOLDER_RULARE, "weights", "best.pt"))


if __name__ == "__main__":
    antreneaza()
