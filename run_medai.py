import os
os.environ["MPLBACKEND"] = "Agg"
os.environ["DGLBACKEND"] = "pytorch"

import json
import time
import torch
from predict_prescription import MedAIConflictEngine


def main():
    t0 = time.perf_counter()
    engine = MedAIConflictEngine()
    load_sec = time.perf_counter() - t0

    print("============================================================")
    print("MEDAI HYBRID NEURO-SYMBOLIC ENGINE (STANDALONE PORTABLE RUN)")
    print("============================================================")
    print("Bundle Dir    :", engine.base_dir)
    print("Neural Status :", engine.neural_status)
    print(f"Load Time     : {load_sec:.2f} s")
    if torch.cuda.is_available():
        print("GPU Device    :", torch.cuda.get_device_name(0))
    print("============================================================")

    scenarios = [
        (
            "1. MULTI-DRUG + DISEASE + ALLERGY + PREGNANCY",
            [
                {"name": "Warfarin", "hour": 8},
                {"name": "Ibuprofen", "hour": 8},
                {"name": "Amoxicillin", "hour": 12},
            ],
            {
                "age": 29,
                "is_pregnant": True,
                "is_breastfeeding": False,
                "diseases": ["peptic ulcer"],
                "allergies": ["Penicillin"],
            },
        ),
        (
            "2. BREASTFEEDING / LACTATION (AGE 30)",
            [
                {"name": "Methotrexate", "hour": 8},
                {"name": "Amiodarone", "hour": 8},
                {"name": "Warfarin", "hour": 8},
            ],
            {"age": 30, "is_breastfeeding": True},
        ),
        (
            "3. PEDIATRIC (AGE 7)",
            [
                {"name": "Ciprofloxacin", "hour": 8},
                {"name": "Doxycycline", "hour": 8},
                {"name": "Ibuprofen", "hour": 8},
            ],
            {"age": 7},
        ),
        (
            "4. GERIATRIC (AGE 74) + RED-LINE + OUT-OF-GRAPH FALLBACK",
            [
                {"name": "Sildenafil", "hour": 20},
                {"name": "Nitroglycerin", "hour": 20},
                {"name": "Aspirin", "hour": 8},
                {"name": "Warfarin", "hour": 8},
                {"name": "Diphenhydramine", "hour": 22},
            ],
            {"age": 74, "allergies": ["Aspirin"]},
        ),
    ]

    for title, rx, profile in scenarios:
        ts = time.perf_counter()
        report = engine.evaluate_prescription(rx, profile)
        ms = (time.perf_counter() - ts) * 1000.0
        print(f"\n=== {title} | {ms:.1f} ms ===")
        print(json.dumps(report, indent=2))

    print("\n=== 5A. PHARMACIST ALTERNATIVE (SAFE SWAP) ===")
    print(json.dumps(
        engine.verify_pharmacist_alternative(
            original_drug="Azithromycin",
            suggested_alternative="Clarithromycin",
            co_prescribed_drugs=[],
            patient_profile={"allergies": ["Penicillin"], "age": 35},
        ),
        indent=2,
    ))

    print("\n=== 5B. PHARMACIST ALTERNATIVE (UNSAFE SWAP WITH CO-DRUG DDI) ===")
    print(json.dumps(
        engine.verify_pharmacist_alternative(
            original_drug="Azithromycin",
            suggested_alternative="Clarithromycin",
            co_prescribed_drugs=[{"name": "Simvastatin", "hour": 20}],
            patient_profile={"age": 55},
        ),
        indent=2,
    ))


if __name__ == "__main__":
    main()
