from __future__ import annotations
import argparse
import logging
from src.dataset_loader import DatasetLoader
from src.feature_extraction import FeatureExtractor
from src.train_ml import train_ml
from src.train_dl import train_dl
from src.evaluate import evaluate_saved_model
from src.config import METADATA_CSV, FEATURES_CSV

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

def main():
    parser = argparse.ArgumentParser(description="Speech-Based Stress Detection Pipeline")
    parser.add_argument("command", choices=["metadata", "features", "train_ml", "train_dl", "evaluate", "all"])
    args = parser.parse_args()
    if args.command in {"metadata", "all"}:
        DatasetLoader().create_metadata(METADATA_CSV)
    if args.command in {"features", "all"}:
        FeatureExtractor().build_features_csv(METADATA_CSV, FEATURES_CSV)
    if args.command in {"train_ml", "all"}:
        name, results = train_ml(FEATURES_CSV)
        print("Best ML model:", name); print(results)
    if args.command in {"train_dl", "all"}:
        print(train_dl(FEATURES_CSV))
    if args.command in {"evaluate", "all"}:
        print(evaluate_saved_model(FEATURES_CSV))

if __name__ == "__main__":
    main()
