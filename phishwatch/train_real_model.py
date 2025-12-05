# ======================================================================
#   TRAIN REAL PHISHING DETECTION MODEL - FINAL UPDATED VERSION
# ======================================================================
#
# OUTPUTS:
#   model_stub/model.joblib
#   model_stub/metadata.json
#
# REQUIREMENTS:
#   pip install pandas numpy lightgbm scikit-learn joblib requests python-whois
#
# DATA NEEDED:
#   data/openphish.txt          (auto-download if missing)
#   data/phishtank.txt          (optional)
#   data/tranco_top_domains.txt (benign list - REQUIRED)
#
# ======================================================================

import os
import sys
import time
import json
import requests
import hashlib
import argparse
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, roc_curve

import lightgbm as lgb

# Import your extractor
from src.core.extractor import extract_features, features_to_vector

# ----------------------------------------------------------------------
# PATHS
# ----------------------------------------------------------------------
ROOT = Path(".")
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

MODEL_DIR = ROOT / "model_stub"
MODEL_DIR.mkdir(exist_ok=True)

CACHE = ROOT / ".cache_features"
CACHE.mkdir(exist_ok=True)

OPENPHISH_URL = "https://openphish.com/feed.txt"

# ----------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------
def download_openphish(path: Path):
    """Download OpenPhish feed if not present"""
    try:
        print("[*] Downloading OpenPhish feed...")
        r = requests.get(OPENPHISH_URL, timeout=20)
        if r.status_code == 200 and r.text.strip():
            path.write_text(r.text, encoding="utf-8")
            print("[+] OpenPhish saved:", path)
            return True
    except Exception as e:
        print("[-] Failed to download OpenPhish:", e)
    return False


def load_file(path: Path):
    """Load newline-based URL file"""
    if not path.exists():
        return []
    return [
        x.strip()
        for x in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if x.strip()
    ]


def cache_extract(url):
    """Feature extractor with caching"""
    key = hashlib.sha1(url.encode()).hexdigest()
    f = CACHE / f"{key}.json"

    if f.exists():
        try:
            return json.loads(f.read_text())
        except:
            pass

    try:
        feats = extract_features(url)
    except:
        # fallback minimal features
        feats = {
            "is_ip": 0,
            "is_punycode": 0,
            "path_len": 0,
            "subdomains": 0,
            "suspicious_tokens": 0,
            "has_at": 0,
            "whois_age_days": -1,
            "tls_not_after_days": -999,
        }

    try:
        f.write_text(json.dumps(feats))
    except:
        pass

    return feats


def build_matrix(urls, threads=6):
    """Parallel feature extraction"""
    X = []
    print(f"[*] Extracting features ({threads} threads)...")

    with ThreadPoolExecutor(max_workers=threads) as exe:
        futures = {exe.submit(cache_extract, u): u for u in urls}
        for i, f in enumerate(as_completed(futures), 1):
            feats = f.result()
            X.append(features_to_vector(feats))
            if i % 500 == 0:
                print(f"    processed {i}/{len(urls)}")

    return np.array(X)


# ----------------------------------------------------------------------
# MAIN TRAINING
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-benign", type=int, default=200000)
    parser.add_argument("--target-fpr", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    op_file = DATA / "openphish.txt"
    pt_file = DATA / "phishtank.txt"
    benign_file = DATA / "tranco_top_domains.txt"

    # ensure OpenPhish exists
    if not op_file.exists():
        if not download_openphish(op_file):
            print("[!] Could not get OpenPhish. Add it manually:", op_file)
            sys.exit(1)

    # Load phishing samples
    phish_urls = load_file(op_file)
    if pt_file.exists():
        phish_urls += load_file(pt_file)

    phish_urls = list(set(phish_urls))
    print("[+] Loaded phishing URLs:", len(phish_urls))

    # Load benign dataset
    if not benign_file.exists():
        print("[!] Benign file missing:", benign_file)
        print("Download Tranco list and save as tranco_top_domains.txt")
        sys.exit(1)

    benign_domains = load_file(benign_file)
    benign_urls = [f"http://{d}" for d in benign_domains]

    if len(benign_urls) > args.max_benign:
        benign_urls = benign_urls[:args.max_benign]

    print("[+] Loaded benign URLs:", len(benign_urls))

    # Combine dataset
    urls = phish_urls + benign_urls
    labels = [1] * len(phish_urls) + [0] * len(benign_urls)

    print("[*] Total dataset size:", len(urls))

    # Extract features
    X = build_matrix(urls, threads=args.threads)
    y = np.array(labels)

    # Train-test split
    X_train, X_hold, y_train, y_hold = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # LightGBM model
    print("[*] Training LightGBM model...")
    model = lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.03,
        num_leaves=64,
        objective="binary",
        n_jobs=1,
        random_state=42,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_hold, y_hold)],
        early_stopping_rounds=50,
        verbose=50,
    )

    # Calibrate
    print("[*] Calibrating probabilities...")
    cal = CalibratedClassifierCV(model, method="isotonic", cv=3)
    cal.fit(X_train, y_train)

    # Evaluate
    probs = cal.predict_proba(X_hold)[:, 1]
    auc = roc_auc_score(y_hold, probs)
    print("[+] Holdout AUC:", auc)

    fpr, tpr, thr = roc_curve(y_hold, probs)
    candidates = [(t, fp) for t, fp in zip(thr, fpr) if fp <= args.target_fpr]

    if candidates:
        threshold = max(candidates)[0]
    else:
        threshold = 0.98
        print("[!] Could not reach target FPR; fallback threshold =", threshold)

    # Save model and metadata
    joblib.dump(cal, MODEL_DIR / "model.joblib")
    metadata = {
        "created": time.time(),
        "auc": auc,
        "chosen_threshold": float(threshold),
        "target_fpr": args.target_fpr,
        "feature_order": [
            "is_ip",
            "is_punycode",
            "path_len",
            "subdomains",
            "suspicious_tokens",
            "has_at",
            "whois_age_days",
            "tls_not_after_days",
        ],
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print("\n====================================================")
    print("[+] Training complete!")
    print("[+] Saved model     → model_stub/model.joblib")
    print("[+] Saved metadata  → model_stub/metadata.json")
    print("[+] Threshold used  →", threshold)
    print("====================================================")


# ----------------------------------------------------------------------
if __name__ == "__main__":
    main()
