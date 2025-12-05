import joblib
import os

MODEL_PATH = "model_stub/model.joblib"

def load_model(path=None):
    p = path or MODEL_PATH
    if not os.path.exists(p):
        raise FileNotFoundError(f"Model file not found: {p}")
    return joblib.load(p)

def features_to_vector(feats):
    return [
        feats["is_ip"],
        feats["is_punycode"],
        feats["path_len"],
        feats["subdomains"],
        feats["suspicious_tokens"],
        feats["has_at"],
        feats["whois_age_days"],
        feats["tls_not_after_days"]
    ]

def predict_proba(model, feats):
    vec = features_to_vector(feats)
    return float(model.predict_proba([vec])[0][1])
