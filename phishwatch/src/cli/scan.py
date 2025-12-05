#!/usr/bin/env python3
import argparse, json, csv, os, time
from datetime import datetime
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box
from src.core.extractor import extract_features
from src.core.model import load_model, predict_proba

console = Console()

def load_metadata(path="model_stub/metadata.json"):
    if os.path.exists(path):
        with open(path,"r") as f:
            return json.load(f)
    return {}

def format_pretty(url, features, score, threshold):
    label = "PHISHING" if score >= threshold else "LEGIT"
    color = "red" if label=="PHISHING" else "green"
    table = Table(box=box.SIMPLE)
    table.add_column("Feature", style="bold", no_wrap=True)
    table.add_column("Value")
    for k,v in features.items():
        table.add_row(k, str(v))
    panel = Panel(table, title=f"[{color}]{label}[/] • Score: {score:.4f}")
    return panel

def run_one(url, model, threshold, mode="pretty", save_json=None):
    features = extract_features(url)
    score = predict_proba(model, features)
    if mode=="json":
        out = {"url":url,"score":score,"threshold":threshold,"decision":("PHISHING" if score>=threshold else "LEGIT"),"features":features}
        text = json.dumps(out, indent=2)
        print(text)
    elif mode=="quiet":
        print("PHISHING" if score>=threshold else "LEGIT")
    elif mode=="verbose":
        print(f"URL: {url}\nScore: {score:.4f}\nThreshold: {threshold}\nDecision: {('PHISHING' if score>=threshold else 'LEGIT')}\nFeatures:")
        for k,v in features.items(): print(f"  {k}: {v}")
    else:  # pretty
        console.print(format_pretty(url, features, score, threshold))
    if save_json:
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump({"url":url,"score":score,"threshold":threshold,"features":features}, f, indent=2)

def run_bulk(csv_path, model, threshold, out_csv=None):
    import pandas as pd
    df = pd.read_csv(csv_path)
    if "url" not in df.columns:
        raise ValueError("CSV must have a column named 'url'")
    rows=[]
    for url in df["url"].astype(str).tolist():
        features = extract_features(url)
        score = predict_proba(model, features)
        decision = "PHISHING" if score>=threshold else "LEGIT"
        rows.append({"url":url,"score":score,"decision":decision, **features})
    out_df = pd.DataFrame(rows)
    if out_csv:
        out_df.to_csv(out_csv, index=False)
        print("Wrote", out_csv)
    else:
        print(out_df.to_csv(index=False))

def main():
    ap = argparse.ArgumentParser(description="PhishWatch CLI — professional scanner")
    ap.add_argument("url", nargs="?", help="URL to scan (omit for bulk mode)")
    ap.add_argument("--model", default=None, help="Path to model.joblib")
    ap.add_argument("--mode", choices=["pretty","json","quiet","verbose","bulk"], default="pretty")
    ap.add_argument("--threshold", type=float, default=None, help="Override threshold")
    ap.add_argument("--save-json", default=None, help="Save single-scan JSON to file")
    ap.add_argument("--bulk-csv", default=None, help="CSV file for bulk scanning (requires --mode bulk)")
    ap.add_argument("--out-csv", default=None, help="Output CSV path for bulk mode")
    args = ap.parse_args()

    model = load_model(args.model)
    meta = load_metadata()
    threshold = args.threshold if args.threshold is not None else meta.get("threshold", 0.5)

    if args.mode=="bulk":
        if not args.bulk_csv:
            raise SystemExit("Bulk mode requires --bulk-csv path")
        run_bulk(args.bulk_csv, model, threshold, out_csv=args.out_csv)
        return

    if not args.url:
        raise SystemExit("Please provide a URL or use --mode bulk with --bulk-csv")

    run_one(args.url, model, threshold, mode=args.mode, save_json=args.save_json)

if __name__=="__main__":
    main()
