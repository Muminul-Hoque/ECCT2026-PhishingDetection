"""
Step 1: Data Loading & Preprocessing
Run: python 01_load_data.py
"""
import pandas as pd
import numpy as np
import os, csv, sys, re, string
from config import *

csv.field_size_limit(sys.maxsize)

def read_csv_fallback(file_path):
    rows = []
    with open(file_path, "r", encoding="ISO-8859-1") as f:
        reader = csv.reader(f, delimiter=",", quotechar='"')
        for row in reader:
            rows.append(row)
    if rows:
        return pd.DataFrame(rows[1:], columns=rows[0])
    return pd.DataFrame()

def load_all_datasets():
    print("=" * 60)
    print("STEP 1: Loading and merging datasets")
    print("=" * 60)
    dfs = []
    for file in CSV_FILES:
        path = os.path.join(DATASET_DIR, file)
        if not os.path.exists(path):
            print(f"  ⚠️  Missing: {file}")
            continue
        try:
            if file in FALLBACK_FILES:
                df = read_csv_fallback(path)
            else:
                df = pd.read_csv(path, encoding="ISO-8859-1", on_bad_lines="skip")
            df["source_file"] = file
            dfs.append(df)
            print(f"  ✅ {file} — {df.shape}")
        except Exception as e:
            print(f"  ❌ {file}: {e}")
    combined = pd.concat(dfs, ignore_index=True)
    print(f"\n📊 Raw combined: {combined.shape}")
    return combined

def clean_and_engineer(df):
    print("\n" + "=" * 60)
    print("STEP 2: Cleaning & Feature Engineering")
    print("=" * 60)
    
    # Label cleanup
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin([0, 1])].copy()
    df = df.drop_duplicates()
    df["label"] = df["label"].astype(int)
    print(f"  Labels: {df['label'].value_counts().to_dict()}")
    print(f"  Total after dedup: {len(df)}")
    
    # Text cleaning
    df["body"] = df["body"].fillna("").astype(str)
    
    def extract_domain(url):
        m = re.search(r"https?://([A-Za-z_0-9.-]+).*", str(url))
        return m.group(1) if m else ""
    
    def clean_text(text):
        if pd.isna(text): return ""
        text = str(text).lower()
        text = re.sub(r"http\S+", extract_domain(text), text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        return text.strip()
    
    df["clean_text"] = df["body"].apply(clean_text)
    
    # ALL 10 behavioral features (fixed from original 5)
    df["contains_short_url"] = df["body"].apply(
        lambda x: 1 if any(s in x.lower() for s in SHORT_URL_SERVICES) else 0)
    df["sender_suspicious"] = df["sender"].astype(str).apply(
        lambda x: 1 if any(d in x.lower() for d in SUSPICIOUS_DOMAINS) else 0)
    df["contains_phishing_keywords"] = df["body"].apply(
        lambda x: 1 if any(kw in x.lower() for kw in PHISHING_KEYWORDS) else 0)
    df["email_length"] = df["body"].apply(len)
    df["num_links"] = df["body"].apply(lambda x: x.count("http"))
    df["num_words"] = df["body"].apply(lambda x: len(x.split()))
    df["num_uppercase"] = df["body"].apply(lambda x: sum(c.isupper() for c in x))
    df["num_special_chars"] = df["body"].apply(lambda x: sum(not c.isalnum() for c in x))
    df["num_digits"] = df["body"].apply(lambda x: sum(c.isdigit() for c in x))
    df["uppercase_ratio"] = df["body"].apply(
        lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1))
    
    for col in ALL_NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)
    
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    df.columns = df.columns.str.strip()
    
    print(f"  ✅ Engineered {len(ALL_NUMERIC_FEATURES)} behavioral features")
    return df

def build_features(df):
    print("\n" + "=" * 60)
    print("STEP 3: TF-IDF + Feature Matrix")
    print("=" * 60)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.model_selection import train_test_split
    from scipy.sparse import hstack, save_npz
    
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES, stop_words="english",
        ngram_range=(1, 2), sublinear_tf=True)
    X_tfidf = vectorizer.fit_transform(df["clean_text"])
    
    scaler = MinMaxScaler()
    X_numeric = scaler.fit_transform(df[ALL_NUMERIC_FEATURES])
    
    X_combined = hstack([X_tfidf, X_numeric])
    print(f"  Feature matrix: {X_combined.shape}")
    print(f"    TF-IDF: {X_tfidf.shape[1]}, Behavioral: {len(ALL_NUMERIC_FEATURES)}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, df["label"], test_size=TEST_SIZE,
        random_state=RANDOM_SEED, stratify=df["label"])
    
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Save everything
    import pickle
    save_npz(os.path.join(OUTPUT_DIR, "X_train.npz"), X_train)
    save_npz(os.path.join(OUTPUT_DIR, "X_test.npz"), X_test)
    y_train.to_csv(os.path.join(OUTPUT_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(OUTPUT_DIR, "y_test.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(OUTPUT_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    
    print(f"  💾 Saved to {OUTPUT_DIR}")
    return X_train, X_test, y_train, y_test, vectorizer, scaler

if __name__ == "__main__":
    df = load_all_datasets()
    df = clean_and_engineer(df)
    build_features(df)
    print("\n🎉 Data preparation complete!")
