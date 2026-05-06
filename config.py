"""Configuration for the phishing email detection pipeline."""
import os

# === Paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "..", 
    "Benchmarking different type of phishing email detection ml model with xai", 
    "Main Dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# === Dataset files (actual names on disk) ===
CSV_FILES = [
    "Assassin.csv", "CEAS_08.csv", "Enron.csv", "Ling.csv",
    "Nazario.csv", "Nigerian_Fraud.csv", "Phishing_validation_emails.csv",
    "phishing_email.csv", "spamResults.csv",
    "TREC-05.csv", "TREC-06.csv", "TREC-07.csv",
]

# TREC files need special CSV parsing
FALLBACK_FILES = ["TREC-05.csv", "TREC-06.csv"]

# === Feature Engineering ===
PHISHING_KEYWORDS = [
    "urgent", "verify", "click here", "account alert", "login", "password",
    "update", "security", "confirm", "identity", "locked", "fraud",
    "suspicious", "validate", "action required", "unauthorized access",
    "banking update", "account suspension", "verify now", "credit card",
    "transaction alert", "billing issue", "security breach", "reset password",
    "confirm details", "important notice", "restricted access",
    "pending verification", "final warning", "quick action needed",
    "payment declined", "verify your credentials", "account validation",
    "security check", "immediate response required", "confidential",
    "login attempt", "security alert", "reactivate", "urgent action",
    "click below", "verify identity", "banking alert", "payment required",
    "subscription expired", "new device login", "unknown device",
    "update payment", "limited time", "deactivation notice",
    "security update", "unauthorized login", "email verification",
    "account warning", "gift card", "tax refund", "you've won", "lottery",
    "claim your prize", "wire transfer", "invoice attached",
    "document attached", "paypal alert", "confirm your email",
    "account closure", "data breach", "validate info", "identity confirmation",
]

SHORT_URL_SERVICES = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "rebrand.ly", "adf.ly", "shorte.st", "mcaf.ee", "t.ly",
    "cutt.ly", "tiny.cc", "rb.gy", "v.gd", "amzn.to", "bit.do",
    "surl.li", "wa.me",
]

SUSPICIOUS_DOMAINS = [
    "@paypal.com", "@bank.com", "@support.com", "@account-verification.com",
    "@secure-login.com", "@mail-security.com", "@update-notice.com",
    "@verify-account.com", "@security-alert.com", "@billing-notice.com",
    "@payment-confirmation.com", "@customer-support.com", "@fraud-alert.com",
    "@identity-verification.com", "@secure-payment.com", "@banking-update.com",
    "@tax-refund.com", "@verification-needed.com",
]

# ALL 10 behavioral features (fixing the 5-vs-10 bug from original code)
ALL_NUMERIC_FEATURES = [
    "contains_short_url", "sender_suspicious", "contains_phishing_keywords",
    "email_length", "num_links", "num_words", "num_uppercase",
    "num_special_chars", "num_digits", "uppercase_ratio",
]

# === Model Hyperparameter Search Spaces ===
RANDOM_SEED = 42
TEST_SIZE = 0.3
TFIDF_MAX_FEATURES = 2000
CV_FOLDS = 10
