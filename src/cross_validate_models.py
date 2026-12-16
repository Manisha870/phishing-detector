import pandas as pd
import joblib

from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from pathlib import Path

Root=Path(__file__).resolve().parents[1]

Data_Path= Root/"data"/"cleaned_phishing_emails.csv"
Baseline_Path=Root/"models"/"phishing_pipeline.joblib"