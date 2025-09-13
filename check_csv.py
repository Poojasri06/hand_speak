import pandas as pd

try:
    df = pd.read_csv("dataset/hand_landmarks.csv")
    print("✅ CSV loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Unique labels: {df['label'].unique()}")
    print(f"Missing values in label: {df['label'].isnull().sum()}")
    
    # Check if every row has exactly 64 columns
    if df.shape[1] != 64:
        print(f"❌ ERROR: Expected 64 columns, got {df.shape[1]}")
    else:
        print("✅ All rows have 64 columns!")

except Exception as e:
    print(f"❌ Error reading CSV: {e}")