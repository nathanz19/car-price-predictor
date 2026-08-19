import pandas as pd
import numpy as np
import os 
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Load Data
car_filename = os.path.join(os.getcwd(), "ml", "data", "car_price_prediction.csv")
df = pd.read_csv(car_filename, header=0)

# Missing Data
df['Levy'] = df['Levy'].replace('-', np.nan).astype(float)
df['Levy'] = df['Levy'].fillna(df['Levy'].median())

# Outliers
df = df[df['Price'] < 1000000]

# Drop Duplicates
df = df.drop_duplicates()
if 'ID' in df.columns:
    df = df.drop(columns=['ID'])

# Car Age
dataset_collection_year = 2020
df['Car Age'] = dataset_collection_year - df['Prod. year']
df = df.drop(columns=['Prod. year'])

# Clean Strings
df['Mileage'] = df['Mileage'].str.replace(' km', '', regex=False).astype(int)
df['Doors'] = df['Doors'].replace({'04-May': '4-5', '02-Mar': '2-3'})
df['Engine volume'] = df['Engine volume'].str.replace(' Turbo', '', regex=False).astype(float)

# Feature Engineering
df['Miles_Per_Year'] = df['Mileage'] / (df['Car Age'] + 1)

# One Hot Encode
categorical_data = df.select_dtypes(include=['object', 'str']).columns.tolist()
for col in categorical_data:
    df_dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
    df = df.join(df_dummies)
    df.drop(columns=col, inplace=True)

# Separate Features and Labels
y = df['Price']
X = df.drop(columns=['Price'])

# Column Clean
X.columns = X.columns.str.replace(r'[\[\]<]', '_', regex=True)

# Save Data
save_dir = os.path.join(os.getcwd(), "ml", "data")
X.to_csv(os.path.join(save_dir, "X_processed.csv"), index=False)
y.to_csv(os.path.join(save_dir, "y_processed.csv"), index=False)