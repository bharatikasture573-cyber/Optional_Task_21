import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("house_price_dataset.csv")

print("Dataset Loaded Successfully")


# ============================================================
# 2. HANDLE MISSING VALUES
# ============================================================

# Fill missing numerical values with median
numeric_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns

for column in numeric_columns:
    df[column] = df[column].fillna(
        df[column].median()
    )


# Fill missing categorical values with mode
categorical_columns = df.select_dtypes(
    include=["object"]
).columns

for column in categorical_columns:
    df[column] = df[column].fillna(
        df[column].mode()[0]
    )


print("Missing Values Handled Successfully")


# ============================================================
# 3. SEPARATE INPUT AND OUTPUT
# ============================================================

X = df.drop("price", axis=1)

y = df["price"]


# ============================================================
# 4. ONE-HOT ENCODING
# ============================================================

X = pd.get_dummies(X)


# ============================================================
# 5. SAVE ENCODED COLUMNS
# ============================================================

encoded_columns = X.columns.tolist()

joblib.dump(
    encoded_columns,
    "columns.pkl"
)


# ============================================================
# 6. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================================
# 7. FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)


# ============================================================
# 8. CREATE AND TRAIN MODEL
# ============================================================

model = LinearRegression()

model.fit(X_train, y_train)

print("Model Created Successfully!")


# ============================================================
# 9. SAVE MODEL AND SCALER
# ============================================================

joblib.dump(
    model,
    "LR_model.pkl"
)

joblib.dump(
    scaler,
    "scaler.pkl"
)


print("Model and Scaler Saved Successfully!")