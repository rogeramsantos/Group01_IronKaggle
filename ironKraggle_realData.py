#%%
import pandas as pd
import joblib

# 1. Load the trained model (no training, no ironKraggle.py)
final_model = joblib.load("final_model.joblib")

#%%
# 2. Load the real data - keep ALL rows (also the closed stores)
data_real = pd.read_csv("REAL_DATA.csv")

print("All rows:   ", data_real.shape[0])                    # 71205
print("Open rows:  ", (data_real["open"] == 1).sum())        # 59105
print("Closed rows:", (data_real["open"] == 0).sum())        # 12100
print("---------------------")

#%%
# 3. Start everyone at 0 (closed stores sell nothing)
data_real["sales_predicted"] = 0

# 4. Predict only for the OPEN stores (like in training)
open_rows = data_real["open"] == 1
X_real = data_real.loc[open_rows, final_model.feature_names_in_]

data_real.loc[open_rows, "sales_predicted"] = final_model.predict(X_real).round().astype(int)

data_real.head()

#%%
# 5. Save ALL rows + ALL original columns + the prediction
data_real.to_csv("REAL_DATA_predictions.csv", index=False)

print("Saved:", data_real.shape[0], "rows")                  # 71205
print(data_real.columns.tolist())