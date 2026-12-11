#%%
import pandas as pd
import joblib

# 1. Load the trained model (no training, no ironKraggle.py)
final_model = joblib.load("final_model.joblib")

#%%
# 2. Load the real data and drop the closed stores (like in training)
data_real = pd.read_csv("REAL_DATA.csv")
data_real = data_real[data_real["open"] == 1]
data_real = data_real.reset_index(drop=True)

print("Rows left:", data_real.shape[0])      # 59105
print("---------------------")

#%%
# 3. Exactly the same columns the model was trained on
X_real = data_real[final_model.feature_names_in_]

#%%
# 4. Predict (no zero rule needed: only open stores are left)
data_real["sales_predicted"] = final_model.predict(X_real)
data_real["sales_predicted"] = data_real["sales_predicted"].round().astype(int)

data_real.head()

#%%
# 5. Save ALL the original columns + the prediction
data_real.to_csv("REAL_DATA_predictions.csv", index=False)

print("Saved:", data_real.shape[0], "rows")
print(data_real.columns.tolist())
# %%


#%%
# Save the R² scores of all models to a .txt file
scores = results[["model", "train_R2", "test_R2"]]

with open("r2_scores.txt", "w") as f:
    f.write("IronKaggle - Group 01 - R2 scores (test set = 20%)\n")
    f.write("--------------------------------------------------\n")
    f.write(scores.to_string(index=False))

print(scores)
print("Saved: r2_scores.txt")