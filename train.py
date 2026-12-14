import json, joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer, make_column_selector as sel
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from features import add_features

df = pd.read_csv("housing.csv")
y = df.pop("median_house_value")

# EDA
full = df.assign(price=y)
full.hist(bins=40, figsize=(12, 9)); plt.tight_layout(); plt.savefig("eda_distributions.png"); plt.close()
corr = add_features(full).corr(numeric_only=True)["price"].drop("price").sort_values()
corr.plot.barh(figsize=(8, 5), title="Correlation with price"); plt.tight_layout(); plt.savefig("eda_correlation.png"); plt.close()
full.plot.scatter("longitude", "latitude", c="price", cmap="viridis", s=3, figsize=(8, 6)); plt.savefig("eda_map.png"); plt.close()
print(df.isna().sum().to_dict(), corr.round(3).to_dict(), (y >= 500000).sum())

Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=0.2, random_state=42)
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), sel(dtype_include=np.number)),
    ("cat", OneHotEncoder(handle_unknown="ignore"), sel(dtype_exclude=np.number))])
models = {
    "Linear": LinearRegression(), "Ridge": Ridge(alpha=1.0), "Lasso": Lasso(alpha=50, max_iter=20000),
    "Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=500, max_depth=5, random_state=42)}
rows, fitted = [], {}
for name, m in models.items():
    p = make_pipeline(FunctionTransformer(add_features), prep, m)
    cv = -cross_val_score(p, Xtr, ytr, cv=5, scoring="neg_root_mean_squared_error").mean()
    fitted[name] = p.fit(Xtr, ytr); pred = p.predict(Xte)
    rows.append(dict(model=name, cv_rmse=cv, rmse=mean_squared_error(yte, pred)**.5,
                     mae=mean_absolute_error(yte, pred), r2=r2_score(yte, pred)))
res = pd.DataFrame(rows).set_index("model"); res.to_csv("results.csv"); print(res.round(3))
best = res.cv_rmse.idxmin()  # choose by cross-validation, not the test set
joblib.dump(fitted[best], "model.joblib", compress=3)
res[["rmse", "mae"]].plot.bar(figsize=(8, 5), rot=20, title="Test error (USD)"); plt.tight_layout(); plt.savefig("results.png"); plt.close()
pred = fitted[best].predict(Xte)
plt.scatter(yte, pred, s=3); plt.plot([0, 5e5], [0, 5e5], "k--"); plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.savefig("actual_vs_predicted.png")
print("BEST", best)
