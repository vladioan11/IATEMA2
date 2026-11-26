import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configurare stil grafice pentru lucrare academica
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
RANDOM_STATE = 42

# 1. Incarcare si curatare date
df = pd.read_csv("auto-mpg.csv")

# Inlocuire '?' cu NaN in horsepower si conversie la numeric
df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce')
print(f"Valori lipsa inainte de curatare:\n{df.isnull().sum()}\n")
df = df.dropna().reset_index(drop=True)

# Eliminam numele masinii (text unic) si facem One-Hot Encoding pentru 'origin'
df = df.drop(columns=['car name'])
df = pd.get_dummies(df, columns=['origin'], prefix='origin', drop_first=True)

X = df.drop(columns=['mpg'])
y = df['mpg']

# Impartire Train / Test (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

# --- GRAFIC 1: Relatia neliniara (pentru Sectiunea 2) ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.scatterplot(x=df['weight'], y=df['mpg'], ax=axes[0], alpha=0.7, color='#2b5c8f')
axes[0].set_title("Relatia Greutate (weight) vs. Consum (MPG)")
axes[0].set_xlabel("Greutate (lbs)")
axes[0].set_ylabel("MPG")

sns.scatterplot(x=df['horsepower'], y=df['mpg'], ax=axes[1], alpha=0.7, color='#c44e52')
axes[1].set_title("Relatia Cai Putere (horsepower) vs. Consum (MPG)")
axes[1].set_xlabel("Cai putere (HP)")
axes[1].set_ylabel("MPG")

plt.tight_layout()
plt.savefig("grafic_1_neliniaritate.png", dpi=300)
plt.close()

# 2. Experiment: Grade polinomiale 1 -> 4 pentru OLS, Ridge, Lasso
degrees = [1, 2, 3, 4]
alphas = np.logspace(-3, 4, 50)
results = []

def eval_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, r2

for d in degrees:
    # A. OLS (Fara regularizare)
    ols_pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=d, include_bias=False)),
        ('scaler', StandardScaler()),
        ('model', LinearRegression())
    ])
    ols_pipe.fit(X_train, y_train)
    n_features = ols_pipe.named_steps['poly'].n_output_features_
    
    tr_mae, tr_mse, tr_rmse, tr_r2 = eval_metrics(y_train, ols_pipe.predict(X_train))
    te_mae, te_mse, te_rmse, te_r2 = eval_metrics(y_test, ols_pipe.predict(X_test))
    results.append(["OLS", d, n_features, "-", tr_rmse, te_rmse, te_mae, te_mse, tr_r2, te_r2])

    # B. Ridge (L2) cu 5-Fold Cross-Validation
    ridge_pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=d, include_bias=False)),
        ('scaler', StandardScaler()),
        ('model', Ridge(random_state=RANDOM_STATE))
    ])
    ridge_cv = GridSearchCV(ridge_pipe, {'model__alpha': alphas}, cv=5, scoring='neg_root_mean_squared_error')
    ridge_cv.fit(X_train, y_train)
    best_alpha_r = ridge_cv.best_params_['model__alpha']
    
    tr_mae, tr_mse, tr_rmse, tr_r2 = eval_metrics(y_train, ridge_cv.predict(X_train))
    te_mae, te_mse, te_rmse, te_r2 = eval_metrics(y_test, ridge_cv.predict(X_test))
    results.append(["Ridge (L2)", d, n_features, f"{best_alpha_r:.4f}", tr_rmse, te_rmse, te_mae, te_mse, tr_r2, te_r2])

    # C. Lasso (L1) cu 5-Fold Cross-Validation
    lasso_pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=d, include_bias=False)),
        ('scaler', StandardScaler()),
        ('model', Lasso(max_iter=20000, random_state=RANDOM_STATE))
    ])
    lasso_cv = GridSearchCV(lasso_pipe, {'model__alpha': alphas}, cv=5, scoring='neg_root_mean_squared_error')
    lasso_cv.fit(X_train, y_train)
    best_alpha_l = lasso_cv.best_params_['model__alpha']
    
    tr_mae, tr_mse, tr_rmse, tr_r2 = eval_metrics(y_train, lasso_cv.predict(X_train))
    te_mae, te_mse, te_rmse, te_r2 = eval_metrics(y_test, lasso_cv.predict(X_test))
    results.append(["Lasso (L1)", d, n_features, f"{best_alpha_l:.4f}", tr_rmse, te_rmse, te_mae, te_mse, tr_r2, te_r2])

res_df = pd.DataFrame(results, columns=[
    "Model", "Grad", "Nr_Variabile", "Alpha_Optim",
    "Train_RMSE", "Test_RMSE", "Test_MAE", "Test_MSE", "Train_R2", "Test_R2"
])

print("=== REZULTATE COMPARATIVE ===")
print(res_df.to_string(index=False))
res_df.to_csv("rezultate_experiment.csv", index=False)

# --- GRAFIC 2: Evolutia RMSE pe Test vs. Gradul Polinomului ---
plt.figure(figsize=(8, 5))
for model_name, color, marker in [("OLS", "#c44e52", "o"), ("Ridge (L2)", "#2b5c8f", "s"), ("Lasso (L1)", "#55a868", "^")]:
    subset = res_df[res_df["Model"] == model_name]
    plt.plot(subset["Grad"], subset["Test_RMSE"], label=f"{model_name} (Test)", color=color, marker=marker, linewidth=2)
    plt.plot(subset["Grad"], subset["Train_RMSE"], label=f"{model_name} (Train)", color=color, linestyle="--", alpha=0.5)

plt.yscale("log") # Scara logaritmica deoarece OLS explodeaza la gradul 3-4
plt.xticks(degrees)
plt.title("Impactul regularizarii asupra erorii RMSE (scara logaritmica)")
plt.xlabel("Gradul polinomului")
plt.ylabel("RMSE (log)")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("grafic_2_rmse_evolutie.png", dpi=300)
plt.close()

# --- GRAFIC 3: Compararea coeficientilor la Gradul 3 (OLS vs Ridge vs Lasso) ---
poly3 = PolynomialFeatures(degree=3, include_bias=False)
scaler3 = StandardScaler()
X_tr_p3 = scaler3.fit_transform(poly3.fit_transform(X_train))

ols3 = LinearRegression().fit(X_tr_p3, y_train)
alpha_r3 = float(res_df[(res_df["Model"]=="Ridge (L2)") & (res_df["Grad"]==3)]["Alpha_Optim"].values[0])
alpha_l3 = float(res_df[(res_df["Model"]=="Lasso (L1)") & (res_df["Grad"]==3)]["Alpha_Optim"].values[0])

ridge3 = Ridge(alpha=alpha_r3).fit(X_tr_p3, y_train)
lasso3 = Lasso(alpha=alpha_l3, max_iter=20000).fit(X_tr_p3, y_train)

print(f"\nGrad 3 - Coeficienti nenuli: OLS={np.sum(ols3.coef_!=0)}, Ridge={np.sum(ridge3.coef_!=0)}, Lasso={np.sum(lasso3.coef_!=0)} din {len(ols3.coef_)}")

plt.figure(figsize=(9, 4.5))
plt.plot(np.abs(ridge3.coef_), label=f"Ridge (alpha={alpha_r3:.2f})", color="#2b5c8f", alpha=0.8)
plt.plot(np.abs(lasso3.coef_), label=f"Lasso (alpha={alpha_l3:.3f})", color="#55a868", linewidth=2)
plt.title("Magnitudinea absoluta a coeficientilor la Gradul 3 (Ridge vs. Lasso)")
plt.xlabel("Indexul caracteristicii polinomiale")
plt.ylabel("|Coeficient|")
plt.legend()
plt.tight_layout()
plt.savefig("grafic_3_coeficienti.png", dpi=300)
plt.close()
