import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn_genetic import GASearchCV
from sklearn_genetic.space import Continuous, Categorical
import os
# 1) load
df = pd.read_csv("sp500_labeled_full.csv")

# 2) drop raw price columns
df = df.drop(["Price","Open","High","Low","Close"], axis=1)
#----------------hd---------------------- 
target_d=int(input("Choose Your Horizon:1)Target_1d,2)Target_3d,3)Target_6d"))
if target_d==1 :
    target_col="Target_1d"
elif target_d==2:
    target_col="Target_3d"
else:
    target_col="Target_6d"        
t_list=["Return_1d","Return_3d","Return_6d","Target_1d","Target_3d","Target_6d"]
t_list.remove(target_col)
for col in t_list:
    if col in df.columns:
        df = df.drop(columns=[col])
# 3) separate X / y
X = df.drop(target_col, axis=1)
y = df[target_col]

# 4) split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=False)

# 5) scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# 6) baseline SVM
clf = SVC(kernel='linear')
clf.fit(X_train_scaled, y_train)

# 7) acc
y_pred = clf.predict(X_test_scaled)
print("Baseline SVM Accuracy:", accuracy_score(y_test, y_pred))
# ga 
model = SVC(kernel="rbf")

param_grid = {
    "C": Continuous(0.1, 100),
    "gamma": Continuous(0.0001, 0.1)
}

ga = GASearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=3,
    scoring="accuracy",
    population_size=20,
    generations=8,
    n_jobs=-1,
    verbose=True
)

ga.fit(X_train_scaled, y_train)

print("best_score:", ga.best_score_)
print("best_params:", ga.best_params_)
print("test_accuracy:", ga.score(X_test_scaled, y_test))



# === save results to CSV ===

result = {
    "horizon":target_col,                # مثلا Target_1d
    "baseline_test": accuracy_score(y_test, y_pred),        # عدد baseline
    "ga_test": ga.score(X_test_scaled, y_test),             # نتیجه GA روی test
    "ga_best_score": ga.best_score_,          # بهترین score در GA
    "best_C": ga.best_params_['C'],
    "best_gamma":ga.best_params_['gamma']
}

df = pd.DataFrame([result])

out_file = "ga_svm_results.csv"

if not os.path.exists(out_file):
    df.to_csv(out_file, index=False)
else:
    df.to_csv(out_file, mode='a', header=False, index=False)

print("\n*** RESULT SAVED TO ga_svm_results.csv ***\n")
