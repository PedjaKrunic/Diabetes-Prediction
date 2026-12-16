from imblearn.pipeline import Pipeline
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from imblearn.combine import SMOTEENN
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import RobustScaler

# * * * 1) UCITAVANE PODATAKA * * *

df = pd.read_csv("diabetes.csv")
print(df.head())
print(df.describe())  # ispisuje mi se mean vrednost, std, min, max itd
print(df.info())  # ovako bukv mogu da vidim jel ima null/nan vrednosti u datasetu; u ovom slucaju nemamo takvih vrednosti, pise za svaku kolonu da imamo 768 non-null vrednosti, svi podaci su tipa int ili float

# iako smo pomocu df.info videli da nemamo null/nan vrednosti provericemo ponovo samostalno
print("Broj null vrednosti u datasetu: ", df.isnull().sum().sum())  # provera da li ima null vrednosti
print("Broj NaN vrednosti u datasetu: ", df.isna().sum().sum())  # provera da li ima null vrednosti

# Formiram bar grafikon na kom prikazujem koliko ljudi iz dataseta ima ili nema dijabetes
counts = df['Outcome'].value_counts()
plt.bar(counts.index, counts.values, color=['#00BFA6', '#FF6F00'])
plt.xticks([0, 1], ['Nema dijabetes', 'Ima dijabetes'])  # umesto 0 i 1 ce da pise nema/ima dijabtes
plt.ylabel('Broj osoba')
plt.title('Prikaz koliko ljudi ima/nema dijabetes')
for i, v in enumerate(counts.values):  # da mi se ispisu iznad bar-ova koji je tacan broj ljudi koji ima/nema dijabetes
    plt.text(i, v + 5, str(v), ha='center', fontweight='bold')
plt.savefig("bar_dijabetes.png", dpi=300)
plt.close()

# Formiram pie grafikon za prikaz dal neko ima/nema dijabetes, zbog lepseg izgleda iskreno
labels = ['Nema dijabetes', 'Ima dijabetes']
colors = ['#00BFA6', '#FF6F00']

def func(pct, allvals):
    absolute = int(round(pct / 100. * sum(allvals)))
    return f"{pct:.2f}% ({absolute})"


plt.figure(figsize=(6, 6))
plt.pie(
    counts,
    labels=labels,
    colors=colors,
    autopct=lambda pct: func(pct, counts),  # format prikaza procenata (pct je percentage, counts je kolicina)
    startangle=90,  # rotacija da krene od vrha
    wedgeprops={'edgecolor': 'black'}  # ivice 'kriški'
)

plt.title('Balans klasa u datasetu (pre ciscenja)')
plt.savefig("pie_dijabetes_pre_podesavanja.png", dpi=300)
plt.close()

# *** KORELACIONA MATRICA ***
corr_matrix = df.corr(numeric_only=True)
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdYlGn")  # muka mi je kad vidim sns aaaaaaaaaaaaaaaaaaaaaaaa
# annot=True -->prikazuje vrednosti korelacije na mapi; cmap --> za paletu boja; fmt -->format brojeva
plt.title("Korelaciona matrica pre podesavanja")
plt.savefig("heatmap_korelacija_pre.png", dpi=300, bbox_inches="tight")
plt.close()

# prikaz koliku korelaciju imaju atributi sa outcome-om,zakljucujemo da je nivo glukoze dobar indikator dijabetesa
print("\n[Korelacije sa 'Outcome' (sortirano)]:")
print(corr_matrix["Outcome"].sort_values(ascending=False))

# * * * 2) PREPROCESSING * * *

# sada kada sam predstavio koliki procenat ispitanika ima/nema dijabetes, zelim da nadjem 0 vrednosti, tj vrednosti koje nisu bioloski i fizicki moguce
# nije moguce imati 0 za: glukozu, BloodPressure, SkinThickness, Insulin, BMI
# ppretppostavljam da su te 0 zapravo NaN vrednosti, slucajno napisane vrednosti, greske u zapisu

# odvajam one kolone za koje smatram da je 0 ne moguca vrednost
# ne moze neko da nema kožu (bio bi skelet), da nema krvni pritisak (bio bi mrtav), da nema BMI (isto bi bio mrtav) itd..
cols_with_zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

print("\n")
# Brojanje nula po kolonama, cisto da prikazem koliko 0 imam po koloni
for col in cols_with_zero_invalid:
    zero_count = (df[col] == 0).sum()
    print(f"{col}: {zero_count}")
# te nule su nerealne medicinske vrednosti

# kada sam nasao 0 vrednosti, zelim da ih zamenim da budu NaN
# NaN je standardan način da u kodu označimo “prazno” / “nedostaje”, dok 0 može imati stvarno značenje u nekim atributima (godine ili diabetes pedigree function) — pa zato moramo praviti razliku.
df[cols_with_zero_invalid] = df[cols_with_zero_invalid].replace(0, np.nan)


# --- Pregled NaN posle zamene nula ---
nan_total = df.isna().sum().sort_values(ascending=False)  # u opadajucem redolsedu
print("\nUkupno NaN-ova po kolonama:")
print(nan_total)

# da vidimo raspodelu nedostajućih u odnosu na cilj, npr eto za BMI, imamo 9 nan vrednosti koje imaju 0 kao outcome, i 2 nan vrednosti koje imaju 1 kao outcome, oonda blood pressure ima 19 nan vrednosti za outcome 0 i 16 nan vrednosti za outcome 1
# ovo sam radio cisto da vidim kakav je odnos nan vrednosti kada je outcome 0/1 za svaki od atributa
# najveci je odnos za BMI, ali iz toga ne mogu nista da zakljucim jer za BMI imamo svega 11 nan vrednosti, dok npr za insulin imamo skoro 400 nan vrednosti, ali odnos nije ni 2:1
print("\n[NaN po koloni po Outcome]:")
for col in cols_with_zero_invalid:
    print(f"\n{col}:")
    print(df.groupby("Outcome")[col].apply(lambda x: x.isna().sum()))

# procenat nan vrednosti po kolonama
nan_percent = (df.isna().sum() / len(df)) * 100
# Filtriramo samo kolone koje imaju NaN, tj zelim samo da prikazem one kolone koje imaju neku nan vrednost / onih 5 (glukoza, bmi, insulin, trudnoca, skin tiknes)
nan_percent = nan_percent[nan_percent > 0]
plt.figure(figsize=(8, 5))
ax = sns.barplot(
    x=nan_percent.index,
    y=nan_percent.values,
    hue=nan_percent.index,
    palette="viridis",
    dodge=False,
    legend=False
)

plt.ylabel("Procenat NaN vrednosti")
plt.xlabel("Feature-i sa NaN vrednostima")
plt.title("Procenat NaN vrednosti po kolonama (pre čišćenja)")
plt.xticks()
plt.ylim(0, 100)

# Dodavanje procenta iznad bar-ova
for i, v in enumerate(nan_percent.values):
    ax.text(i, v + 1, f"{v:.2f}%", ha='center', fontweight='bold')

plt.savefig("nan_procenat.png", dpi=300, bbox_inches="tight")
plt.close()
# iako atribut insulin ima skoro 50% nan vrednosti, imao sam 2 opcije, da popunim te nanove nekim vrednostima, ili da izbacim celu tu kolonu, odlucio sam se da NE IZBACUJEM tu kolonu,jer smatram da je medicinski gledano, Insulin bitan parametar za dijabetes


cols_fill_median = ["SkinThickness", "Insulin", "Glucose", "BloodPressure", "BMI"]

# Posto postoje NaN vrednosti, treba da olducim kako cu zameniti te nan vrednosti stvarnim brojevima posto ne mogu da ukllonim te redove jer ih ima puno
# Zamenicu ih ili sa mean ili sa median

# Na osnovu dobijenog histograma vidimo da imamo i vrednosti insulina koje su znatno vece od ostalih, pa nam histogram i nije bas simetrican
# zbog toga koristimo median koji nije osetljiv na outliere i bolji je kod asimetricnih podataka, dok je mean osetljiv na outliere i koristi se kada su podaci simetricni
plt.figure(figsize=(20, 10))
df['Insulin'].hist(bins=30, edgecolor='black')
plt.title('Histogram of Insulin')
plt.xlabel('Insulin')
plt.ylabel('Kolicina')
plt.savefig("Insulin-Histogram.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(20, 10))
df['SkinThickness'].hist(bins=30, edgecolor='black')
plt.title('Histogram of SkinThickness')
plt.xlabel('SkinThickness')
plt.ylabel('Kolicina')
plt.savefig("SkinThickness-Histogram.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(20, 10))
df['Glucose'].hist(bins=30, edgecolor='black')
plt.title('Histogram of Glucose')
plt.xlabel('Glucose')
plt.ylabel('Kolicina')
plt.savefig("Glucose-Histogram.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(20, 10))
df['BloodPressure'].hist(bins=30, edgecolor='black')
plt.title('Histogram of BloodPressure')
plt.xlabel('BloodPressure')
plt.ylabel('Kolicina')
plt.savefig("BloodPressure-Histogram.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(20, 10))
df['BMI'].hist(bins=30, edgecolor='black')
plt.title('Histogram of BMI')
plt.xlabel('BMI')
plt.ylabel('Kolicina')
plt.savefig("BMI-Histogram.png", dpi=300, bbox_inches="tight")
plt.close()

# === Boxplot pre obrade (originalni podaci) ===
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.boxplot(y=df['Insulin'], ax=axes[0])
axes[0].set_title("Insulin - pre obrade")

sns.boxplot(y=df['SkinThickness'], ax=axes[1])
axes[1].set_title("SkinThickness - pre obrade")

plt.tight_layout()
plt.show()


# zamena za median
# URADICEMO target-based imputation
# Ako merimo insulin ili debljinu kožnog nabora (SkinThickness), vrednosti će se statistički razlikovati između osoba koje imaju dijabetes i onih koje ga nemaju.
# 1) Pogledaj median vrednosti po Outcome grupama (0 i 1), gledam koliki je median za SkinThickness i za Insulin, kada je outcome 1 i kada je 0
med_by_group = df.groupby("Outcome")[cols_fill_median].median()
print("\n[Median po Outcome grupama]")
print(med_by_group)

# 2) Popuni NaN u svakoj koloni medianom odgovarajuće Outcome grupe
df[cols_fill_median] = (df.groupby("Outcome")[cols_fill_median].transform(lambda s: s.fillna(s.median())))

# Provera da li su ostali NaN
print("\nBroj NaN-ova posle čišćenja i zamena vrednosti:")
print(df.isna().sum())


# * * * ANOMALIJE * * *
col = "BloodPressure"
Q1, Q3 = df[col].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR

ax = sns.histplot(df[col], bins=30)
ax.axvline(lower, ls="--", lw=2, color='red')
ax.axvline(upper, ls="--", lw=2, color='red')
ax.set_title(f"{col} – raspodela sa IQR pragovima")

# 1) Izbor kolona za IQR detekciju (isključi: Outcome, DiabetesPedigreeFunction, Age)
exclude_cols = {"Outcome", "DiabetesPedigreeFunction", "Age"}
num_cols = df.select_dtypes(include=np.number).columns
cols_iqr = [c for c in num_cols if c not in exclude_cols and c in df.columns]

# 2) IQR granice + maske outliera na ORIGINALNOM df
bounds = {}
medians = {}
masks = {}

for col in cols_iqr:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    print(f"{col}: lower bound--> {lower} and upper bound--> {upper}")
    bounds[col] = (lower, upper)
    medians[col] = df[col].median()
    masks[col] = (df[col] < lower) | (df[col] > upper)

# 3) Broj outliera po koloni (pre brisanja)
outlier_counts_before = {col: int(masks[col].sum()) for col in cols_iqr}

# redovi sa 2+ outliera
per_row_outliers = sum(masks[c].astype(int) for c in cols_iqr)
rows_to_drop = df.index[per_row_outliers >= 2]
print(f"Obrisano redova sa 2+ outliera: {len(rows_to_drop)}")
df = df.drop(index=rows_to_drop).copy()


# Na PREOSTALIM redovima: zamenimo preostale outliere median vrednostima
replaced_counts = {}
for col in cols_iqr:
    lower, upper = bounds[col]
    # Maska outliera po koloni na NOVOM df (posle brisanja):
    remaining_mask = (df[col] < lower) | (df[col] > upper)
    replaced_counts[col] = int(remaining_mask.sum())
    df.loc[remaining_mask, col] = medians[col]

# Ispis traženih informacija
print("Broj outliera po kolonama (pre brisanja 2+):")
for col, cnt in sorted(outlier_counts_before.items(), key=lambda x: x[1], reverse=True):
    print(f"{col}: {cnt}")

print("\nZamenjeno outliera median vrednostima (posle brisanja):")
for col, cnt in sorted(replaced_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"{col}: {cnt}")

plt.figure(figsize=(20, 10))
df['Insulin'].hist(bins=30, edgecolor='black')
plt.title('Histogram of Insulin')
plt.xlabel('Insulin')
plt.ylabel('Kolicina')
plt.savefig("Insulin-Histogram_posle.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(20, 10))
df['SkinThickness'].hist(bins=30, edgecolor='black')
plt.title('Histogram of SkinThickness')
plt.xlabel('SkinThickness')
plt.ylabel('Kolicina')
plt.savefig("SkinThickness-Histogram_posle.png", dpi=300, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.boxplot(y=df['Insulin'], ax=axes[0])
axes[0].set_title("Insulin - posle obrade")

sns.boxplot(y=df['SkinThickness'], ax=axes[1])
axes[1].set_title("SkinThickness - posle obrade")

plt.tight_layout()
plt.show()

# *** KORELACIONA MATRICA POSLE PODESAVANJA ***
corr_matrix = df.corr(numeric_only=True)
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdYlGn")
# annot=True -->prikazuje vrednosti korelacije na mapi; cmap --> za paletu boja; fmt -->format brojeva
plt.title("Korelaciona matrica posle podesavanja")
plt.savefig("heatmap_korelacija_posle.png", dpi=300, bbox_inches="tight")
plt.close()

# prikaz koliku korelaciju imaju atributi sa outcome-om
print("\n[Korelacije sa 'Outcome' nakon podesavanja (sortirano)]:")
print(corr_matrix["Outcome"].sort_values(ascending=False))

# Čuvanje očišćenog dataset-a u novi CSV
df.to_csv("diabetes_clean.csv", index=False)

# Formiram pie grafikon za prikaz dal neko ima/nema dijabetes nakon podesavanja i ciscenja
counts = df['Outcome'].value_counts()
labels = ['Nema dijabetes', 'Ima dijabetes']
colors = ['#00BFA6', '#FF6F00']


def func(pct, allvals):
    absolute = int(round(pct / 100. * sum(allvals)))
    return f"{pct:.2f}% ({absolute})"


plt.figure(figsize=(6, 6))
plt.pie(
    counts,
    labels=labels,
    colors=colors,
    autopct=lambda pct: func(pct, counts),  # procenat + apsolutni broj
    startangle=90,
    wedgeprops={'edgecolor': 'black'}
)

plt.title('Balans klasa u dataset-u (posle čišćenja)')
plt.savefig("pie_dijabetes_posle_podesavanja.png", dpi=300, bbox_inches='tight')
plt.close()

df = pd.read_csv("diabetes_clean.csv")

df_fe = df.copy()
df_fe["Skin_BMI"] = df_fe["SkinThickness"] / df_fe["BMI"]

# Def X i Y
X = df_fe.drop('Outcome', axis=1)
y = df_fe['Outcome']

# * * * PODELA PODATAKA NA TRAIN I TEST SKUP * * *
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

from sklearn.linear_model import LogisticRegression

pipe_lr = Pipeline(steps=[
    ("resample", SMOTEENN(random_state=42)),     # balansiranje po foldu
    ("scale", RobustScaler()),                   # skaliranje po foldu
    ("model", LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'))
])

train_sizes, train_scores, test_scores = learning_curve(
    estimator=pipe_lr,
    X=X_train, y=y_train,
    cv=5,
    scoring="f1",
    train_sizes=np.linspace(0.1, 1.0, 10),      # do maksimalno veličine tvog train seta
    n_jobs=-1,
    shuffle=True,
    random_state=42
)

plt.figure(figsize=(7,5))
plt.plot(train_sizes, train_scores.mean(axis=1), label="Train F1")
plt.plot(train_sizes, test_scores.mean(axis=1),  label="CV F1")
plt.xlabel("Broj trening uzoraka")
plt.ylabel("F1 score")
plt.title("Learning curve – XGB (SMOTEENN+RobustScaler u CV)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("learning_curve_logreg.png", dpi=300, bbox_inches="tight")
plt.close()

# * * * 3) BALANSIRANJE * * *
smote = SMOTEENN(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X_train, y_train)
print("Broj uzoraka u svakoj klasi nakon SMOTE-a:")
print(y_balanced.value_counts())  # geeksforgeeks bukv copy paste

# Skaliranje: fit na BALANSIRANOM trainu
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_balanced)
X_test_scaled = scaler.transform(X_test)


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC

from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from sklearn.metrics import roc_curve, auc

# * * * FEATURE SELECTION * * *
# L1 regularizacija - LASSO
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled,  columns=X_test.columns, index=X_test.index)
l1 = LogisticRegression(penalty='l1', solver='liblinear', C=0.1, random_state=42)
l1.fit(X_train_scaled, y_balanced)
coefs = pd.Series(l1.coef_[0], index=X_train_scaled.columns)

# Grafički prikaz
plt.figure(figsize=(8,5))
colors = ["green" if c != 0 else "red" for c in coefs]  # zelena = zadržan
coefs.plot(kind="bar", color=colors)

plt.axhline(0, color="black", linewidth=0.8)
plt.title("L1 Feature Selection - Zadržani (zelena boja)")
plt.ylabel("Koeficijent")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# Ispis zadržanih feature-a
selected = coefs[coefs != 0].index.tolist()
print("Odabrani feature-i (L1):", selected) #izbacio mi je samo blood pressure
X_train_selected = X_train_scaled[selected].copy()
X_test_selected = X_test_scaled[selected].copy()


modeli = [LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'), RandomForestClassifier(random_state=42, class_weight='balanced'), ExtraTreesClassifier(random_state=42, class_weight='balanced'), SVC(random_state=42, probability=True, class_weight='balanced')]

results_rows = []

for model in modeli:
    name = model.__class__.__name__
    print("\n", name)

    # Svi feature-i
    cv_scores = cross_val_score(model, X_train_scaled, y_balanced, cv=10, scoring='f1')
    print(f"CV F1 (ALL): {cv_scores.mean():.3f}")

    model.fit(X_train_scaled, y_balanced)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    #print(f"ALL -> Tacnost: {acc * 100:.2f} | Preciznost: {precision:.2f} | Recall: {recall:.2f} | F1: {f1:.2f}")


    # FEATURE-SELECTED: samo top featurei
    # (isti model, ali treniramo i merimo na redukovanom skupu)
    model_fs = model.__class__(**model.get_params())  # čist klon sa istim parametrima
    cv_scores_fs = cross_val_score(model_fs, X_train_selected, y_balanced, cv=5, scoring='f1')
    print(f"CV F1 (TOP): {cv_scores_fs.mean():.3f}")
    print("\n")

    model_fs.fit(X_train_selected, y_balanced)
    y_pred_fs = model_fs.predict(X_test_selected)

    acc_fs = accuracy_score(y_test, y_pred_fs)
    precision_fs = precision_score(y_test, y_pred_fs)
    recall_fs = recall_score(y_test, y_pred_fs)
    f1_fs = f1_score(y_test, y_pred_fs)
    #print(f"TOP -> Tacnost: {acc_fs * 100:.2f} | Preciznost: {precision_fs:.2f} | Recall: {recall_fs:.2f} | F1: {f1_fs:.2f}")


    # hiperparametri
    if name == 'LogisticRegression':
        hiperparametri = [
            {
                'penalty': ['l1', 'l2'],
                'C': [0.01, 0.1, 1, 3, 10],
                'solver': ['liblinear']
                # liblinear radi bolje nad manjim skupom podataka, dok 'sag' radi bolje nad vecim
            }
        ]

    elif name == 'RandomForestClassifier':
        hiperparametri = [
            {
                'n_estimators': [50, 100, 200],
                'criterion': ['gini', 'entropy'],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2],
                'max_features': ['sqrt', 'log2'],
                'max_depth': [10, None]
            }
        ]

    elif name == 'ExtraTreesClassifier':
        hiperparametri = [
            {
                'criterion': ['gini', 'entropy'],
                'max_depth': [10, 15, None],
                'n_estimators': [100, 200],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2],
                'max_features': ['sqrt', 'log2']
            }
        ]

    elif name == 'SVC':
        hiperparametri = [
            {
                'C': [0.1, 1, 5, 10],
                'kernel': ['linear', 'rbf', 'sigmoid'],
                'gamma': ['scale', 'auto', 0.01, 1],
            }
        ]

    # Grid Search za modele
    grid = GridSearchCV(model, hiperparametri, cv=5) # ako stavim 10, duplo duze vremena ce mi se kompajlirati, nem namere tolko da cekam
    grid.fit(X_train_scaled, y_balanced)
    print("Best parameters (ALL): ", grid.best_params_)

    grid_fs = GridSearchCV(model_fs, hiperparametri, cv=5)
    grid_fs.fit(X_train_selected, y_balanced)
    print("Best parameters (TOP):", grid_fs.best_params_)
    print("\n")

    model.set_params(**grid.best_params_)
    model.fit(X_train_scaled, y_balanced)
    y_pred = model.predict(X_test_scaled)

    model_fs.set_params(**grid_fs.best_params_)
    model_fs.fit(X_train_selected, y_balanced)
    y_pred_fs = model_fs.predict(X_test_selected)


    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    confusion = confusion_matrix(y_test, y_pred)

    results_rows.append({
        "Model": name,
        "Set": "ALL",
        "Accuracy": acc * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1": f1 * 100,

    })

    acc_fs = accuracy_score(y_test, y_pred_fs)
    precision_fs = precision_score(y_test, y_pred_fs)
    recall_fs = recall_score(y_test, y_pred_fs)
    f1_fs = f1_score(y_test, y_pred_fs)
    confusion_fs = confusion_matrix(y_test, y_pred_fs)

    results_rows.append({
        "Model": name,
        "Set": "TOP",
        "Accuracy": acc_fs * 100,
        "Precision": precision_fs * 100,
        "Recall": recall_fs * 100,
        "F1": f1_fs * 100,
    })


    cm = confusion_fs
    cm_flipped = np.array([
        [cm[1,1], cm[1,0]],
        [cm[0,1], cm[0,0]]
    ])
    # graficki prikaz matrica konfuzije za svaki od modela
    p = sns.heatmap(pd.DataFrame(cm_flipped), annot=True, cmap="RdYlGn", fmt='g', xticklabels=['1', '0'], yticklabels=['1', '0'])
    plt.title(f'Konfuziona matrica za {name} sa TOP atributima', y=1.1)
    plt.ylabel('Stvarna klasa')
    plt.xlabel('Predikcija')
    plt.savefig(f"{name}_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()

    # ISPIS RESENJA POSLE TUNINGA ZA SVE I ZA TOP ATRBIIUTE
    print(f"ALL -> Tacnost: {acc * 100:.2f} | Preciznost: {precision:.2f} | Recall: {recall:.2f} | F1: {f1:.2f}")

    print(f"TOP -> Tacnost: {acc_fs * 100:.2f} | Preciznost: {precision_fs:.2f} | Recall: {recall_fs:.2f} | F1: {f1_fs:.2f}")


# * * * PRIKAZ REZULTATA MODELA SA SVIM ATRIBUTIMA VS SA TOP ATRIBUTIMA * * *
selected_models = ["LogisticRegression", "RandomForestClassifier", "ExtraTreesClassifier", "SVC"]

df_plot = pd.DataFrame(results_rows)
df_plot = df_plot[df_plot["Model"].isin(selected_models)]

model_order = df_plot["Model"].unique().tolist()

metrics = ["Accuracy", "Precision", "Recall", "F1"]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
axes = axes.flatten()

for ax, metric in zip(axes, metrics):
    wide = df_plot.pivot(index="Model", columns="Set", values=metric).reindex(model_order).fillna(0.0)

    x = np.arange(len(wide.index))
    width = 0.35

    bars_all = ax.bar(
        x - width/2,
        wide.get("ALL", pd.Series(0, index=wide.index)),
        width,
        label="ALL",
        color="#FF6F00"
    )
    bars_top = ax.bar(
        x + width/2,
        wide.get("TOP", pd.Series(0, index=wide.index)),
        width,
        label="TOP",
        color="#00BFA6"
    )

    ax.set_title(f"{metric} – ALL vs TOP (posle tuninga)")
    ax.set_ylabel(f"{metric} (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(wide.index, rotation=25, ha="right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)

    # vrednosti iznad stubova (%.2f)
    for rects in (bars_all, bars_top):
        for r in rects:
            val = r.get_height()
            ax.text(r.get_x() + r.get_width()/2, val + 0.5, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

# zajednička legenda (jednom)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)

plt.tight_layout(rect=(0, 0.05, 1, 1))
plt.savefig("ALL_vs_TOP_metrics_grid.png", dpi=300, bbox_inches="tight")
plt.close()

# kod u kom sam balansiranje radio na pravilan nacin, radio sam feature eng, nisam brisao redove za bmi, bllood pressure u kojima ima nanova (PROVERI JEL SI PROMENIO OVO)
# glavni su mi ovaj kod (kada radim pravilno balansiranje) i main2.py (kada radim nepravilno balsniranje)