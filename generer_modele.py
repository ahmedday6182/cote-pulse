import json
import numpy as np
import pandas as pd
import requests
from io import StringIO

ligues = ['F1', 'E0', 'SP1', 'I1', 'D1']
saisons = [f"{str(a)[2:]}{str(a+1)[2:]}" for a in range(2012, 2027)]
donnees = []

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

for ligue in ligues:
    for saison in saisons:
        url = f"https://www.football-data.co.uk/mmz4281/{saison}/{ligue}.csv"
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            if resp.status_code == 200:
                df_s = pd.read_csv(StringIO(resp.content.decode('latin1')), on_bad_lines='skip')
                cols = ['FTR', 'PSH', 'PSD', 'PSA', 'PSCH', 'PSCD', 'PSCA']
                if all(c in df_s.columns for c in cols):
                    sub = df_s[cols].dropna().copy()
                    sub = sub[
                        (sub['PSH'] > 1) & (sub['PSD'] > 1) & (sub['PSA'] > 1)
                        & (sub['PSCH'] > 1) & (sub['PSCD'] > 1) & (sub['PSCA'] > 1)
                    ]
                    sub['Saison_Debut'] = int(f"20{saison[:2]}")
                    donnees.append(sub)
        except Exception as e:
            print(f"Ignoré ({ligue} {saison}) : {e}")

if not donnees:
    raise RuntimeError("Aucune donnée n'a pu être récupérée. Vérifiez les URLs ou la connexion.")

df = pd.concat(donnees, ignore_index=True)

def probas_sans_marge(c1, cn, c2):
    inv1, invn, inv2 = 1.0 / c1, 1.0 / cn, 1.0 / c2
    somme = inv1 + invn + inv2
    return inv1 / somme, invn / somme, inv2 / somme

p1_c, pn_c, p2_c = probas_sans_marge(df['PSCH'].values, df['PSCD'].values, df['PSCA'].values)
df['p1_c'] = p1_c
df['pn_c'] = pn_c
df['p2_c'] = p2_c

df['Diff_1'] = ((1 / df['PSCH']) - (1 / df['PSH'])) * 100
df['Diff_N'] = ((1 / df['PSCD']) - (1 / df['PSD'])) * 100
df['Diff_2'] = ((1 / df['PSCA']) - (1 / df['PSA'])) * 100

def extraire_features(dataframe):
    return np.column_stack([
        dataframe['p1_c'].values,
        dataframe['pn_c'].values,
        dataframe['p2_c'].values,
        dataframe['Diff_1'].values,
        dataframe['Diff_N'].values,
        dataframe['Diff_2'].values,
        dataframe['p1_c'].values - dataframe['p2_c'].values,
    ])

def softmax(z):
    z_shift = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def entrainer_multinomial(X, y_idx, lr=0.15, epochs=1200, l2=1e-3):
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    Xn = (X - mean) / std
    n, d = Xn.shape
    k = 3
    W = np.zeros((d, k))
    b = np.zeros(k)
    Y = np.eye(k)[y_idx]

    for _ in range(epochs):
        logits = Xn @ W + b
        probs = softmax(logits)
        grad_logits = (probs - Y) / n
        grad_W = Xn.T @ grad_logits + l2 * W
        grad_b = grad_logits.sum(axis=0)
        W -= lr * grad_W
        b -= lr * grad_b

    return {"mean": mean.tolist(), "std": std.tolist(), "W": W.tolist(), "b": b.tolist()}

def predire_multinomial(X, params):
    mean = np.array(params["mean"])
    std = np.array(params["std"])
    W = np.array(params["W"])
    b = np.array(params["b"])
    Xn = (X - mean) / std
    return softmax(Xn @ W + b)

map_y = {'H': 0, 'D': 1, 'A': 2}
y_all = df['FTR'].map(map_y).values
X_all = extraire_features(df)

# Backtest historique (Train <= 2022 vs Test >= 2023)
mask_train = df['Saison_Debut'] <= 2022
mask_test = df['Saison_Debut'] >= 2023

backtest_info = {}
if mask_train.sum() > 500 and mask_test.sum() > 100:
    params_bt = entrainer_multinomial(X_all[mask_train], y_all[mask_train])
    probs_test = predire_multinomial(X_all[mask_test], params_bt)
    y_test = y_all[mask_test]
    df_test = df[mask_test].reset_index(drop=True)

    eps = 1e-12
    ll_modele = float(-np.mean(np.log(probs_test[np.arange(len(y_test)), y_test] + eps)))
    probs_marche = df_test[['p1_c', 'pn_c', 'p2_c']].values
    ll_marche = float(-np.mean(np.log(probs_marche[np.arange(len(y_test)), y_test] + eps)))

    gains = []
    cotes_cols = ['PSCH', 'PSCD', 'PSCA']
    for i in range(len(df_test)):
        for j, col_c in enumerate(cotes_cols):
            p_est = probs_test[i, j]
            cote = df_test.loc[i, col_c]
            ev = p_est * cote - 1.0
            if ev > 0.02 and p_est >= 0.28:
                gains.append((cote - 1.0) if y_test[i] == j else -1.0)

    roi_bt = round((sum(gains) / len(gains)) * 100, 2) if gains else 0.0
    backtest_info = {
        "matchs_test": int(mask_test.sum()),
        "log_loss_modele": round(ll_modele, 4),
        "log_loss_marche": round(ll_marche, 4),
        "paris_simules_ev_2pct": len(gains),
        "roi_simule_pct": roi_bt,
    }
    print(f"Backtest (2023+) : {len(gains)} paris simulés | ROI = {roi_bt}% | LogLoss modèle={ll_modele:.4f} vs marché={ll_marche:.4f}")

modele_continu = entrainer_multinomial(X_all, y_all)

def cat_amp(diff):
    if diff >= 3.0: return "Forte Baisse"
    elif diff > 0.5: return "Légère Baisse"
    elif diff <= -3.0: return "Forte Hausse"
    elif diff < -0.5: return "Légère Hausse"
    return "Stable"

def cat_tranche(cote):
    if cote < 1.50: return "1.00-1.50"
    elif cote < 2.00: return "1.50-2.00"
    elif cote < 2.80: return "2.00-2.80"
    elif cote < 4.00: return "2.80-4.00"
    return "4.00+"

df['Tranche_1'] = df['PSCH'].apply(cat_tranche)
df['Amp_1'] = df['Diff_1'].apply(cat_amp)
df['Amp_2'] = df['Diff_2'].apply(cat_amp)

groupe = df.groupby(['Tranche_1', 'Amp_1', 'Amp_2'], observed=True)
stats = groupe.agg(
    matchs=('FTR', 'count'),
    prob_1=('FTR', lambda x: round((x == 'H').mean() * 100, 1)),
    prob_n=('FTR', lambda x: round((x == 'D').mean() * 100, 1)),
    prob_2=('FTR', lambda x: round((x == 'A').mean() * 100, 1)),
    cote_1=('PSCH', lambda x: round(x.mean(), 2)),
    cote_n=('PSCD', lambda x: round(x.mean(), 2)),
    cote_2=('PSCA', lambda x: round(x.mean(), 2))
).reset_index()

export_payload = {
    "nb_matchs_total": int(len(df)),
    "backtest": backtest_info,
    "modele_continu": modele_continu,
    "profils": stats.to_dict(orient="records"),
}

with open("model_data.json", "w", encoding="utf-8") as f:
    json.dump(export_payload, f, ensure_ascii=False, indent=2)

print(f"Export terminé : modèle continu + {len(stats)} profils générés à partir de {len(df)} matchs.")
