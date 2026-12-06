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
                df = pd.read_csv(StringIO(resp.content.decode('latin1')), on_bad_lines='skip')
                cols = ['FTR', 'PSH', 'PSD', 'PSA', 'PSCH', 'PSCD', 'PSCA']
                if all(c in df.columns for c in cols):
                    sub = df[cols].dropna()
                    # Filtrer les cotes invalides (<= 1.0)
                    sub = sub[(sub['PSH'] > 1) & (sub['PSCH'] > 1) & (sub['PSA'] > 1) & (sub['PSCA'] > 1)]
                    donnees.append(sub)
        except Exception as e:
            print(f"Ignoré ({ligue} {saison}) : {e}")

if not donnees:
    raise RuntimeError("Aucune donnée n'a pu être récupérée. Vérifiez les URLs ou la connexion.")

df = pd.concat(donnees, ignore_index=True)

# Calcul des variations en points de probabilité implicite
df['Diff_1'] = ((1 / df['PSCH']) - (1 / df['PSH'])) * 100
df['Diff_2'] = ((1 / df['PSCA']) - (1 / df['PSA'])) * 100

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

stats.to_json("model_data.json", orient="records", indent=2, force_ascii=False)
print(f"Export terminé : {len(stats)} profils générés à partir de {len(df)} matchs.")
