import os
import json
import requests
from datetime import datetime, timezone, timedelta

# Clé API à stocker dans GitHub Secrets sous le nom ODDS_API_KEY
API_KEY = os.environ.get("ODDS_API_KEY", "").strip()

# Championnats correspondant à ton modèle historique (F1, E0, SP1, I1, D1)
SPORTS = [
    "soccer_france_ligue_one",
    "soccer_epl",
    "soccer_spain_la_liga",
    "soccer_italy_serie_a",
    "soccer_germany_bundesliga",
]

ETAT_FILE = "etat_jour.json"
MODEL_FILE = "model_data.json"
TOP5_FILE = "top5.json"

# Seuils configurables
SEUIL_VARIATION_ANORMALE = 4.0  # Écart >= 4.0 pts de proba implicite (ouverture -> actuel ou récent)
SEUIL_CHOC_RAPIDE = 2.5         # Écart >= 2.5 pts entre deux relevés consécutifs
MIN_MATCHS_HISTORIQUES = 20     # Fiabilité minimale de l'échantillon historique


def cat_amp(diff):
    if diff >= 3.0:
        return "Forte Baisse"
    if diff > 0.5:
        return "Légère Baisse"
    if diff <= -3.0:
        return "Forte Hausse"
    if diff < -0.5:
        return "Légère Hausse"
    return "Stable"


def cat_tranche(cote):
    if cote < 1.50:
        return "1.00-1.50"
    if cote < 2.00:
        return "1.50-2.00"
    if cote < 2.80:
        return "2.00-2.80"
    if cote < 4.00:
        return "2.80-4.00"
    return "4.00+"


def charger_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def extraire_cotes_1n2(event):
    home = event.get("home_team")
    away = event.get("away_team")
    bookmakers = event.get("bookmakers", [])
    if not bookmakers:
        return None

    # Priorité à Pinnacle si présent, sinon premier bookmaker disponible
    bm = next((b for b in bookmakers if b.get("key") == "pinnacle"), bookmakers[0])
    h2h = next((m for m in bm.get("markets", []) if m.get("key") == "h2h"), None)
    if not h2h:
        return None

    c1 = cn = c2 = None
    for out in h2h.get("outcomes", []):
        name = out.get("name")
        price = out.get("price")
        if name == home:
            c1 = float(price)
        elif name == away:
            c2 = float(price)
        elif name == "Draw":
            cn = float(price)

    if c1 and cn and c2 and c1 > 1 and cn > 1 and c2 > 1:
        return {"1": c1, "N": cn, "2": c2, "bookmaker": bm.get("title", bm.get("key"))}
    return None


def main():
    if not API_KEY:
        raise RuntimeError("Variable d'environnement ODDS_API_KEY manquante.")

    modele = charger_json(MODEL_FILE, [])
    if not modele:
        raise RuntimeError(f"{MODEL_FILE} est vide ou introuvable.")

    etat = charger_json(ETAT_FILE, {})
    now = datetime.now(timezone.utc)
    horizon_max = now + timedelta(hours=24)

    # 1. Purge automatique des matchs déjà commencés (empreinte disque minimale)
    etat_nettoye = {}
    for mid, info in etat.items():
        try:
            start_dt = datetime.fromisoformat(info["commence_time"].replace("Z", "+00:00"))
            if start_dt > now - timedelta(minutes=15):
                etat_nettoye[mid] = info
        except Exception:
            pass
    etat = etat_nettoye

    # 2. Récupération des matchs à venir sur les 5 ligues
    evenements = []
    for sport in SPORTS:
        url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds/"
        params = {
            "apiKey": API_KEY,
            "regions": "eu",
            "markets": "h2h",
            "oddsFormat": "decimal",
            "commenceTimeFrom": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "commenceTimeTo": horizon_max.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code == 200:
            evenements.extend(resp.json())
        else:
            print(f"Avertissement API ({sport}) : HTTP {resp.status_code}")

    # 3. Mise à jour des 3 états par match (open, prev, last) et détection d'anomalies
    candidats = []
    for ev in evenements:
        mid = ev["id"]
        cotes = extraire_cotes_1n2(ev)
        if not cotes:
            continue

        start_dt = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        minutes_avant = (start_dt - now).total_seconds() / 60.0

        if mid not in etat:
            etat[mid] = {
                "match": f"{ev['home_team']} vs {ev['away_team']}",
                "sport": ev.get("sport_title", ""),
                "commence_time": ev["commence_time"],
                "open": cotes,
                "prev": cotes,
                "last": cotes,
                "updated_at": now.isoformat(),
            }
        else:
            etat[mid]["prev"] = etat[mid]["last"]
            etat[mid]["last"] = cotes
            etat[mid]["updated_at"] = now.isoformat()

        rec = etat[mid]
        o = rec["open"]
        p = rec["prev"]
        l = rec["last"]

        # Variations globales depuis l'ouverture (en pts de probabilité implicite)
        diff1 = ((1 / l["1"]) - (1 / o["1"])) * 100
        diffn = ((1 / l["N"]) - (1 / o["N"])) * 100
        diff2 = ((1 / l["2"]) - (1 / o["2"])) * 100

        # Variations récentes (entre le relevé précédent et l'actuel)
        choc1 = ((1 / l["1"]) - (1 / p["1"])) * 100
        chocn = ((1 / l["N"]) - (1 / p["N"])) * 100
        choc2 = ((1 / l["2"]) - (1 / p["2"])) * 100

        anomalies = []
        for label, d_glob, d_rapide in [("1", diff1, choc1), ("N", diffn, chocn), ("2", diff2, choc2)]:
            if abs(d_glob) >= SEUIL_VARIATION_ANORMALE:
                sens = "Forte baisse cote" if d_glob > 0 else "Forte hausse cote"
                anomalies.append(f"{label}: {sens} ({d_glob:+.1f} pts)")
            elif abs(d_rapide) >= SEUIL_CHOC_RAPIDE:
                sens = "Choc baisse récent" if d_rapide > 0 else "Choc hausse récent"
                anomalies.append(f"{label}: {sens} ({d_rapide:+.1f} pts)")

        tranche = cat_tranche(l["1"])
        amp1 = cat_amp(diff1)
        amp2 = cat_amp(diff2)

        profil = next(
            (m for m in modele if m["Tranche_1"] == tranche and m["Amp_1"] == amp1 and m["Amp_2"] == amp2),
            None,
        )
        if not profil or profil["matchs"] < MIN_MATCHS_HISTORIQUES:
            continue

        # Évaluer chacune des 3 issues (1, N, 2) pour ce match
        issues = [
            ("Victoire 1", profil["prob_1"], l["1"], diff1),
            ("Match Nul", profil["prob_n"], l["N"], diffn),
            ("Victoire 2", profil["prob_2"], l["2"], diff2),
        ]

        for nom_issue, prob_hist, cote_act, diff_issue in issues:
            ev_val = (prob_hist / 100.0) * cote_act - 1.0
            # Score combinant Value (EV), probabilité historique et confiance d'échantillon
            confiance = min(profil["matchs"] / 100.0, 1.0)
            score = ev_val * 100 * confiance

            if ev_val > 0 and prob_hist >= 40.0:
                candidats.append({
                    "match": rec["match"],
                    "ligue": rec["sport"],
                    "coup_envoi_utc": rec["commence_time"],
                    "minutes_avant_match": round(minutes_avant),
                    "pari_conseille": nom_issue,
                    "cote_actuelle": cote_act,
                    "cote_ouverture": o["1"] if nom_issue == "Victoire 1" else (o["N"] if nom_issue == "Match Nul" else o["2"]),
                    "prob_historique": prob_hist,
                    "ev_pct": round(ev_val * 100, 1),
                    "matchs_historiques": profil["matchs"],
                    "profil": f"{tranche} | 1:{amp1} | 2:{amp2}",
                    "variation_anormale": len(anomalies) > 0,
                    "details_anomalies": anomalies,
                    "score": round(score, 2),
                })

    # Tri par score décroissant et sélection du Top 5 (un seul pari max par match)
    candidats.sort(key=lambda x: x["score"], reverse=True)
    top5 = []
    matchs_vus = set()
    for c in candidats:
        if c["match"] not in matchs_vus:
            top5.append(c)
            matchs_vus.add(c["match"])
        if len(top5) == 5:
            break

    with open(ETAT_FILE, "w", encoding="utf-8") as f:
        json.dump(etat, f, ensure_ascii=False, indent=2)

    with open(TOP5_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "genere_le_utc": now.isoformat(),
            "nb_matchs_suivis": len(etat),
            "top5": top5,
        }, f, ensure_ascii=False, indent=2)

    print(f"Suivi mis à jour ({len(etat)} matchs) | Top 5 généré ({len(top5)} sélections).")


if __name__ == "__main__":
    main()