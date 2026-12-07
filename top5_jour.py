import os
import json
import math
import requests
from datetime import datetime, timezone, timedelta

API_KEY = os.environ.get("ODDS_API_KEY", "").strip()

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

SEUIL_VARIATION_ANORMALE = 4.0
SEUIL_CHOC_RAPIDE = 2.5
SEUIL_PROBA_1_OU_2 = 38.0
SEUIL_PROBA_NUL = 28.0
SEUIL_EV_MIN_PCT = 1.5


def charger_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def predire_probas_continues(c1_o, cn_o, c2_o, c1, cn, c2, params):
    inv1, invn, inv2 = 1.0 / c1, 1.0 / cn, 1.0 / c2
    somme = inv1 + invn + inv2
    p1_c, pn_c, p2_c = inv1 / somme, invn / somme, inv2 / somme

    diff1 = ((1.0 / c1) - (1.0 / c1_o)) * 100.0
    diffn = ((1.0 / cn) - (1.0 / cn_o)) * 100.0
    diff2 = ((1.0 / c2) - (1.0 / c2_o)) * 100.0

    feats = [p1_c, pn_c, p2_c, diff1, diffn, diff2, p1_c - p2_c]
    mean = params["mean"]
    std = params["std"]
    W = params["W"]
    b = params["b"]

    xn = [(feats[i] - mean[i]) / std[i] for i in range(len(feats))]
    logits = [
        sum(xn[i] * W[i][k] for i in range(len(feats))) + b[k]
        for k in range(3)
    ]
    max_l = max(logits)
    exps = [math.exp(l - max_l) for l in logits]
    s = sum(exps)
    probs = [e / s for e in exps]
    return {
        "prob_1": round(probs[0] * 100.0, 1),
        "prob_n": round(probs[1] * 100.0, 1),
        "prob_2": round(probs[2] * 100.0, 1),
        "diff1": diff1,
        "diffn": diffn,
        "diff2": diff2,
    }


def extraire_cotes_1n2(event):
    home = event.get("home_team")
    away = event.get("away_team")
    bookmakers = event.get("bookmakers", [])
    if not bookmakers:
        return None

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

    payload = charger_json(MODEL_FILE, {})
    params_continu = payload.get("modele_continu") if isinstance(payload, dict) else None
    if not params_continu:
        raise RuntimeError(f"{MODEL_FILE} ne contient pas 'modele_continu'. Lancez d'abord generer_modele.py.")

    etat = charger_json(ETAT_FILE, {})
    now = datetime.now(timezone.utc)
    horizon_max = now + timedelta(hours=24)

    etat_nettoye = {}
    for mid, info in etat.items():
        try:
            start_dt = datetime.fromisoformat(info["commence_time"].replace("Z", "+00:00"))
            if start_dt > now - timedelta(minutes=15):
                etat_nettoye[mid] = info
        except Exception:
            pass
    etat = etat_nettoye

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
        o, p, l = rec["open"], rec["prev"], rec["last"]

        pred = predire_probas_continues(o["1"], o["N"], o["2"], l["1"], l["N"], l["2"], params_continu)

        choc1 = ((1 / l["1"]) - (1 / p["1"])) * 100
        chocn = ((1 / l["N"]) - (1 / p["N"])) * 100
        choc2 = ((1 / l["2"]) - (1 / p["2"])) * 100

        anomalies = []
        for label, d_glob, d_rapide in [
            ("1", pred["diff1"], choc1),
            ("N", pred["diffn"], chocn),
            ("2", pred["diff2"], choc2),
        ]:
            if abs(d_glob) >= SEUIL_VARIATION_ANORMALE:
                sens = "Forte baisse cote" if d_glob > 0 else "Forte hausse cote"
                anomalies.append(f"{label}: {sens} ({d_glob:+.1f} pts)")
            elif abs(d_rapide) >= SEUIL_CHOC_RAPIDE:
                sens = "Choc baisse récent" if d_rapide > 0 else "Choc hausse récent"
                anomalies.append(f"{label}: {sens} ({d_rapide:+.1f} pts)")

        issues = [
            ("Victoire 1", pred["prob_1"], l["1"], o["1"], pred["diff1"], SEUIL_PROBA_1_OU_2),
            ("Match Nul", pred["prob_n"], l["N"], o["N"], pred["diffn"], SEUIL_PROBA_NUL),
            ("Victoire 2", pred["prob_2"], l["2"], o["2"], pred["diff2"], SEUIL_PROBA_1_OU_2),
        ]

        for nom_issue, prob_est, cote_act, cote_ouv, diff_pts, seuil_p in issues:
            ev_pct = ((prob_est / 100.0) * cote_act - 1.0) * 100.0
            if ev_pct >= SEUIL_EV_MIN_PCT and prob_est >= seuil_p:
                score = ev_pct * (prob_est / 50.0)
                candidats.append({
                    "match": rec["match"],
                    "ligue": rec["sport"],
                    "coup_envoi_utc": rec["commence_time"],
                    "minutes_avant_match": round(minutes_avant),
                    "pari_conseille": nom_issue,
                    "cote_actuelle": cote_act,
                    "cote_ouverture": cote_ouv,
                    "prob_historique": prob_est,
                    "ev_pct": round(ev_pct, 1),
                    "variation_pts": round(diff_pts, 1),
                    "profil": f"Modèle continu (1:{pred['prob_1']}% | N:{pred['prob_n']}% | 2:{pred['prob_2']}%)",
                    "variation_anormale": len(anomalies) > 0,
                    "details_anomalies": anomalies,
                    "score": round(score, 2),
                })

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
            "backtest": payload.get("backtest", {}),
            "top5": top5,
        }, f, ensure_ascii=False, indent=2)

    print(f"Suivi mis à jour ({len(etat)} matchs) | Top 5 généré ({len(top5)} sélections).")


if __name__ == "__main__":
    main()
