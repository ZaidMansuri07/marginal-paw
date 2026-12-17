"""Step 23: small support files for the web app.
  app/models/calibration.json - turns a raw model score into honest plain words:
      * percentile among past listings (101 quantiles of never-seen predictions)
      * for each tenth of past listings by score: how many really waited 100+ days / were adopted within a month
      * descriptive patterns used for tips (photo count, description length, name), straight from the data;
        these are correlations in past listings, shown as such, never as promises
  (app/models/labels.json moved to 24_app_labels.py: only the IDs the model uses, no copy of the label CSVs.)
All from out-of-fold predictions of the shipped model (data/oof_app_E.npy)."""
import os, sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adoption_common as ac

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
DATA = _MAIN + "/data"
OUT = os.environ.get("APP_MODELS_OUT", _MAIN + "/app/models")
df = pd.read_csv(ac.ROOT + r"\train\train.csv")
y = df.AdoptionSpeed.values
oof = np.load(DATA + "\\" + os.environ.get("OOF", "oof_app_E.npy"))
assert len(oof) == len(df)
stuck, month = (y == 4), (y <= 2)

q = np.quantile(oof, np.linspace(0, 1, 101))
edges = np.quantile(oof, np.linspace(0, 1, 11))
bins = np.clip(np.searchsorted(edges, oof, side="right") - 1, 0, 9)
tenths = [{"pets": int((bins == b).sum()), "waited_100_days_pct": round(100 * stuck[bins == b].mean(), 1),
           "adopted_within_month_pct": round(100 * month[bins == b].mean(), 1)} for b in range(10)]
for b, t in enumerate(tenths):
    print(f"tenth {b + 1:2d}: {t['pets']:5d} pets | waited 100+ days {t['waited_100_days_pct']:5.1f}% | adopted within a month {t['adopted_within_month_pct']:5.1f}%")

words = df.Description.fillna("").str.split().str.len()


def pattern(mask_list):
    return [{"label": lab, "pets": int(m.sum()), "waited_100_days_pct": round(100 * stuck[m].mean(), 1),
             "adopted_within_month_pct": round(100 * month[m].mean(), 1)} for lab, m in mask_list]


patterns = {
    "photos": pattern([("0", df.PhotoAmt == 0), ("1-2", df.PhotoAmt.between(1, 2)), ("3-5", df.PhotoAmt.between(3, 5)),
                       ("6+", df.PhotoAmt >= 6)]),
    "description_words": pattern([("under 20", words < 20), ("20-59", words.between(20, 59)), ("60-149", words.between(60, 149)),
                                  ("150+", words >= 150)]),
    "name": pattern([("no name", df.Name.isna()), ("has a name", df.Name.notna())]),
}
for k, v in patterns.items():
    print(k, [(p["label"], p["waited_100_days_pct"]) for p in v])

cal = {"source": "never-seen (rescuer-grouped out-of-fold) predictions of the shipped model on 14,993 past Malaysian listings (2018 data)",
       "percentiles": [float(v) for v in q], "tenth_edges": [float(v) for v in edges], "tenths": tenths,
       "overall": {"waited_100_days_pct": round(100 * stuck.mean(), 1), "adopted_within_month_pct": round(100 * month.mean(), 1)},
       "patterns": patterns,
       "notes": {"kittens": "stuck kittens (0-3 months) are often missed: only 18% of them are flagged (script 21)",
                 "flag": "flag = top 20% of predicted risk among past listings; 60% of flagged pets really waited 100+ days"}}
json.dump(cal, open(OUT + r"\calibration.json", "w"), indent=1)

# labels.json is written by 24_app_labels.py (only the IDs the model uses: rule 4b, no copy of the label CSVs).
print("wrote calibration.json", os.path.getsize(OUT + r"\calibration.json"), "bytes")
