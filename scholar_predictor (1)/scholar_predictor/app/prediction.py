"""
The actual prediction engine.

Nothing in here is hand-tuned. These coefficients came from Ridge Regression
and Logistic Regression models fitted on the real capstone dataset
(998,505 training rows) and evaluated on a genuinely held-out 230,333-row
test set:

    h-index model         -> Test R^2 = 0.9037   (MAE = 4.77)
    composite score model -> Test R^2 = 0.7154   (MAE = 0.145)
    rank-improve model    -> Test AUC = 0.765    (Accuracy = 0.642, vs 0.566 baseline)

"""

import math

CONT_FEATURES = [
    "total_citations", "num_publications", "n_citing_papers", "hm_index",
    "career_length", "citations_per_pub", "publications_per_year",
    "self_pct", "collab_intensity",
]

H_COEFS = {
    "total_citations": 0.001020,
    "num_publications": -0.000623,
    "n_citing_papers": -0.000560,
    "hm_index": 1.204864,
    "career_length": 0.009099,
    "citations_per_pub": -0.005931,
    "publications_per_year": 0.218511,
    "self_pct": -3.309855,
    "collab_intensity": 28.554992,
    "field_0": -0.113607,
    "field_1": 2.062920,
    "field_2": 5.556307,
    "field_3": -1.100597,
    "field_4": 1.505295,
    "field_5": 4.976399,
    "field_6": -1.992482,
    "field_7": 1.362028,
    "field_8": -0.540078,
    "field_9": 0.482978,
    "field_10": -1.327869,
    "field_11": -1.973340,
    "field_12": -2.109635,
    "field_13": -1.884167,
    "field_14": -2.925761,
    "field_15": 0.539089,
    "field_16": 1.040994,
    "field_17": 0.243384,
    "field_18": -1.875070,
    "field_19": -1.926786,
    "intercept": -0.991210,
}

C_COEFS = {
    "total_citations": -0.000001,
    "num_publications": -0.000296,
    "n_citing_papers": 0.000003,
    "hm_index": 0.026922,
    "career_length": 0.001174,
    "citations_per_pub": 0.000350,
    "publications_per_year": -0.001420,
    "self_pct": -0.079550,
    "collab_intensity": -0.201358,
    "h_index": 0.005561,
    "field_0": -0.038236,
    "field_1": 0.070325,
    "field_2": 0.077848,
    "field_3": -0.018123,
    "field_4": -0.042501,
    "field_5": 0.058573,
    "field_6": -0.049366,
    "field_7": 0.085342,
    "field_8": 0.141131,
    "field_9": -0.085523,
    "field_10": -0.062348,
    "field_11": -0.072416,
    "field_12": -0.018608,
    "field_13": 0.072282,
    "field_14": -0.077829,
    "field_15": 0.078729,
    "field_16": 0.136908,
    "field_17": 0.048130,
    "field_18": 0.064409,
    "field_19": -0.368727,
    "intercept": 2.824390,
}

R_COEFS = {
    "total_citations": -0.000025,
    "num_publications": -0.001408,
    "n_citing_papers": 0.000042,
    "hm_index": 0.020767,
    "career_length": -0.035449,
    "citations_per_pub": 0.000019,
    "publications_per_year": 0.088658,
    "self_pct": 1.848396,
    "collab_intensity": 0.198532,
    "field_0": -0.357051,
    "field_1": -0.450925,
    "field_2": -0.969890,
    "field_3": 0.550010,
    "field_4": -1.018932,
    "field_5": -0.673461,
    "field_6": 1.342971,
    "field_7": -0.292101,
    "field_8": 0.483842,
    "field_9": -0.480132,
    "field_10": -0.286803,
    "field_11": 0.925260,
    "field_12": -0.324974,
    "field_13": -0.169938,
    "field_14": 1.369034,
    "field_15": -1.016662,
    "field_16": 0.073926,
    "field_17": -0.242666,
    "field_18": 0.710392,
    "field_19": 0.371968,
    "intercept": -0.214325,
}

# Real percentile breakpoints per field, computed from the actual population
# (not estimated). Keys are percentiles, values are the h-index at that
# percentile within the field.
FIELD_PCT_TABLE = {
    0: {1: 15.0, 5: 19.0, 10: 22.0, 25: 27.0, 50: 34.0, 75: 43.0, 90: 53.0, 95: 60.0, 99: 79.0},
    1: {1: 16.0, 5: 21.0, 10: 25.0, 25: 31.0, 50: 40.0, 75: 50.0, 90: 63.0, 95: 72.0, 99: 96.0},
    2: {1: 19.0, 5: 27.0, 10: 31.0, 25: 38.0, 50: 49.0, 75: 62.0, 90: 79.0, 95: 92.0, 99: 126.8},
    3: {1: 8.0, 5: 15.0, 10: 18.0, 25: 22.0, 50: 29.0, 75: 37.0, 90: 48.0, 95: 57.0, 99: 77.0},
    4: {1: 15.0, 5: 21.0, 10: 24.0, 25: 31.0, 50: 40.0, 75: 53.0, 90: 67.0, 95: 79.0, 99: 109.0},
    5: {1: 14.0, 5: 21.0, 10: 26.0, 25: 35.0, 50: 47.0, 75: 62.0, 90: 79.0, 95: 93.0, 99: 126.0},
    6: {1: 6.0, 5: 7.0, 10: 8.0, 25: 11.0, 50: 19.0, 75: 26.0, 90: 33.0, 95: 38.0, 99: 52.0},
    7: {1: 17.0, 5: 23.0, 10: 27.0, 25: 34.0, 50: 43.0, 75: 54.0, 90: 67.0, 95: 76.0, 99: 99.0},
    8: {1: 13.0, 5: 18.0, 10: 20.0, 25: 24.0, 50: 30.0, 75: 38.0, 90: 47.0, 95: 54.0, 99: 71.0},
    9: {1: 12.0, 5: 16.0, 10: 19.0, 25: 25.0, 50: 35.0, 75: 47.0, 90: 62.0, 95: 73.0, 99: 105.0},
    10: {1: 10.0, 5: 15.0, 10: 17.0, 25: 22.0, 50: 30.0, 75: 39.0, 90: 51.0, 95: 60.0, 99: 83.0},
    11: {1: 7.0, 5: 8.0, 10: 10.0, 25: 12.0, 50: 17.0, 75: 26.0, 90: 36.0, 95: 43.0, 99: 63.0},
    12: {1: 10.0, 5: 15.0, 10: 17.0, 25: 22.0, 50: 29.0, 75: 38.0, 90: 49.0, 95: 58.0, 99: 82.0},
    13: {1: 12.0, 5: 16.0, 10: 18.0, 25: 22.0, 50: 27.0, 75: 35.0, 90: 45.0, 95: 53.0, 99: 75.0},
    14: {1: 7.0, 5: 9.0, 10: 10.0, 25: 12.0, 50: 16.0, 75: 21.0, 90: 28.0, 95: 33.0, 99: 43.0},
    15: {1: 15.0, 5: 20.0, 10: 24.0, 25: 30.0, 50: 40.0, 75: 52.0, 90: 69.0, 95: 84.0, 99: 118.0},
    16: {1: 15.0, 5: 21.0, 10: 25.0, 25: 31.0, 50: 40.0, 75: 51.0, 90: 66.0, 95: 77.0, 99: 100.0},
    17: {1: 13.0, 5: 17.0, 10: 20.0, 25: 26.0, 50: 34.0, 75: 46.0, 90: 58.0, 95: 68.0, 99: 89.0},
    18: {1: 9.0, 5: 13.0, 10: 15.0, 25: 18.0, 50: 24.0, 75: 30.0, 90: 39.0, 95: 45.0, 99: 61.12},
    19: {1: 4.0, 5: 6.0, 10: 7.0, 25: 8.0, 50: 10.0, 75: 13.0, 90: 16.0, 95: 18.0, 99: 23.0},
}

# Population averages from the real training set. These aren't used for
# prediction — only so contribution_breakdown() can say "your value vs a
# typical scholar" in a way that's actually grounded in the data.
FEATURE_MEANS = {
    "total_citations": 9756.5136, "num_publications": 201.0766,
    "n_citing_papers": 6881.5493, "hm_index": 19.7038,
    "career_length": 35.1831, "citations_per_pub": 52.0236,
    "publications_per_year": 5.8669, "self_pct": 0.1336,
    "collab_intensity": 0.3815,
}

FEATURE_LABELS = {
    "total_citations": "Total citations", "num_publications": "Publication count",
    "n_citing_papers": "Distinct citing papers", "hm_index": "Fractional h-index",
    "career_length": "Career length", "citations_per_pub": "Citations per paper",
    "publications_per_year": "Publication rate", "self_pct": "Self-citation rate",
    "collab_intensity": "Collaboration intensity",
}


def predict_h_index(f):
    h = H_COEFS["intercept"]
    for feat in CONT_FEATURES:
        h += H_COEFS[feat] * f[feat]
    h += H_COEFS.get(f"field_{int(f['field_encoded'])}", 0.0)
    h = max(1, round(h))
    if f["num_publications"] >= 1:
        h = min(h, int(f["num_publications"]))
    return h


def predict_c_score(h, f):
    c = C_COEFS["intercept"]
    for feat in CONT_FEATURES:
        c += C_COEFS[feat] * f[feat]
    c += C_COEFS["h_index"] * h
    c += C_COEFS.get(f"field_{int(f['field_encoded'])}", 0.0)
    return round(max(2.0, min(5.7, c)), 3)


def predict_improvement(f):
    z = R_COEFS["intercept"]
    for feat in CONT_FEATURES:
        z += R_COEFS[feat] * f[feat]
    z += R_COEFS.get(f"field_{int(f['field_encoded'])}", 0.0)
    prob = 1 / (1 + math.exp(-max(-40, min(40, z))))
    return round(max(0.02, min(0.98, prob)), 4)


def field_percentile(h, field_encoded):
    table = FIELD_PCT_TABLE.get(int(field_encoded))
    if not table:
        return 50
    points = sorted(table.items())
    if h <= points[0][1]:
        return max(1, points[0][0])
    if h >= points[-1][1]:
        return min(99, points[-1][0])
    for i in range(len(points) - 1):
        p0, h0 = points[i]
        p1, h1 = points[i + 1]
        if h0 <= h <= h1:
            if h1 == h0:
                return p0
            frac = (h - h0) / (h1 - h0)
            return round(p0 + frac * (p1 - p0))
    return 50


def contribution_breakdown(f, coefs):
    """
    For each input feature, how much is it pulling this person's prediction
    above or below what an average scholar in the dataset would get?

    contribution = coefficient * (their value - population average)

    Sorted by absolute size, biggest pull first. This is what powers both
    the tornado chart and the "helping/hurting" lists sent to the AI.
    """
    rows = []
    for feat in CONT_FEATURES:
        contrib = coefs[feat] * (f[feat] - FEATURE_MEANS[feat])
        rows.append({
            "feature": feat,
            "label": FEATURE_LABELS[feat],
            "value": f[feat],
            "mean": FEATURE_MEANS[feat],
            "contribution": contrib,
        })
    rows.sort(key=lambda r: -abs(r["contribution"]))
    return rows


def format_factors(rows, n=3):
    """Turns a contribution_breakdown() result into two short strings,
    e.g. for dropping straight into a prompt or a report."""
    helping = [r for r in rows if r["contribution"] > 0][:n]
    hurting = [r for r in rows if r["contribution"] < 0][:n]

    def fmt(r):
        return f"{r['label']} ({r['value']:.2f} vs field-wide average {r['mean']:.2f})"

    helping_text = "; ".join(fmt(r) for r in helping) if helping else "none stand out"
    hurting_text = "; ".join(fmt(r) for r in hurting) if hurting else "none stand out"
    return helping_text, hurting_text
