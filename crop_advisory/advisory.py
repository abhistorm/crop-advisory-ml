"""Rule-based agronomy advisory layered on top of the ML recommendation.

The model says *which* crop fits; these rules flag soil conditions a
farmer should correct regardless of crop choice. Thresholds are
standard soil-test interpretation bands.
"""


def advise(features):
    """features: dict with N, P, K, temperature, humidity, ph, rainfall."""
    notes = []
    ph = features["ph"]
    if ph < 5.5:
        notes.append("Soil is strongly acidic (pH %.1f): consider lime "
                     "application before sowing." % ph)
    elif ph < 6.0:
        notes.append("Soil is mildly acidic (pH %.1f): most crops prefer "
                     "6.0-7.5; monitor and amend if yields dip." % ph)
    elif ph > 7.8:
        notes.append("Soil is alkaline (pH %.1f): consider gypsum/organic "
                     "matter and watch for micronutrient lock-up." % ph)
    else:
        notes.append("Soil pH %.1f is in a good range for most crops." % ph)

    if features["N"] < 40:
        notes.append("Nitrogen is low (%g kg/ha): plan a nitrogen dose "
                     "or a legume in rotation." % features["N"])
    if features["P"] < 25:
        notes.append("Phosphorus is low (%g kg/ha): basal DAP/SSP "
                     "application is advisable." % features["P"])
    if features["K"] < 20:
        notes.append("Potassium is low (%g kg/ha): consider MOP "
                     "application, especially for fruiting crops."
                     % features["K"])
    if features["rainfall"] < 50:
        notes.append("Rainfall is low (%g mm): ensure irrigation backup "
                     "or choose a drought-tolerant variety."
                     % features["rainfall"])
    if features["humidity"] > 85:
        notes.append("Humidity is very high (%g%%): watch for fungal "
                     "disease and keep spacing/ventilation good."
                     % features["humidity"])
    return notes
