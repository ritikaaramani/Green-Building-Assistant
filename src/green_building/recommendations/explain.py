
"""Generate explanations for green-building recommendations."""

CONDITION_EXPLANATIONS = {
    "nighttime_anomaly": (
        "Unusual nighttime energy consumption warrants investigation."
    ),
    "high_energy": (
        "Predicted energy consumption is more than 20% "
        "above the expected baseline."
    ),
    "inefficient_building": (
        "The building efficiency assessment indicates "
        "potential improvement areas."
    ),
    "spike_events": "Repeated short consumption spikes were detected.",
    "level_shift": "Consumption shifted to a sustained higher level.",
    "weekend_operation": "Weekend consumption is unusually close to weekday levels.",
    "high_after_hours": "Night-time consumption is high relative to daytime use and to peers.",
    "high_baseload": "The always-on baseload is high relative to average load and to peers.",
    "weather_sensitive_heating": "Consumption rises strongly as outdoor temperature falls.",
    "weather_sensitive_cooling": "Consumption rises strongly as outdoor temperature rises.",
}


def explain_recommendation(recommendation):
    """Explain why an intervention was recommended."""
    matched_conditions = recommendation.get("matched_conditions", [])

    reasons = [
        CONDITION_EXPLANATIONS[condition]
        for condition in matched_conditions
        if condition in CONDITION_EXPLANATIONS
    ]

    if not reasons:
        return "No specific supporting condition was recorded."

    return " ".join(reasons)
