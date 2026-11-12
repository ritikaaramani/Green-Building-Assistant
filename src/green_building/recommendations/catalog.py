
"""Catalogue of candidate green-building interventions.

Scores (impact, urgency, feasibility, cost_effectiveness) are initial expert ASSUMPTIONS used only
to order actions; they are not measured or estimated energy savings. Every recommendation carries
`score_basis = "assumption"` so the dashboard can label it.

Conditions come from the four models (see recommendations/integrated.py):
  inefficient_building        Model 1  peer-relative intensity in the bottom band
  high_energy                 Model 2 + 4  forecast demand > 1.2 x weather-normalised expectation
  nighttime_anomaly           Model 3  elevated-baseload / night-time anomaly episodes
  spike_events, level_shift   Model 3  repeated spikes / sustained level shifts
  weekend_operation           Model 3 or 4  weekend use above peers or anomalous weekend episodes
  high_after_hours            Model 4  night-to-day ratio above the peer 75th percentile
  high_baseload               Model 4  baseload ratio above the peer 75th percentile
  weather_sensitive_heating   Model 4  reliable change-point model, heating share >= 40%
  weather_sensitive_cooling   Model 4  reliable change-point model, cooling share >= 40%
"""

SCORE_BASIS = "assumption"

INTERVENTIONS = [
    {
        "id": "hvac_schedule",
        "name": "Optimize HVAC schedules",
        "description": "Review HVAC operation outside occupied hours.",
        "conditions": ["nighttime_anomaly", "high_energy", "high_after_hours", "weekend_operation"],
        "impact": 0.80,
        "urgency": 0.70,
        "feasibility": 0.90,
        "cost_effectiveness": 0.90,
        "requires": "hvac_available",
    },
    {
        "id": "equipment_inspection",
        "name": "Inspect building equipment",
        "description": "Investigate unusual energy consumption.",
        "conditions": ["nighttime_anomaly", "spike_events", "level_shift"],
        "impact": 0.70,
        "urgency": 1.00,
        "feasibility": 0.80,
        "cost_effectiveness": 0.70,
        "requires": None,
    },
    {
        "id": "occupancy_control",
        "name": "Improve occupancy-based controls",
        "description": "Reduce unnecessary operation in unoccupied areas.",
        "conditions": ["nighttime_anomaly", "high_energy"],
        "impact": 0.75,
        "urgency": 0.65,
        "feasibility": 0.75,
        "cost_effectiveness": 0.80,
        "requires": "occupancy_control_available",
    },
    {
        "id": "lighting_upgrade",
        "name": "Upgrade lighting to LEDs",
        "description": "Evaluate replacing inefficient lighting.",
        "conditions": ["inefficient_building"],
        "impact": 0.65,
        "urgency": 0.40,
        "feasibility": 0.75,
        "cost_effectiveness": 0.70,
        "requires": None,
    },
    {
        "id": "insulation_review",
        "name": "Review building insulation",
        "description": "Investigate potential thermal-efficiency improvements.",
        "conditions": ["inefficient_building", "high_energy"],
        "impact": 0.80,
        "urgency": 0.50,
        "feasibility": 0.45,
        "cost_effectiveness": 0.50,
        "requires": None,
    },
    {
        "id": "baseload_audit",
        "name": "Audit always-on equipment and baseload",
        "description": "Identify plug loads, servers, pumps and fans running continuously; check HVAC setback.",
        "conditions": ["high_baseload", "high_after_hours"],
        "impact": 0.75,
        "urgency": 0.60,
        "feasibility": 0.85,
        "cost_effectiveness": 0.85,
        "requires": None,
    },
    {
        "id": "heating_system_review",
        "name": "Review heating plant and controls",
        "description": "Check boiler/steam efficiency, heating setpoints, balance point and envelope losses.",
        "conditions": ["weather_sensitive_heating"],
        "impact": 0.75,
        "urgency": 0.50,
        "feasibility": 0.60,
        "cost_effectiveness": 0.65,
        "requires": None,
    },
    {
        "id": "cooling_system_review",
        "name": "Review cooling plant and controls",
        "description": "Check chiller efficiency, cooling setpoints, economiser operation and solar gains.",
        "conditions": ["weather_sensitive_cooling"],
        "impact": 0.75,
        "urgency": 0.50,
        "feasibility": 0.60,
        "cost_effectiveness": 0.65,
        "requires": None,
    },
    {
        "id": "weekend_schedule",
        "name": "Align weekend operating schedules",
        "description": "Verify HVAC and lighting schedules for weekends and holidays.",
        "conditions": ["weekend_operation"],
        "impact": 0.65,
        "urgency": 0.60,
        "feasibility": 0.90,
        "cost_effectiveness": 0.90,
        "requires": None,
    },
    {
        "id": "demand_investigation",
        "name": "Investigate excessive demand",
        "description": "Demand is running well above the weather-normalised expectation; check for new loads or faults.",
        "conditions": ["high_energy", "level_shift"],
        "impact": 0.70,
        "urgency": 0.80,
        "feasibility": 0.80,
        "cost_effectiveness": 0.75,
        "requires": None,
    },
]
