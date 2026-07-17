import pandas as pd

CSV_PATH = "Participants_evaluatation_results.csv"
df = pd.read_csv(CSV_PATH)

# ── Rename columns ─────────────────────────────────────────────
df.columns = [
    "timestamp", "service", "conversation time", "browsing time", "overall time",
    "time range", "completed", "understanding", "repeat",
    "lang_score", "speed_score", "ease_score",
    "disability_impact", "comments"
]

# ── Map service names ──────────────────────────────────────────
service_map = {
    "Birth certificate":           "Birth Certificate",
    "Certificate of being single": "Single Certificate",
    "Certificate of being alive":  "Alive Certificate",
}
df["service_clean"] = df["service"].map(service_map)

# ── Convert time columns to numeric ───────────────────────────
df["conversation time"] = pd.to_numeric(df["conversation time"], errors="coerce")
df["browsing time"]     = pd.to_numeric(df["browsing time"],     errors="coerce")
df["overall time"]      = pd.to_numeric(df["overall time"],      errors="coerce")

# ── Print averages per service ─────────────────────────────────
print()
print("=== Average Times per Service (in minutes) ===")
print()
for service in ["Birth Certificate", "Single Certificate", "Alive Certificate"]:
    sub = df[df["service_clean"] == service]
    print(f"{service} (n={len(sub)}):")
    print(f"  Avg Conversation Time : {sub['conversation time'].mean():.2f} min")
    print(f"  Avg Browsing Time     : {sub['browsing time'].mean():.2f} min")
    print(f"  Avg Overall Time      : {sub['overall time'].mean():.2f} min")
    print()

# ── Grand averages across all services ────────────────────────
print("=== Grand Averages (all services) ===")
print(f"  Avg Conversation Time : {df['conversation time'].mean():.2f} min")
print(f"  Avg Browsing Time     : {df['browsing time'].mean():.2f} min")
print(f"  Avg Overall Time      : {df['overall time'].mean():.2f} min")