import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Load data ─────────────────────────────────────────────────────
CSV_PATH = "Participants_evaluatation_results.csv"

df = pd.read_csv(CSV_PATH)

# ── Rename columns ────────────────────────────────────────────────
df.columns = [
    "timestamp", "service", "conversation time", 'browsing time', "overall time",
    "time range", "completed", "understanding", "repeat",
    "lang_score", "speed_score", "ease_score",
    "disability_impact", "comments"
]

# ── Aggregations ──────────────────────────────────────────────────
service_map = {
    "Birth certificate":           "Birth Certificate",
    "Certificate of being single": "Single Certificate",
    "Certificate of being alive":  "Alive Certificate",
}
df["service_clean"] = df["service"].map(service_map)

repeat_order  = ["Never","1–2 times","3–4 times","5-6 times","6 or more"]
repeat_labels = ["Never","1–2 times","3–4 times","5–6 times","6+ times"]
repeat_counts = df["repeat"].value_counts().reindex(repeat_order, fill_value=0)

avg_lang = round(df["lang_score"].mean(), 1)
avg_ease = round(df["ease_score"].mean(), 1)

# ── Colours ───────────────────────────────────────────────────────
BLUE  = "#3266ad"
GREEN = "#1D9E75"
CORAL = "#D85A30"
AMBER = "#E9A94B"
RED   = "#A32D2D"
BG    = "#F8F8F6"
CARD  = "#FFFFFF"

# Original per-service colours (dark = conv, light = brows)
SERVICE_CONFIG = {
    "Birth Certificate":  {"conv": "#3266ad", "brows": "#7BAFD4"},
    "Single Certificate": {"conv": "#1D9E75", "brows": "#72CBA9"},
    "Alive Certificate":  {"conv": "#D85A30", "brows": "#F0A080"},
}

# ════════════════════════════════════════════════════════════════
# IMAGE 1 — P1–P30, original bar colours, updated legend
# ════════════════════════════════════════════════════════════════

df["conversation time"] = pd.to_numeric(df["conversation time"], errors="coerce")
df["browsing time"]     = pd.to_numeric(df["browsing time"],     errors="coerce")

services = ["Birth Certificate", "Single Certificate", "Alive Certificate"]
services = [s for s in services if s in df["service_clean"].values]

BAR_WIDTH  = 0.6
GROUP_GAP  = 0.6

bars_data   = []
x_pos       = 0
group_spans = []
global_p    = 1

for service in services:
    sub     = df[df["service_clean"] == service].reset_index(drop=True)
    x_start = x_pos
    for _, row in sub.iterrows():
        bars_data.append({
            "x":       x_pos,
            "label":   f"P{global_p}",
            "conv":    row["conversation time"] if pd.notna(row["conversation time"]) else 0,
            "brows":   row["browsing time"]     if pd.notna(row["browsing time"])     else 0,
            "service": service,
        })
        x_pos    += 1
        global_p += 1
    group_spans.append((service, x_start, x_pos - 1))
    x_pos += GROUP_GAP

total_width = max(18, len(bars_data) * 1.1)
fig1, ax1 = plt.subplots(figsize=(total_width, 8), facecolor=BG)
ax1.set_facecolor(CARD)

tick_positions = []
tick_labels    = []

for bd in bars_data:
    cfg  = SERVICE_CONFIG[bd["service"]]
    c, b = bd["conv"], bd["brows"]

    ax1.bar(bd["x"], c, width=BAR_WIDTH, color=cfg["conv"],
            edgecolor="white", linewidth=0.6, zorder=3)
    ax1.bar(bd["x"], b, bottom=c, width=BAR_WIDTH, color=cfg["brows"],
            edgecolor="white", linewidth=0.6, zorder=3)

    if c > 0.3:
        ax1.text(bd["x"], c / 2, f"{c:.1f}", ha="center", va="center",
                 fontsize=7.5, fontweight="bold", color="white")
    if b > 0.3:
        ax1.text(bd["x"], c + b / 2, f"{b:.1f}", ha="center", va="center",
                 fontsize=7.5, fontweight="bold", color="white")

    total = c + b
    ax1.text(bd["x"], total + 0.12, f"{total:.1f}", ha="center", va="bottom",
             fontsize=8, fontweight="bold", color="#1A1A1A")

    tick_positions.append(bd["x"])
    tick_labels.append(bd["label"])

all_totals = (df["conversation time"].fillna(0) + df["browsing time"].fillna(0))
y_max = all_totals.max() * 1.32
ax1.set_ylim(0, y_max)

# ── Service group bracket annotations ────────────────────────────
SERVICE_LABEL_COLORS = {
    "Birth Certificate":  "#3266ad",
    "Single Certificate": "#1D9E75",
    "Alive Certificate":  "#D85A30",
}

for service, x_start, x_end in group_spans:
    mid_x     = (x_start + x_end) / 2
    color     = SERVICE_LABEL_COLORS[service]
    y_bracket = -y_max * 0.09

    ax1.annotate("", xy=(x_start - BAR_WIDTH/2 + 0.05, y_bracket),
                 xytext=(x_end + BAR_WIDTH/2 - 0.05, y_bracket),
                 xycoords="data", textcoords="data",
                 annotation_clip=False,
                 arrowprops=dict(arrowstyle="-", color=color, lw=1.5))

    ax1.text(mid_x, y_bracket - y_max * 0.07, service,
             ha="center", va="top", fontsize=11, fontweight="bold",
             color="#1A1A1A", clip_on=False)

    if x_end != group_spans[-1][2]:
        sep_x = x_end + GROUP_GAP / 2
        ax1.axvline(x=sep_x, color="#D3D1C7", linewidth=0.9,
                    linestyle="--", zorder=1)

# ── Axes styling ──────────────────────────────────────────────────
ax1.set_xticks(tick_positions)
ax1.set_xticklabels(tick_labels, fontsize=10, color="#1A1A1A",
                    rotation=45, ha="right")
ax1.set_ylabel("Time (minutes)", fontsize=13, color="#1A1A1A")
ax1.tick_params(axis="y", labelsize=12, colors="#1A1A1A")
ax1.tick_params(axis="x", labelsize=10, colors="#1A1A1A")
ax1.yaxis.set_major_locator(plt.MaxNLocator(integer=False, nbins=6))
ax1.grid(axis="y", color="#E8E6E0", linewidth=0.6, zorder=0)
for spine in ["top", "right"]:
    ax1.spines[spine].set_visible(False)
for spine in ["bottom", "left"]:
    ax1.spines[spine].set_edgecolor("#D3D1C7")
    ax1.spines[spine].set_linewidth(0.6)


# ── Legend: dark shade / light shade (generic, not service-specific) ──
legend_patches = [
    mpatches.Patch(color="#555555", label="Dark shade:  Conversation time"),
    mpatches.Patch(color="#AAAAAA", label="Light shade: Browsing time"),
]
legend1 = ax1.legend(
    handles=legend_patches,
    loc="upper right",
    bbox_to_anchor=(0.88, 1.0),  # move left
    fontsize=11,
    frameon=True,
    framealpha=0.95,
    edgecolor="#D3D1C7",
    handlelength=2,
    handleheight=1.2
)
for text in legend1.get_texts():
    text.set_color("#1A1A1A")

fig1.tight_layout(pad=2.5)
fig1.subplots_adjust(bottom=0.22)
fig1.savefig("eval_chart1.png", dpi=180, bbox_inches="tight", facecolor=BG)
print("Saved → eval_chart1.png")
plt.close(fig1)


# ════════════════════════════════════════════════════════════════
# IMAGE 2 — Repeat / clarify requests (Donut) — unchanged
# ════════════════════════════════════════════════════════════════
fig2, ax2 = plt.subplots(figsize=(9, 7), facecolor=BG)
ax2.set_facecolor(CARD)

donut_colors = [GREEN, BLUE, AMBER, CORAL, RED]
nonzero_mask          = repeat_counts.values > 0
donut_values          = repeat_counts.values[nonzero_mask]
donut_labels_filtered = [repeat_labels[i] for i, m in enumerate(nonzero_mask) if m]
donut_colors_filtered = [donut_colors[i]  for i, m in enumerate(nonzero_mask) if m]

wedges, texts, autotexts = ax2.pie(
    donut_values, labels=None, autopct="%1.0f%%",
    colors=donut_colors_filtered, startangle=90,
    wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
    pctdistance=0.78,
)
for at in autotexts:
    at.set_fontsize(12); at.set_color("white"); at.set_fontweight("bold")

ax2.set_title("Frequency of Repeat / clarify requests",
              fontsize=14, fontweight="bold", color="#1A1A1A", pad=10)

legend_patches = [
    mpatches.Patch(color=donut_colors_filtered[i], label=f"{s}  ({donut_values[i]})")
    for i, s in enumerate(donut_labels_filtered)
]
legend2 = ax2.legend(handles=legend_patches, loc="center left", bbox_to_anchor=(1.05, 0.5),
                     ncol=1, fontsize=11, frameon=False)
for text in legend2.get_texts():
    text.set_color("#1A1A1A")

fig2.tight_layout(pad=2.5)
fig2.savefig("eval_chart2.png", dpi=180, bbox_inches="tight", facecolor=BG)
print("Saved → eval_chart2.png")
plt.close(fig2)


# ════════════════════════════════════════════════════════════════
# IMAGE 3 — Key experience ratings
#           x-axis 0–10 with 10 visible, small right padding,
#           fully white background, original bar colours
# ════════════════════════════════════════════════════════════════
fig3, ax3 = plt.subplots(figsize=(10, 3.2), facecolor=CARD)
ax3.set_facecolor(CARD)

rating_labels = ["Language understanding", "Ease vs manual portal"]
rating_values = [avg_lang, avg_ease]
rating_colors = [BLUE, GREEN]   # original colours restored
y_pos = np.arange(len(rating_labels))

bars3 = ax3.barh(y_pos, rating_values, color=rating_colors,
                 edgecolor="white", linewidth=0.8, height=0.55, zorder=3)

for bar, val in zip(bars3, rating_values):
    ax3.text(val + 0.15, bar.get_y() + bar.get_height() / 2,
             f"{val}/10", va="center", fontsize=13, fontweight="bold",
             color="#1A1A1A")

ax3.set_xlim(0, 10.8)                        # small right margin so "10" is visible
ax3.set_xticks(range(0, 11))
ax3.set_xticklabels([str(i) for i in range(0, 11)], fontsize=11, color="#1A1A1A")

ax3.set_ylim(-0.6, 1.6)
ax3.set_yticks(y_pos)
ax3.set_yticklabels(rating_labels, fontsize=12, color="#1A1A1A")
ax3.set_xlabel("Average score (out of 10)", fontsize=12, color="#1A1A1A")
ax3.tick_params(axis="x", labelsize=11, colors="#1A1A1A")
ax3.tick_params(axis="y", labelsize=12, colors="#1A1A1A")
ax3.grid(axis="x", color="#E8E6E0", linewidth=0.6, zorder=0)
for spine in ["top", "right"]:
    ax3.spines[spine].set_visible(False)
for spine in ["bottom", "left"]:
    ax3.spines[spine].set_edgecolor("#D3D1C7")
    ax3.spines[spine].set_linewidth(0.6)

fig3.tight_layout(pad=2.5)
fig3.savefig("eval_chart3.png", dpi=180, bbox_inches="tight", facecolor=CARD)
print("Saved → eval_chart3.png")
plt.close(fig3)

print("\nDone! All 3 images saved.")