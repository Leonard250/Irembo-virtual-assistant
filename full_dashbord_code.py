import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import Wedge, Circle
import numpy as np
import textwrap

# ── Load data directly from uploaded CSV ──────────────────────────
CSV_PATH = "Participants_evaluatation_results.csv"

df = pd.read_csv(CSV_PATH)

# ── Rename columns ────────────────────────────────────────────────
df.columns = [
    "timestamp", "service", "time", "completed",
    "understanding", "repeat",
    "lang_score", "speed_score", "ease_score",
    "disability_impact", "comments"
]

# ── Aggregations ──────────────────────────────────────────────────
service_map = {
    "Birth certificate":           "Birth certificate",
    "Birth record":                "Birth record ",
    "Certificate of being single": "Single certificate",
    "Certificate of being alive":  "Alive certificate",
}
df["service_clean"] = df["service"].map(service_map)
service_counts = df["service_clean"].value_counts()

time_order  = ["2-3 minutes","3.1-4 minutes","4.1-5 minutes","5.1-6 minutes","more than 6"]
time_labels = ["2–3 min","3.1–4 min","4.1–5 min","5.1–6 min","> 6 min"]
time_counts = df["time"].value_counts().reindex(time_order, fill_value=0)

repeat_order  = ["Never","1–2 times","3–4 times","5-6 times","6 or more"]
repeat_labels = ["Never","1–2 times","3–4 times","5–6 times","6+ times"]
repeat_counts = df["repeat"].value_counts().reindex(repeat_order, fill_value=0)

avg_lang          = round(df["lang_score"].mean(), 1)
avg_speed         = round(df["speed_score"].mean(), 1)
avg_ease          = round(df["ease_score"].mean(), 1)
avg_understanding = round(df["understanding"].mean(), 1)

total           = len(df)
n_completed     = (df["completed"] == "Yes, fully completed").sum()
completion_rate = round(n_completed / total * 100)

disability_counts = df["disability_impact"].value_counts()
n_strongly = int(disability_counts.get("Strongly agree", 0))
n_agree    = int(disability_counts.get("Agree", 0))

# ── Colours ───────────────────────────────────────────────────────
BLUE         = "#3266ad"
GREEN        = "#1D9E75"
CORAL        = "#D85A30"
AMBER        = "#E9A94B"
RED          = "#A32D2D"
BG           = "#F8F8F6"
CARD         = "#FFFFFF"
MUTED        = "#888780"
TEXT         = "#2C2C2A"
D_STRONGLY   = "#7B2D8B"
D_AGREE      = "#E9A94B"

# ── Figure — LANDSCAPE ───────────────────────────────────────────
fig = plt.figure(figsize=(22, 12), facecolor=BG)
fig.suptitle(
    "Irembo Voice Assistant — Participant Evaluation Dashboard",
    fontsize=20, fontweight="bold", color=TEXT, y=0.98  # was 17
)

gs = gridspec.GridSpec(
    3, 2,
    figure=fig,
    hspace=0.52, wspace=0.30,
    top=0.93, bottom=0.04,
    left=0.04, right=0.97,
    height_ratios=[0.13, 0.50, 0.37],
)

# ── Helper: metric card ───────────────────────────────────────────
def metric_card(ax, value, label, sub, color=BLUE):
    ax.set_facecolor(CARD)
    for spine in ax.spines.values():
        spine.set_edgecolor("#D3D1C7"); spine.set_linewidth(0.8)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, 0.60, str(value), ha="center", va="center",
            fontsize=28, fontweight="bold", color=color, transform=ax.transAxes)  # was 24
    ax.text(0.5, 0.28, label, ha="center", va="center",
            fontsize=12, color=TEXT, transform=ax.transAxes)  # was 9.5
    ax.text(0.5, 0.10, sub, ha="center", va="center",
            fontsize=10, color=MUTED, transform=ax.transAxes)  # was 8

# ── Row 0 — 4 metric cards ───────────────────────────────────────
gs0 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0, :], wspace=0.22)
ax_m1 = fig.add_subplot(gs0[0]); metric_card(ax_m1, str(total),                "Participants",       "2 days",                                   BLUE)
ax_m2 = fig.add_subplot(gs0[1]); metric_card(ax_m2, f"{completion_rate}%",     "Completion rate",    f"{n_completed} of {total} fully completed", GREEN)
ax_m3 = fig.add_subplot(gs0[2]); metric_card(ax_m3, f"{avg_understanding}/10", "Avg. understanding", "Speech recognition quality",               CORAL)

# 4th card — percentage display for disability impact (replacing donut)
ax_m4 = fig.add_subplot(gs0[3])
ax_m4.set_facecolor(CARD)
for spine in ax_m4.spines.values():
    spine.set_edgecolor("#D3D1C7"); spine.set_linewidth(0.8)
ax_m4.set_xticks([]); ax_m4.set_yticks([])

pct_s = round(n_strongly / total * 100)
pct_a = round(n_agree    / total * 100)

# Title
ax_m4.text(0.5, 0.98, "Significant impact to PwD", ha="center", va="top",
           fontsize=11, fontweight="bold", color=TEXT, transform=ax_m4.transAxes)

# Divider line
ax_m4.plot([0.05, 0.95], [0.83, 0.83], color="#D3D1C7", linewidth=0.7,
           transform=ax_m4.transAxes, clip_on=False)

# Strongly agree box — LEFT half
ax_m4.add_patch(mpatches.FancyBboxPatch(
    (0.04, 0.10), 0.42, 0.68,
    boxstyle="round,pad=0.02", transform=ax_m4.transAxes,
    facecolor="#F3EAF6", edgecolor=D_STRONGLY, linewidth=1.2,
))
ax_m4.text(0.25, 0.58, f"{pct_s}%", ha="center", va="center",
           fontsize=26, fontweight="bold", color=D_STRONGLY, transform=ax_m4.transAxes)
ax_m4.text(0.25, 0.28, f"Strongly\nagree ({n_strongly})", ha="center", va="center",
           fontsize=9, color=D_STRONGLY, transform=ax_m4.transAxes)

# Agree box — RIGHT half
ax_m4.add_patch(mpatches.FancyBboxPatch(
    (0.54, 0.10), 0.42, 0.68,
    boxstyle="round,pad=0.02", transform=ax_m4.transAxes,
    facecolor="#FEF6E4", edgecolor=D_AGREE, linewidth=1.2,
))
ax_m4.text(0.75, 0.58, f"{pct_a}%", ha="center", va="center",
           fontsize=26, fontweight="bold", color="#C8871A", transform=ax_m4.transAxes)
ax_m4.text(0.75, 0.28, f"Agree\n({n_agree})", ha="center", va="center",
           fontsize=9, color="#C8871A", transform=ax_m4.transAxes)

# ── Row 1 — 3 charts across full width ───────────────────────────
gs1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], wspace=0.38)

# Chart 1: Donut — services
ax1 = fig.add_subplot(gs1[0])
ax1.set_facecolor(CARD)
colors_d = [BLUE, GREEN, CORAL, RED]
wedges, texts, autotexts = ax1.pie(
    service_counts.values, labels=None, autopct="%1.0f%%",
    colors=colors_d, startangle=90,
    wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
    pctdistance=0.78,
)
for at in autotexts:
    at.set_fontsize(12); at.set_color("white"); at.set_fontweight("bold")  # was 9
ax1.set_title("Services applied for", fontsize=14, fontweight="bold", color=TEXT, pad=10)  # was 11
legend_patches = [
    mpatches.Patch(color=colors_d[i], label=f"{s}  ({service_counts.values[i]})")
    for i, s in enumerate(service_counts.index)
]
ax1.legend(handles=legend_patches, loc="lower center", bbox_to_anchor=(0.5, -0.16),
           ncol=1, fontsize=11, frameon=False)  # was 8.5

# Chart 2: Completion time
ax2 = fig.add_subplot(gs1[1])
ax2.set_facecolor(CARD)
bars2 = ax2.bar(time_labels, time_counts.values, color=BLUE, edgecolor="white",
                linewidth=0.8, width=0.55, zorder=3)
total_time = time_counts.values.sum()
for bar, val in zip(bars2, time_counts.values):
    if val > 0:
        pct = round(val / total_time * 100)
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f"{pct}%", ha="center", va="bottom",
                 fontsize=12, fontweight="bold", color=TEXT)  # was 9
ax2.set_title("Completion time", fontsize=14, fontweight="bold", color=TEXT, pad=8)  # was 11
ax2.set_ylabel("Participants", fontsize=12, color=MUTED)  # was 9
ax2.set_ylim(0, max(time_counts.values) + 1.8)
ax2.tick_params(axis="x", labelsize=11, colors=MUTED)  # was 8
ax2.tick_params(axis="y", labelsize=11, colors=MUTED)  # was 8
ax2.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax2.grid(axis="y", color="#E8E6E0", linewidth=0.6, zorder=0)
for spine in ["top","right"]: ax2.spines[spine].set_visible(False)
for spine in ["bottom","left"]:
    ax2.spines[spine].set_edgecolor("#D3D1C7"); ax2.spines[spine].set_linewidth(0.6)
ax2.set_facecolor(CARD)

# Chart 3: Repeat requests
ax3 = fig.add_subplot(gs1[2])
ax3.set_facecolor(CARD)
repeat_colors = [GREEN, BLUE, AMBER, CORAL, RED]
bars3 = ax3.bar(repeat_labels, repeat_counts.values, color=repeat_colors,
                edgecolor="white", linewidth=0.8, width=0.55, zorder=3)
total_repeat = repeat_counts.values.sum()
for bar, val in zip(bars3, repeat_counts.values):
    if val > 0:
        pct = round(val / total_repeat * 100)
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f"{pct}%", ha="center", va="bottom",
                 fontsize=12, fontweight="bold", color=TEXT)  # was 9
ax3.set_title("Repeat / clarify requests", fontsize=14, fontweight="bold", color=TEXT, pad=8)  # was 11
ax3.set_ylabel("Participants", fontsize=12, color=MUTED)  # was 9
ax3.set_ylim(0, max(repeat_counts.values) + 1.8)
ax3.tick_params(axis="x", labelsize=11, colors=MUTED)  # was 8
ax3.tick_params(axis="y", labelsize=11, colors=MUTED)  # was 8
ax3.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax3.grid(axis="y", color="#E8E6E0", linewidth=0.6, zorder=0)
for spine in ["top","right"]: ax3.spines[spine].set_visible(False)
for spine in ["bottom","left"]:
    ax3.spines[spine].set_edgecolor("#D3D1C7"); ax3.spines[spine].set_linewidth(0.6)
ax3.set_facecolor(CARD)

# ── Row 2 — Comments (left) + Ratings (right) ────────────────────
ax5 = fig.add_subplot(gs[2, 0])
ax5.set_facecolor(CARD)
ax5.set_xticks([]); ax5.set_yticks([])
for spine in ax5.spines.values():
    spine.set_edgecolor("#D3D1C7"); spine.set_linewidth(0.8)

ax5.text(0.01, 0.96, "Participants Area of improvements to be considered in future work",
         transform=ax5.transAxes, fontsize=13, fontweight="bold", color=TEXT, va="top")  # was 10.5

comments = [
    (BLUE,      "Language", "Could be enhanced by including Kinyarwanda, French and Kiswahili — all used in Rwanda."),
    (CORAL,     "Accuracy", "The accuracy of how the agent understands me has to be improved — I was annoyed by it getting my inputs wrong."),
    (GREEN,     "Speed",    "Processing time is very tiresome. The system should be trained on districts out of Kigali."),
    ("#534AB7", "UX",       "There should be a loading indicator to capture user focus while waiting for the system to start."),
    ("#534AB7", "UX",       "A sound cue would help signal when the system is ready to listen."),
    (CORAL,     "Accuracy", "There is a delay after the agent speaks — my response is being cut through."),
]

y_start = 0.84
row_h   = 0.135
for color, tag, text in comments:
    ax5.add_patch(mpatches.FancyBboxPatch(
        (0.01, y_start - row_h + 0.01), 0.97, row_h - 0.018,
        boxstyle="round,pad=0.005", transform=ax5.transAxes,
        facecolor="#F8F8F6", edgecolor="#D3D1C7", linewidth=0.5,
    ))
    ax5.add_patch(mpatches.FancyBboxPatch(
        (0.01, y_start - row_h + 0.01), 0.004, row_h - 0.018,
        boxstyle="square,pad=0", transform=ax5.transAxes,
        facecolor=color, edgecolor="none",
    ))
    ax5.text(0.025, y_start - row_h/2 + 0.005,
             f"[{tag}]  {text}",
             transform=ax5.transAxes, fontsize=10, color=TEXT, va="center")  # was 8.2
    y_start -= row_h

# Ratings panel
ax4 = fig.add_subplot(gs[2, 1])
ax4.set_facecolor(CARD)
rating_labels = ["Language understanding", "Speed of service", "Ease vs manual portal"]
rating_values = [avg_lang, avg_speed, avg_ease]
rating_colors = [BLUE, AMBER, GREEN]
y_pos = np.arange(len(rating_labels))
bars4 = ax4.barh(y_pos, rating_values, color=rating_colors,
                 edgecolor="white", linewidth=0.8, height=0.42, zorder=3)
for bar, val in zip(bars4, rating_values):
    ax4.text(val + 0.1, bar.get_y() + bar.get_height()/2,
             f"{val}/10", va="center", fontsize=13, fontweight="bold", color=TEXT)  # was 10
ax4.set_xlim(0, 12)
ax4.set_yticks(y_pos)
ax4.set_yticklabels(rating_labels, fontsize=12, color=MUTED)  # was 9.5
ax4.set_xlabel("Average score (out of 10)", fontsize=12, color=MUTED)  # was 9
ax4.set_title("Key experience ratings", fontsize=14, fontweight="bold", color=TEXT, pad=8)  # was 11
ax4.tick_params(axis="x", labelsize=11, colors=MUTED)  # was 8.5
ax4.grid(axis="x", color="#E8E6E0", linewidth=0.6, zorder=0)
for spine in ["top","right"]: ax4.spines[spine].set_visible(False)
for spine in ["bottom","left"]:
    ax4.spines[spine].set_edgecolor("#D3D1C7"); ax4.spines[spine].set_linewidth(0.6)

# ── Save ──────────────────────────────────────────────────────────
out_path = "eval_dashbord.png"
fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
print(f"Saved → {out_path}")
plt.close()