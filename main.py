"""
=============================================================================
AI-Driven Employee Stress Intelligence — Full Pipeline
=============================================================================
Based on: "AI-Driven Employee Stress Intelligence for Sustainable Business
Performance" — Virpratap Singh, Amity University

Architecture:
  [Email Metadata]     →  NLP Branch  →  Sentiment Volatility (S)
  [Workstation Logs]   →  Activity Branch → Activity Density (D)
                                      ↓
                         Feature-Level Fusion (temporal alignment)
                                      ↓
                         GradientBoosting Model (XGBoost-equivalent)
                                      ↓
                         Burnout Risk Score:  R = α·S + β·D
                                      ↓
                         Team Stress Map (heatmap visualization)
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# =============================================================================
# STEP 1 — SYNTHETIC DATA GENERATION
# Simulates: Enron-style email corpus metadata + workstation activity logs
# =============================================================================

def generate_email_features(n_employees=150, n_weeks=12, seed=42):
    """
    Simulates aggregate email metadata per employee per week.
    Mirrors the Enron email corpus aggregate features from the poster.

    Features:
      - email_frequency   : emails sent/received per day
      - response_lag_hrs  : average reply time in hours
      - sentiment_score   : VADER/TextBlob-style polarity [-1, +1]
      - after_hours_ratio : fraction of emails sent outside 9AM-6PM
      - cc_ratio          : fraction of emails CC'd (overload indicator)
    """
    rng = np.random.default_rng(seed)
    records = []

    for emp_id in range(n_employees):
        team_id = emp_id // 10  # 15 teams of 10
        # Employees in teams 8-14 have higher base stress
        stress_prone = team_id >= 8

        for week in range(n_weeks):
            # Gradually increase stress over time for stress-prone employees
            time_factor = 1 + (week / n_weeks) * (1.5 if stress_prone else 0.3)

            freq     = rng.normal(25 * time_factor, 6) if stress_prone else rng.normal(15, 5)
            lag      = rng.normal(3.5 * time_factor, 1) if stress_prone else rng.normal(2.0, 0.8)
            sentiment= rng.normal(-0.2 * time_factor, 0.25) if stress_prone else rng.normal(0.3, 0.2)
            ah_ratio = rng.beta(3 * time_factor, 5) if stress_prone else rng.beta(1, 6)
            cc_ratio = rng.beta(2 * time_factor, 4) if stress_prone else rng.beta(1, 5)

            records.append({
                "employee_id"      : emp_id,
                "team_id"          : team_id,
                "week"             : week,
                "email_frequency"  : max(1, freq),
                "response_lag_hrs" : max(0.1, lag),
                "sentiment_score"  : np.clip(sentiment, -1, 1),
                "after_hours_ratio": np.clip(ah_ratio, 0, 1),
                "cc_ratio"         : np.clip(cc_ratio, 0, 1),
                "stress_prone"     : stress_prone,
            })

    return pd.DataFrame(records)


def generate_workstation_features(n_employees=150, n_weeks=12, seed=43):
    """
    Simulates workstation activity logs per employee per week.
    Mirrors public keyboard/mouse interaction datasets from the poster.

    Features:
      - active_hours_day   : avg active (keyboard+mouse) hours per day
      - idle_ratio         : fraction of logged-in time spent idle
      - late_session_ratio : fraction of sessions starting after 7PM
      - keystroke_rate     : avg keystrokes per active minute
      - session_count      : number of distinct work sessions per day
    """
    rng = np.random.default_rng(seed)
    records = []

    for emp_id in range(n_employees):
        team_id = emp_id // 10
        stress_prone = team_id >= 8

        for week in range(n_weeks):
            time_factor = 1 + (week / n_weeks) * (1.2 if stress_prone else 0.2)

            active   = rng.normal(9.5 * time_factor, 1.2) if stress_prone else rng.normal(7.5, 1.0)
            idle     = rng.beta(2, 5 * time_factor) if stress_prone else rng.beta(3, 4)
            late_s   = rng.beta(3 * time_factor, 6) if stress_prone else rng.beta(1, 8)
            krate    = rng.normal(65 * time_factor, 12) if stress_prone else rng.normal(50, 10)
            sessions = rng.normal(7 * time_factor, 1.5) if stress_prone else rng.normal(5, 1.2)

            records.append({
                "employee_id"       : emp_id,
                "team_id"           : team_id,
                "week"              : week,
                "active_hours_day"  : np.clip(active, 3, 14),
                "idle_ratio"        : np.clip(idle, 0.01, 0.99),
                "late_session_ratio": np.clip(late_s, 0, 1),
                "keystroke_rate"    : max(10, krate),
                "session_count"     : max(1, sessions),
                "stress_prone"      : stress_prone,
            })

    return pd.DataFrame(records)


# =============================================================================
# STEP 2 — NLP BRANCH: Compute Sentiment Volatility (S)
# =============================================================================

def compute_sentiment_volatility(email_df):
    """
    Sentiment Volatility (S) = rolling std of sentiment score over time.
    High volatility → emotional instability → higher burnout signal.
    Also combines frequency and after-hours signals into a composite NLP score.
    """
    df = email_df.copy().sort_values(["employee_id", "week"])

    # Rolling std of sentiment (window=3 weeks) per employee
    df["sentiment_volatility"] = (
        df.groupby("employee_id")["sentiment_score"]
          .transform(lambda x: x.rolling(3, min_periods=1).std().fillna(0))
    )

    # Normalize email frequency (z-score per employee)
    df["freq_zscore"] = (
        df.groupby("employee_id")["email_frequency"]
          .transform(lambda x: (x - x.mean()) / (x.std() + 1e-6))
    )

    # Composite NLP stress signal S
    # S = 0.5 * sentiment_volatility + 0.3 * freq_zscore + 0.2 * after_hours_ratio
    df["S"] = (
        0.5 * df["sentiment_volatility"].clip(0, 1)
      + 0.3 * df["freq_zscore"].clip(0, 1)
      + 0.2 * df["after_hours_ratio"]
    )

    return df


# =============================================================================
# STEP 3 — ACTIVITY BRANCH: Compute Activity Density (D)
# =============================================================================

def compute_activity_density(workstation_df):
    """
    Activity Density (D) = composite measure of overwork intensity.
    High D = working too many hours, too late, with high keystroke pressure.
    """
    df = workstation_df.copy()

    # Normalize active hours (8h = normal baseline)
    df["overwork_index"] = ((df["active_hours_day"] - 8) / 8).clip(0, 1)

    # Keystroke pressure (normalized to 0-1)
    df["keystroke_pressure"] = ((df["keystroke_rate"] - 30) / 70).clip(0, 1)

    # Composite Activity Density D
    # D = 0.4 * overwork_index + 0.3 * late_session_ratio + 0.3 * keystroke_pressure
    df["D"] = (
        0.4 * df["overwork_index"]
      + 0.3 * df["late_session_ratio"]
      + 0.3 * df["keystroke_pressure"]
    )

    return df


# =============================================================================
# STEP 4 — FEATURE-LEVEL FUSION (Temporal Alignment)
# =============================================================================

def fuse_features(email_df, workstation_df, alpha=0.6, beta=0.4):
    """
    Merges NLP and Activity branches on (employee_id, week).
    Computes the Burnout Risk Score: R = α·S + β·D
    Labels: 0=Low, 1=Moderate, 2=High
    """
    merge_keys = ["employee_id", "team_id", "week", "stress_prone"]

    nlp_cols = ["S", "sentiment_volatility", "freq_zscore",
                "after_hours_ratio", "cc_ratio", "response_lag_hrs",
                "email_frequency", "sentiment_score"]

    act_cols = ["D", "overwork_index", "late_session_ratio",
                "keystroke_pressure", "active_hours_day", "idle_ratio",
                "keystroke_rate", "session_count"]

    fused = pd.merge(
        email_df[merge_keys + nlp_cols],
        workstation_df[merge_keys[:3] + act_cols],   # drop duplicate cols
        on=["employee_id", "team_id", "week"]
    )

    # THE CORE FORMULA FROM THE POSTER
    fused["R"] = alpha * fused["S"] + beta * fused["D"]

    # Label thresholds
    fused["burnout_label"] = pd.cut(
        fused["R"],
        bins=[-np.inf, 0.25, 0.50, np.inf],
        labels=[0, 1, 2]          # 0=Low, 1=Moderate, 2=High
    ).astype(int)

    return fused, alpha, beta


# =============================================================================
# STEP 5 — MODEL: GradientBoosting (XGBoost-equivalent)
# =============================================================================

FEATURE_COLS = [
    # NLP branch features
    "S", "sentiment_volatility", "freq_zscore",
    "after_hours_ratio", "cc_ratio", "response_lag_hrs",
    "email_frequency", "sentiment_score",
    # Activity branch features
    "D", "overwork_index", "late_session_ratio",
    "keystroke_pressure", "active_hours_day", "idle_ratio",
    "keystroke_rate", "session_count"
]

def train_model(fused_df):
    X = fused_df[FEATURE_COLS]
    y = fused_df["burnout_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=4,
        subsample=0.8,
        min_samples_leaf=10,
        random_state=42
    )
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)

    print("\n" + "="*60)
    print("MODEL PERFORMANCE")
    print("="*60)
    print(classification_report(y_test, y_pred,
          target_names=["Low", "Moderate", "High"]))
    roc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")
    print(f"ROC-AUC (macro, OvR): {roc:.4f}")

    return model, scaler, X_test, y_test, y_pred


# =============================================================================
# STEP 6 — VISUALIZATION
# =============================================================================

def plot_all(fused_df, model, scaler, X_test, y_test, y_pred, alpha, beta):
    fig = plt.figure(figsize=(22, 26))
    fig.patch.set_facecolor("#0D1117")

    title_kw  = dict(color="white", fontsize=13, fontweight="bold", pad=12)
    label_kw  = dict(color="#AAAAAA", fontsize=10)
    tick_kw   = dict(colors="#888888", labelsize=9)
    STRESS_CMAP = mcolors.LinearSegmentedColormap.from_list(
        "stress", ["#2ECC71", "#F39C12", "#E74C3C"])

    gs = fig.add_gridspec(4, 3, hspace=0.48, wspace=0.35,
                          left=0.06, right=0.97, top=0.94, bottom=0.04)

    # ── Super-title ────────────────────────────────────────────────────────
    fig.suptitle("AI-Driven Employee Stress Intelligence  |  Full Pipeline Results",
                 color="white", fontsize=16, fontweight="bold", y=0.975)

    # ── 1. Team Stress Map (heatmap) ───────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    pivot = (fused_df.groupby(["team_id", "week"])["R"]
                     .mean().reset_index()
                     .pivot(index="team_id", columns="week", values="R"))
    team_labels = [f"Team {i+1}" for i in pivot.index]
    week_labels = [f"W{w+1}" for w in pivot.columns]

    sns.heatmap(pivot, ax=ax1, cmap=STRESS_CMAP, vmin=0, vmax=1,
                xticklabels=week_labels, yticklabels=team_labels,
                linewidths=0.4, linecolor="#1E1E2E",
                cbar_kws={"label": "Burnout Risk Score (R)", "shrink": 0.8})

    ax1.set_facecolor("#161B22")
    ax1.set_title("TEAM STRESS MAP  —  Burnout Risk R = α·S + β·D  per Team per Week",
                  **title_kw)
    ax1.set_xlabel("Week", **label_kw)
    ax1.set_ylabel("Team", **label_kw)
    ax1.tick_params(axis="x", **tick_kw)
    ax1.tick_params(axis="y", **tick_kw)
    ax1.collections[0].colorbar.ax.yaxis.label.set_color("#AAAAAA")
    ax1.collections[0].colorbar.ax.tick_params(colors="#888888")

    # ── 2. Burnout distribution ────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#161B22")
    counts = fused_df["burnout_label"].value_counts().sort_index()
    bars = ax2.bar(["Low", "Moderate", "High"], counts.values,
                   color=["#2ECC71", "#F39C12", "#E74C3C"], edgecolor="none",
                   width=0.55)
    for b in bars:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 15,
                 str(int(b.get_height())), ha="center", color="white", fontsize=9)
    ax2.set_title("Burnout Label Distribution", **title_kw)
    ax2.set_ylabel("Count", **label_kw)
    ax2.tick_params(**tick_kw)
    ax2.spines[["top","right","left","bottom"]].set_color("#333")
    ax2.set_facecolor("#161B22")

    # ── 3. R score distribution ────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor("#161B22")
    for label, color, name in zip([0,1,2],
                                   ["#2ECC71","#F39C12","#E74C3C"],
                                   ["Low","Moderate","High"]):
        subset = fused_df[fused_df["burnout_label"] == label]["R"]
        ax3.hist(subset, bins=30, alpha=0.75, color=color, label=name, edgecolor="none")
    ax3.axvline(0.25, color="white", linestyle="--", linewidth=0.8, alpha=0.6)
    ax3.axvline(0.50, color="white", linestyle="--", linewidth=0.8, alpha=0.6)
    ax3.set_title("Burnout Risk Score (R) Distribution", **title_kw)
    ax3.set_xlabel("R = α·S + β·D", **label_kw)
    ax3.set_ylabel("Frequency", **label_kw)
    ax3.tick_params(**tick_kw)
    ax3.legend(fontsize=8, facecolor="#1E1E2E", labelcolor="white", edgecolor="none")
    ax3.spines[["top","right","left","bottom"]].set_color("#333")

    # ── 4. S vs D scatter coloured by R ────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#161B22")
    sc = ax4.scatter(fused_df["S"], fused_df["D"],
                     c=fused_df["R"], cmap=STRESS_CMAP,
                     s=8, alpha=0.5, vmin=0, vmax=1)
    cbar = plt.colorbar(sc, ax=ax4)
    cbar.set_label("R score", color="#AAAAAA", fontsize=9)
    cbar.ax.tick_params(colors="#888888")

    # Draw the α·S + β·D = 0.25 and 0.5 lines
    s_range = np.linspace(0, 1, 100)
    ax4.plot(s_range, (0.25 - alpha*s_range)/beta, "--", color="white",
             linewidth=0.9, alpha=0.6, label="R=0.25")
    ax4.plot(s_range, (0.50 - alpha*s_range)/beta, "--", color="#E74C3C",
             linewidth=0.9, alpha=0.7, label="R=0.50")
    ax4.set_xlim(0, 1); ax4.set_ylim(0, 1)
    ax4.set_title(f"S vs D Feature Space  (α={alpha}, β={beta})", **title_kw)
    ax4.set_xlabel("Sentiment Volatility Score (S)", **label_kw)
    ax4.set_ylabel("Activity Density Score (D)", **label_kw)
    ax4.tick_params(**tick_kw)
    ax4.legend(fontsize=8, facecolor="#1E1E2E", labelcolor="white", edgecolor="none")
    ax4.spines[["top","right","left","bottom"]].set_color("#333")

    # ── 5. Confusion Matrix ────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor("#161B22")
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, ax=ax5,
                annot=True, fmt="d", cmap="Blues",
                xticklabels=["Low","Mod","High"],
                yticklabels=["Low","Mod","High"],
                linewidths=0.5, linecolor="#1E1E2E",
                annot_kws={"color":"white","size":11})
    ax5.set_title("Confusion Matrix", **title_kw)
    ax5.set_xlabel("Predicted", **label_kw)
    ax5.set_ylabel("Actual", **label_kw)
    ax5.tick_params(**tick_kw)

    # ── 6. Feature Importance ─────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, :2])
    ax6.set_facecolor("#161B22")
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS)
    importances = importances.sort_values(ascending=True)
    colors_fi = ["#E74C3C" if v > importances.quantile(0.75)
                 else "#F39C12" if v > importances.quantile(0.5)
                 else "#3498DB" for v in importances.values]
    ax6.barh(importances.index, importances.values, color=colors_fi, edgecolor="none")
    ax6.set_title("Feature Importance (GradientBoosting)", **title_kw)
    ax6.set_xlabel("Importance", **label_kw)
    ax6.tick_params(**tick_kw)
    ax6.spines[["top","right","left","bottom"]].set_color("#333")

    # ── 7. Burnout trend over weeks (by risk group) ────────────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.set_facecolor("#161B22")
    for team, color, name in zip([0, 8, 14],
                                  ["#2ECC71", "#F39C12", "#E74C3C"],
                                  ["Low-stress team", "Mid-stress team", "High-stress team"]):
        trend = fused_df[fused_df["team_id"]==team].groupby("week")["R"].mean()
        ax7.plot(trend.index, trend.values, color=color, linewidth=2, label=name, marker="o", ms=4)
    ax7.set_title("R Score Trend Over Weeks", **title_kw)
    ax7.set_xlabel("Week", **label_kw)
    ax7.set_ylabel("Avg Burnout Risk (R)", **label_kw)
    ax7.tick_params(**tick_kw)
    ax7.legend(fontsize=8, facecolor="#1E1E2E", labelcolor="white", edgecolor="none")
    ax7.spines[["top","right","left","bottom"]].set_color("#333")

    # ── 8. S and D component over time (high-stress team) ─────────────────
    ax8 = fig.add_subplot(gs[3, :])
    ax8.set_facecolor("#161B22")
    high_stress = fused_df[fused_df["stress_prone"]==True].groupby("week")[["S","D","R"]].mean()
    low_stress  = fused_df[fused_df["stress_prone"]==False].groupby("week")[["S","D","R"]].mean()
    weeks = high_stress.index

    ax8.fill_between(weeks, low_stress["R"],  alpha=0.15, color="#2ECC71")
    ax8.fill_between(weeks, high_stress["R"], alpha=0.15, color="#E74C3C")
    ax8.plot(weeks, low_stress["S"],   "--", color="#2ECC71", linewidth=1.5, alpha=0.8, label="S (low-stress group)")
    ax8.plot(weeks, low_stress["D"],   ":",  color="#2ECC71", linewidth=1.5, alpha=0.8, label="D (low-stress group)")
    ax8.plot(weeks, low_stress["R"],   "-",  color="#2ECC71", linewidth=2.5, label="R (low-stress group)")
    ax8.plot(weeks, high_stress["S"],  "--", color="#F39C12", linewidth=1.5, alpha=0.8, label="S (high-stress group)")
    ax8.plot(weeks, high_stress["D"],  ":",  color="#F39C12", linewidth=1.5, alpha=0.8, label="D (high-stress group)")
    ax8.plot(weeks, high_stress["R"],  "-",  color="#E74C3C", linewidth=2.5, label="R (high-stress group)")
    ax8.axhline(0.25, color="white", linestyle="--", linewidth=0.7, alpha=0.5)
    ax8.axhline(0.50, color="#E74C3C", linestyle="--", linewidth=0.7, alpha=0.5)
    ax8.set_title("S, D and R Components Over Time  —  Low vs High Stress Groups",
                  **title_kw)
    ax8.set_xlabel("Week", **label_kw)
    ax8.set_ylabel("Score", **label_kw)
    ax8.set_ylim(0, 1)
    ax8.tick_params(**tick_kw)
    ax8.legend(ncol=3, fontsize=8, facecolor="#1E1E2E", labelcolor="white",
               edgecolor="none", loc="upper left")
    ax8.spines[["top","right","left","bottom"]].set_color("#333")

    plt.savefig("burnout_pipeline_results.png",
                dpi=150, bbox_inches="tight", facecolor="#0D1117")
    plt.close()
    print("\nVisualization saved → burnout_pipeline_results.png")


# =============================================================================
# MAIN — Run Full Pipeline
# =============================================================================

if __name__ == "__main__":
    print("="*60)
    print("STEP 1 — Generating synthetic datasets")
    print("="*60)
    email_raw       = generate_email_features(n_employees=150, n_weeks=12)
    workstation_raw = generate_workstation_features(n_employees=150, n_weeks=12)
    print(f"  Email records      : {len(email_raw):,}")
    print(f"  Workstation records: {len(workstation_raw):,}")

    print("\nSTEP 2 — NLP Branch: Computing Sentiment Volatility (S)")
    email_features = compute_sentiment_volatility(email_raw)
    print(f"  S range: [{email_features['S'].min():.3f}, {email_features['S'].max():.3f}]")

    print("\nSTEP 3 — Activity Branch: Computing Activity Density (D)")
    workstation_features = compute_activity_density(workstation_raw)
    print(f"  D range: [{workstation_features['D'].min():.3f}, {workstation_features['D'].max():.3f}]")

    print("\nSTEP 4 — Feature-Level Fusion + Burnout Risk Scoring")
    ALPHA, BETA = 0.6, 0.4
    fused_df, alpha, beta = fuse_features(
        email_features, workstation_features, alpha=ALPHA, beta=BETA
    )
    print(f"  Formula: R = {alpha}·S + {beta}·D")
    print(f"  R range: [{fused_df['R'].min():.3f}, {fused_df['R'].max():.3f}]")
    print(f"  Label breakdown:\n{fused_df['burnout_label'].value_counts().rename({0:'Low',1:'Moderate',2:'High'}).to_string()}")

    print("\nSTEP 5 — Training GradientBoosting Model (XGBoost-equivalent)")
    model, scaler, X_test, y_test, y_pred = train_model(fused_df)

    print("\nSTEP 6 — Generating Visualizations")
    plot_all(fused_df, model, scaler, X_test, y_test, y_pred, alpha, beta)

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"  Total records processed : {len(fused_df):,}")
    print(f"  Employees               : 150  |  Teams: 15  |  Weeks: 12")
    print(f"  Burnout formula         : R = {alpha}·S + {beta}·D")
    print(f"  Output                  : burnout_pipeline_results.png")