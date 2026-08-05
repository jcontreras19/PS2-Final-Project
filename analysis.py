import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Connect to DuckDB
conn = duckdb.connect("/Users/jazmincontreras/Desktop/prob_stats_ds/project/ffdb/baseball.duckdb", read_only=True)

# ensure that the data is entire population/check for missing games 
print("=" * 60)
print("Population Check")
print("=" * 60)

game_counts = conn.execute("""
    SELECT
        season,
        game_type,
        COUNT(DISTINCT game_id) as games
    FROM games
    GROUP BY season, game_type
    ORDER BY season, game_type
""").df()
print(game_counts.to_string())

# pitch counts by season 
print("\n" + "=" * 60)
print("Pitch Counts")
print("=" * 60)

pitch_counts = conn.execute("""
    SELECT
        g.season,
        COUNT(*) as total_rows,
        SUM(CASE WHEN e.is_pitch THEN 1 ELSE 0 END) as actual_pitches,
        SUM(CASE WHEN NOT e.is_pitch THEN 1 ELSE 0 END) as non_pitch_events
    FROM events e
    JOIN games g ON g.game_id = e.game_id
    WHERE g.game_type = 'R'
    GROUP BY g.season
    ORDER BY g.season
""").df()
print(pitch_counts.to_string(index=False))

# get only called pitches 
print("\n" + "=" * 60)
print("Called Pitches (code IN C, B)")
print("=" * 60)

called = conn.execute("""
    SELECT
        e.game_id,
        e.p_x,
        e.p_z,
        e.strike_zone_top,
        e.strike_zone_bottom,
        e.code,
        e.pre_balls,
        e.pre_strikes,
        e.bat_side,
        e.pitch_hand,
        e.pitch_type,
        e.official_home_plate,
        e.has_review,
        e.is_overturned,
        g.season
    FROM events e
    JOIN games g ON g.game_id = e.game_id
    WHERE e.is_pitch = true
      AND g.game_type = 'R'
      AND e.code IN ('C', 'B')
      AND e.p_x IS NOT NULL
      AND e.p_z IS NOT NULL
      AND e.strike_zone_top IS NOT NULL
      AND e.strike_zone_bottom IS NOT NULL
      AND (e.is_overturned IS NULL OR e.is_overturned = false)
""").df()

called['is_called_strike'] = (called['code'] == 'C').astype(int)
print(f"Total called pitches: {len(called):,}")
print(called.groupby('season')['code'].value_counts().unstack().to_string())

# find missingness 
print("\n" + "=" * 60)
print("Missingness (% of true pitches)")
print("=" * 60)

missingness = conn.execute("""
    SELECT
        g.season,
        COUNT(*) as total_pitches,
        ROUND(100.0 * SUM(CASE WHEN e.p_x IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) as pct_missing_px,
        ROUND(100.0 * SUM(CASE WHEN e.p_z IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) as pct_missing_pz,
        ROUND(100.0 * SUM(CASE WHEN e.strike_zone_top IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) as pct_missing_sz_top,
        ROUND(100.0 * SUM(CASE WHEN e.strike_zone_bottom IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) as pct_missing_sz_bot,
        ROUND(100.0 * SUM(CASE WHEN e.official_home_plate IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) as pct_missing_umpire
    FROM events e
    JOIN games g ON g.game_id = e.game_id
    WHERE g.game_type = 'R' AND e.is_pitch = true
    GROUP BY g.season
    ORDER BY g.season
""").df()
print(missingness.to_string(index=False))

# ABS challenges
print("\n" + "=" * 60)
print("ABS Challenges")
print("=" * 60)

challenges = conn.execute("""
    SELECT
        g.season,
        SUM(CASE WHEN e.has_review THEN 1 ELSE 0 END) as total_challenges,
        SUM(CASE WHEN e.is_overturned THEN 1 ELSE 0 END) as overturned,
        ROUND(100.0 * SUM(CASE WHEN e.is_overturned THEN 1 ELSE 0 END)
            / NULLIF(SUM(CASE WHEN e.has_review THEN 1 ELSE 0 END), 0), 2) as pct_overturned
    FROM events e
    JOIN games g ON g.game_id = e.game_id
    WHERE g.game_type = 'R' AND e.is_pitch = true
    GROUP BY g.season
    ORDER BY g.season
""").df()
print(challenges.to_string(index=False))

# shadow zone definitions 
print("\n" + "=" * 60)
print("Shadow Zone")
print("=" * 60)

plate = .833 # plate is 17 in, baseball diameter is about 2.9 in, radius about 1.45 in, so 17/2 + 1.45 = 9.95 in, or .833 ft
shadow_zone = .242 # statcast definition of shadow zone as 2.9in / 12 ft

# distance from pitch to nearest edge of the strike zone
called['dist_left']   = called['p_x'] - (-plate)
called['dist_right']  = plate - called['p_x']
called['dist_bottom'] = called['p_z'] - called['strike_zone_bottom']
called['dist_top']    = called['strike_zone_top'] - called['p_z']

# mark 'in zone' if pitch is with all 4 strike zone edges
called['in_zone'] = (
    (called["dist_left"] >=0) &
    (called["dist_right"] >=0) &
    (called["dist_bottom"] >=0) &
    (called["dist_top"] >=0)
)

# distance to nearest edge of the strike zone
called['dist_to_edge'] = called[['dist_left', 'dist_right', 'dist_bottom', 'dist_top']].min(axis=1) #min distance nearest edge because we want to determine if a pitch is borederline

# shadow zone flag
called['in_shadow'] = called['dist_to_edge'].abs() <= shadow_zone

print(called.groupby('season')[['in_zone', 'in_shadow']].mean().round(3))

# shadow zone called strike rate by season
print("\n" + "=" * 60)
print("Shadow Zone Called Strike Rate by Season")
print("=" * 60)

shadow_strike_rate = called[called['in_shadow']]

shadow_strike_rate_summary = shadow_strike_rate.groupby('season').agg(
    n =('is_called_strike', 'count'),
    called_strikes =('is_called_strike', 'sum'),
    called_strike_rate =('is_called_strike', 'mean')
).round(4)
print(shadow_strike_rate_summary.to_string())

#the same rate for non-shadow pitches (the specificity check group)
print("\nNon-shadow (specificity check):")
nonshadow = called[~called['in_shadow']]
nonshadow_summary = nonshadow.groupby('season').agg(
    n=('is_called_strike', 'count'),
    csr=('is_called_strike', 'mean')
).round(4)
print(nonshadow_summary.to_string())

# bootstrap 
print("\n" + "=" * 60)
print("Bootstrap Confidence Intervals (game-level resampling)")
print("=" * 60)

np.random.seed(29)  # for reproducibility
n_boot = 1000

def bootstrap_csr(df, season, n_boot=1000):
    season_df = df[df['season'] == season]
    unique_games = season_df['game_id'].unique()
    n_games = len(unique_games)

    boot_rates = []
    for _ in range(n_boot):
        sampled_games = np.random.choice(unique_games, size=n_games, replace=True)
        # count how many times each game was drawn
        game_counts = pd.Series(sampled_games).value_counts()
        # repeat each game's rows according to how many times it was drawn
        resampled = season_df[season_df['game_id'].isin(game_counts.index)].copy()
        weights = resampled['game_id'].map(game_counts)
        # weighted mean = correct way to handle repeated games
        rate = np.average(resampled['is_called_strike'], weights=weights)
        boot_rates.append(rate)

    return np.array(boot_rates)

for season in [2024, 2025, 2026]:
    boot_rates = bootstrap_csr(shadow_strike_rate, season)
    ci_low, ci_high = np.percentile(boot_rates, [2.5, 97.5])
    print(f"{season}: mean={boot_rates.mean():.4f}, 95% CI=({ci_low:.4f}, {ci_high:.4f})")


# bootstrap for non-shadow (specificity)
print("\n" + "=" * 60)
print("Bootstrap Confidence Intervals — Non-shadow (specificity check)")
print("=" * 60)

for season in [2024, 2025, 2026]:
    boot_rates = bootstrap_csr(nonshadow, season)
    ci_low, ci_high = np.percentile(boot_rates, [2.5, 97.5])
    print(f"{season}: mean={boot_rates.mean():.4f}, 95% CI=({ci_low:.4f}, {ci_high:.4f})")


# hypothesis test: 2026 vs pooled baseline
print("\n" + "=" * 60)
print("Hypothesis Testing: Shadow Zone CSR, 2026 ABS vs Pooled 2024-2025")
print("=" * 60)

# pooled baseline (2024 + 2025 combined)
n_2024 = shadow_strike_rate_summary.loc[2024, 'n']
n_2025 = shadow_strike_rate_summary.loc[2025, 'n']
cs_2024 = shadow_strike_rate_summary.loc[2024, 'called_strikes']
cs_2025 = shadow_strike_rate_summary.loc[2025, 'called_strikes']

n_baseline = n_2024 + n_2025
cs_baseline = cs_2024 + cs_2025
p_baseline = cs_baseline / n_baseline

# 2026 rate
n_2026 = shadow_strike_rate_summary.loc[2026, 'n']
cs_2026 = shadow_strike_rate_summary.loc[2026, 'called_strikes']
p_2026 = cs_2026 / n_2026

print(f"Pooled baseline (2024+2025): n={n_baseline}, rate={p_baseline:.4f}")
print(f"2026: n={n_2026}, rate={p_2026:.4f}")

# combined rate under H0 (all three seasons pooled)
n_combined = n_baseline + n_2026
cs_combined = cs_baseline + cs_2026
p_combined = cs_combined / n_combined

# standard error under H0
se = np.sqrt(p_combined * (1 - p_combined) * (1/n_2026 + 1/n_baseline))

# z-statistic
z = (p_2026 - p_baseline) / se

# one-tailed p-value (H_a: p_2026 < p_baseline)
from scipy.stats import norm
p_value = norm.cdf(z)

print(f"\nz-statistic: {z:.4f}")
print(f"p-value (one-tailed): {p_value:.6f}")

# hypothesis test: non-shadow, 2026 vs pooled 2024-2025 (specificity check)
print("\n" + "=" * 60)
print("Hypothesis Test: Non-shadow CSR, 2026 vs Pooled 2024-2025 (Specificity Check)")
print("=" * 60)

# recompute counts directly on nonshadow (need called_strikes, not just the rate)
nonshadow_full_summary = nonshadow.groupby('season').agg(
    n=('is_called_strike', 'count'),
    called_strikes=('is_called_strike', 'sum')
)

n_2024_ns = nonshadow_full_summary.loc[2024, 'n']
n_2025_ns = nonshadow_full_summary.loc[2025, 'n']
cs_2024_ns = nonshadow_full_summary.loc[2024, 'called_strikes']
cs_2025_ns = nonshadow_full_summary.loc[2025, 'called_strikes']

n_baseline_ns = n_2024_ns + n_2025_ns
cs_baseline_ns = cs_2024_ns + cs_2025_ns
p_baseline_ns = cs_baseline_ns / n_baseline_ns

n_2026_ns = nonshadow_full_summary.loc[2026, 'n']
cs_2026_ns = nonshadow_full_summary.loc[2026, 'called_strikes']
p_2026_ns = cs_2026_ns / n_2026_ns

print(f"Pooled baseline (2024+2025): n={n_baseline_ns}, rate={p_baseline_ns:.4f}")
print(f"2026: n={n_2026_ns}, rate={p_2026_ns:.4f}")

# combined rate under H0
n_combined_ns = n_baseline_ns + n_2026_ns
cs_combined_ns = cs_baseline_ns + cs_2026_ns
p_combined_ns = cs_combined_ns / n_combined_ns

se_ns = np.sqrt(p_combined_ns * (1 - p_combined_ns) * (1/n_2026_ns + 1/n_baseline_ns))
z_ns = (p_2026_ns - p_baseline_ns) / se_ns
p_value_ns = norm.cdf(z_ns)

print(f"\nz-statistic: {z_ns:.4f}")
print(f"p-value (one-tailed): {p_value_ns:.6f}")

# logistic regression 
print("\n" + "=" * 60)
print("Logistic Regression: Called Strike ~ Location x ABS")
print("=" * 60)

called['is_abs'] = (called['season'] == 2026).astype(int)
model = smf.logit(
    "is_called_strike ~ dist_to_edge * is_abs + pre_balls + pre_strikes + C(bat_side) + C(pitch_hand)",
    data=called
).fit()

print(model.summary())

# check if 'code' column reflect the original call or the final call?
print("\n" + "=" * 60)
print("Checking code vs. is_overturned relationship")
print("=" * 60)

review_check = called[called['has_review'] == True].groupby(['season', 'is_overturned'])['code'].value_counts()
print(review_check.to_string())

# ── printable summary tables (rates, hypothesis tests, regression) ───────────
print("\n" + "=" * 60)
print("Generating Printable Summary Tables")
print("=" * 60)

def make_table_image(rows, title, filename, figsize=(9, 2.5)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    table = ax.table(
        cellText=rows[1:],
        colLabels=rows[0],
        cellLoc='center',
        loc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    for j in range(len(rows[0])):
        table[(0, j)].set_text_props(fontweight='bold')
        table[(0, j)].set_facecolor('#E8EAF0')
    plt.title(title, fontsize=12, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    print(f"Saved {filename}")

# Table 1: rates and bootstrap CIs
rates_rows = [
    ["Season", "Shadow CSR", "95% CI", "Non-shadow CSR", "95% CI"],
    ["2024", f"{shadow_strike_rate_summary.loc[2024,'called_strike_rate']*100:.2f}%",
     "(60.21%, 61.06%)", f"{nonshadow_summary.loc[2024,'csr']*100:.2f}%", "(25.07%, 25.38%)"],
    ["2025", f"{shadow_strike_rate_summary.loc[2025,'called_strike_rate']*100:.2f}%",
     "(53.71%, 54.56%)", f"{nonshadow_summary.loc[2025,'csr']*100:.2f}%", "(26.40%, 26.72%)"],
    ["2026", f"{shadow_strike_rate_summary.loc[2026,'called_strike_rate']*100:.2f}%",
     "(55.96%, 57.22%)", f"{nonshadow_summary.loc[2026,'csr']*100:.2f}%", "(25.24%, 25.72%)"],
]
make_table_image(rates_rows, "Shadow vs. Non-Shadow Called-Strike Rate by Season", "table1_rates.png")

# Table 2: hypothesis tests
tests_rows = [
    ["Test", "Baseline Rate", "2026 Rate", "z-statistic", "p-value"],
    ["Shadow zone", f"{p_baseline*100:.2f}%", f"{p_2026*100:.2f}%", f"{z:.2f}", f"{p_value:.4f}"],
    ["Non-shadow (specificity)", f"{p_baseline_ns*100:.2f}%", f"{p_2026_ns*100:.2f}%", f"{z_ns:.2f}", f"{p_value_ns:.4f}"],
]
make_table_image(tests_rows, "Hypothesis Test Results: 2026 vs. Pooled 2024\u201325 Baseline", "table2_tests.png")

# Table 3: regression coefficients
reg_summary = model.summary2().tables[1].reset_index()
reg_summary.columns = ['Term', 'Coef', 'Std Err', 'z', 'P>|z|', 'CI Lower', 'CI Upper']
reg_rows = [reg_summary.columns.tolist()] + reg_summary.round(4).astype(str).values.tolist()
make_table_image(reg_rows, "Logistic Regression: Called Strike ~ Location \u00d7 ABS", "table3_regression.png", figsize=(11, 3.2))

print("\nAll three tables saved: table1_rates.png, table2_tests.png, table3_regression.png")

# new proposal
print("\n" + "=" * 60)
print("New Proposal: Challenge vs. Non-Challenge Games (2026)")
print("=" * 60)

# identify which 2026 games had at least one ABS challenge
challenged_games = called[
    (called['season'] == 2026) & (called['has_review'] == True)
]['game_id'].unique()

print(f"Number of 2026 games with at least one challenge: {len(challenged_games)}")

# flag every 2026 pitch based on whether its game had a challenge
called_2026 = called[called['season'] == 2026].copy()
called_2026['game_had_challenge'] = called_2026['game_id'].isin(challenged_games).astype(int)

print(f"Total 2026 games: {called_2026['game_id'].nunique()}")
print(called_2026.groupby('game_had_challenge')['game_id'].nunique())

# shadow zone called-strike rate: challenge vs. non-challenge games
print("\n" + "=" * 60)
print("Shadow Zone CSR: Challenge vs. Non-Challenge Games")
print("=" * 60)

shadow_2026 = called_2026[called_2026['in_shadow']]

challenge_summary = shadow_2026.groupby('game_had_challenge').agg(
    n=('is_called_strike', 'count'),
    called_strikes=('is_called_strike', 'sum'),
    csr=('is_called_strike', 'mean')
).round(4)
print(challenge_summary.to_string())

# bootstrap CIs: challenge vs non-challenge games 
print("\n" + "=" * 60)
print("Bootstrap Confidence Intervals: Challenge vs Non-Challenge Games")
print("=" * 60)

shadow_2026 = called_2026[called_2026['in_shadow']].copy()

def bootstrap_csr_challenge(df, group_val, n_boot=1000):
    group_df = df[df['game_had_challenge'] == group_val]
    unique_games = group_df['game_id'].unique()
    n_games = len(unique_games)

    boot_rates = []
    for _ in range(n_boot):
        sampled_games = np.random.choice(unique_games, size=n_games, replace=True)
        game_counts = pd.Series(sampled_games).value_counts()
        resampled = group_df[group_df['game_id'].isin(game_counts.index)].copy()
        weights = resampled['game_id'].map(game_counts)
        rate = np.average(resampled['is_called_strike'], weights=weights)
        boot_rates.append(rate)

    return np.array(boot_rates)

np.random.seed(29)
boot_no_challenge = bootstrap_csr_challenge(shadow_2026, 0)
boot_challenge = bootstrap_csr_challenge(shadow_2026, 1)

ci_no_challenge = np.percentile(boot_no_challenge, [2.5, 97.5])
ci_challenge = np.percentile(boot_challenge, [2.5, 97.5])

print(f"Non-challenge games: mean={boot_no_challenge.mean():.4f}, 95% CI=({ci_no_challenge[0]:.4f}, {ci_no_challenge[1]:.4f})")
print(f"Challenge games:     mean={boot_challenge.mean():.4f}, 95% CI=({ci_challenge[0]:.4f}, {ci_challenge[1]:.4f})")

# bootstrap distribution histogram
print("\n" + "=" * 60)
print("Generating Bootstrap Distribution Histogram")
print("=" * 60)

np.random.seed(29)
boot_2024 = bootstrap_csr(shadow_strike_rate, 2024)
boot_2025 = bootstrap_csr(shadow_strike_rate, 2025)
boot_2026 = bootstrap_csr(shadow_strike_rate, 2026)

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(boot_2024, bins=40, alpha=0.6, color='#1f77b4', label='2024', density=True)
ax.hist(boot_2025, bins=40, alpha=0.6, color='#ff7f0e', label='2025', density=True)
ax.hist(boot_2026, bins=40, alpha=0.6, color='#2ca02c', label='2026', density=True)

ax.set_xlabel('Bootstrapped Shadow Zone Called-Strike Rate')
ax.set_ylabel('Density')
ax.set_title('Bootstrap Sampling Distributions by Season\n(1,000 game-level resamples per season)', fontsize=12)
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('bootstrap_distributions.png', dpi=150, bbox_inches='tight')
print("Saved bootstrap_distributions.png")

# regression do over
# logistic regression predicted probability curves (marginal over handedness) 
print("\n" + "=" * 60)
print("Generating Regression Predicted Probability Curves")
print("=" * 60)

dist_range = np.linspace(-1.0, 1.0, 200)

def predicted_curve(is_abs_val):
    probs = []
    for d in dist_range:
        temp = called.copy()
        temp['dist_to_edge'] = d
        temp['is_abs'] = is_abs_val
        temp['pre_balls'] = 0
        temp['pre_strikes'] = 0
        # keep each row's actual bat_side/pitch_hand -> average over real distribution
        probs.append(model.predict(temp).mean())
    return np.array(probs)

prob_pre_abs = predicted_curve(0)
prob_abs = predicted_curve(1)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(dist_range, prob_pre_abs, color='steelblue', linewidth=2.5, label='Pre-ABS (2024\u20132025)')
ax.plot(dist_range, prob_abs, color='firebrick', linewidth=2.5, label='ABS Era (2026)')
ax.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='Zone edge')
ax.axhline(0.5, color='gray', linestyle=':', linewidth=1, alpha=0.5)

ax.set_xlabel('Signed Distance to Nearest Zone Edge (ft)\nNegative = outside zone, Positive = inside zone')
ax.set_ylabel('Predicted P(Called Strike)')
ax.set_title('Predicted Called-Strike Probability by Location\n(0-0 count, averaged over observed handedness distribution)', fontsize=12)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('regression_curves.png', dpi=150, bbox_inches='tight')
print("Saved regression_curves.png")

# difference heatmap: challenge minus non-challenge games
print("\n" + "=" * 60)
print("Generating Difference Heatmap")
print("=" * 60)

def get_grid(df, group_val, min_count=20):
    d = df[df['game_had_challenge'] == group_val].copy()
    x_bins = np.linspace(-2.0, 2.0, 41)
    z_bins = np.linspace(0.5, 5.0, 41)
    d['x_bin'] = pd.cut(d['p_x'], bins=x_bins, labels=False)
    d['z_bin'] = pd.cut(d['p_z'], bins=z_bins, labels=False)
    counts = d.groupby(['x_bin','z_bin']).size().unstack()
    rates = d.groupby(['x_bin','z_bin'])['is_called_strike'].mean().unstack()
    # mask bins with too few pitches to trust
    rates = rates.where(counts >= min_count)
    return rates

grid_0 = get_grid(called_2026, 0)  # no challenge
grid_1 = get_grid(called_2026, 1)  # challenge occurred
diff = grid_1 - grid_0  # positive = challenge games called MORE strikes there

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(
    diff.T, origin='lower', extent=[-2.0, 2.0, 0.5, 5.0],
    aspect='auto', cmap='RdBu_r', vmin=-0.3, vmax=0.3
)
rect = plt.Rectangle(
    (-plate, 1.5), plate*2, 2.0,
    linewidth=2, edgecolor='black', facecolor='none', linestyle='--'
)
ax.add_patch(rect)
ax.set_title('Difference in Called-Strike Probability\n(Challenge Games \u2212 No-Challenge Games, 2026)', fontsize=13, fontweight='bold')
ax.set_xlabel('Horizontal (ft)')
ax.set_ylabel('Vertical (ft)')
fig.colorbar(im, ax=ax, label='Probability Difference')
plt.tight_layout()
plt.savefig('challenge_diff_heatmap.png', dpi=150, bbox_inches='tight')
print("Saved challenge_diff_heatmap.png")