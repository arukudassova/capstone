import pandas as pd
import pymannkendall as mk
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

# 1. Load & merge GEE exports
lc = pd.read_csv('Northern_Katpar_LandCover_2018_2026.csv')
era5 = pd.read_csv('Northern_Katpar_ERA5_2018_2026.csv')

df = pd.merge(lc[['year', 'Steppe_km2', 'Shrubs_km2', 'BareSoil_km2', 'Roads_km2']],
              era5[['year', 'Precip_mm', 'Temp_C']],
              on='year').sort_values('year')

# Combined anthropogenic/disturbed surface area (Roads + Bare Soil)
df['Disturbed_km2'] = df['Roads_km2'] + df['BareSoil_km2']

print("=== MERGED DATASET (2018–2026) ===")
print(df.round(2).to_string(index=False))

# 2. Mann-Kendall Trend Tests (2018–2026)
print("\n=== MANN-KENDALL TREND TEST RESULTS (2018–2026) ===")
variables = ['Steppe_km2', 'Shrubs_km2', 'BareSoil_km2', 'Roads_km2', 'Disturbed_km2', 'Precip_mm', 'Temp_C']
for col in variables:
    res = mk.original_test(df[col])
    print(f"{col:15s} | Trend: {res.trend:10s} | p-value: {res.p:.4f} | Sen's Slope: {res.slope:+.3f}/yr")

# 3. Spearman Correlation: Land Cover vs. Climate Confounders
print("\n=== SPEARMAN CORRELATIONS WITH PRECIPITATION & TEMPERATURE ===")
for col in ['Steppe_km2', 'Shrubs_km2', 'Disturbed_km2']:
    r_p, p_p = spearmanr(df[col], df['Precip_mm'])
    r_t, p_t = spearmanr(df[col], df['Temp_C'])
    print(f"{col:15s} vs Precip: r = {r_p:+.3f} (p={p_p:.3f}) | vs Temp: r = {r_t:+.3f} (p={p_t:.3f})")

# 4. Save 2-Panel Publication Figure for Capstone Report
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

# Top panel: Disturbed vs. Shrubs area
ax1.plot(df['year'], df['Disturbed_km2'], marker='o', color='#d95f02', linewidth=2.5, label='Disturbed Surface (Roads + Bare Soil, km²)')
ax1.plot(df['year'], df['Shrubs_km2'], marker='s', color='#1a9641', linewidth=2.5, label='Shrubs (km²)')
ax1.set_ylabel('Area (km²)', fontsize=11)
ax1.set_title('Northern Katpar Land Cover vs. ERA5-Land Spring/Summer Climate (2018–2026)', fontsize=12, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend(loc='upper left')

# Bottom panel: ERA5-Land Precipitation & Temperature
ax2_t = ax2.twinx()
bars = ax2.bar(df['year'], df['Precip_mm'], color='#377eb8', alpha=0.45, width=0.5, label='Apr–Jul Precipitation (mm)')
line = ax2_t.plot(df['year'], df['Temp_C'], marker='^', color='#e41a1c', linewidth=2, label='Apr–Jul Mean Temp (°C)')

ax2.set_ylabel('Precipitation (mm)', color='#377eb8', fontsize=11)
ax2_t.set_ylabel('Mean Temperature (°C)', color='#e41a1c', fontsize=11)
ax2.set_xlabel('Year', fontsize=11)
ax2.grid(True, linestyle='--', alpha=0.5)

# Combined legend for bottom panel
lines_1, labels_1 = ax2.get_legend_handles_labels()
lines_2, labels_2 = ax2_t.get_legend_handles_labels()
ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

plt.tight_layout()
plt.savefig('katpar_era5_mann_kendall.png', dpi=300)
print("\nSaved figure: katpar_era5_mann_kendall.png")