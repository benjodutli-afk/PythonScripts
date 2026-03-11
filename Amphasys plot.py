import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#df = pd.read_excel(r"C:\Users\qdemeyere\Downloads\P43-0988-Feq1 and 2 gates.xlsx")
df = pd.read_excel(r"C:\Users\dutb\OneDrive - ZHAW\GlycoEra\CDM Continuous process deveopment\2025\2025-CW38\Amphasys\Amphasys_CW38.xlsx")

parameter = "F1 Median A"

required_cols = {"Bioreactor", "F1 Median A", parameter}
if not required_cols.issubset(df.columns):
    raise ValueError(f"Missing one or more required columns: {required_cols}")


df_grouped = df.groupby(["Bioreactor", "HPI"], as_index=False)[parameter].mean()

sns.set(style="whitegrid")

plt.figure(figsize=(10, 6))
sns.lineplot(
    data=df_grouped,
    x="HPI",
    y=parameter,
    hue="Bioreactor",
    marker="o"
)

plt.title("Cell Size (Median A) vs HPI by Bioreactor")
plt.xlabel("HPI (Time of Sampling)")
plt.ylabel(parameter)
plt.legend(title="Bioreactor")
plt.tight_layout()
plt.show()