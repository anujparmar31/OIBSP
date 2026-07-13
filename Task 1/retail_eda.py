"""
=============================================================================
  RETAIL SALES DATA - EXPLORATORY DATA ANALYSIS (EDA)
  Oasis Infobyte Internship Task 1
  Author: Anuj Parmar
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings
import os

warnings.filterwarnings("ignore")
matplotlib.use("Agg")

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eda_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE     = ["#7C3AED", "#EC4899", "#06B6D4", "#10B981", "#F59E0B", "#EF4444"]
CAT_COLORS  = {"Beauty": "#EC4899", "Clothing": "#7C3AED", "Electronics": "#06B6D4"}
GENDER_COLS = {"Male": "#3B82F6", "Female": "#F472B6"}

plt.rcParams.update({
    "figure.facecolor":  "#0F0F1A",
    "axes.facecolor":    "#1A1A2E",
    "axes.edgecolor":    "#2E2E4E",
    "axes.labelcolor":   "#E2E8F0",
    "axes.titlecolor":   "#F8FAFC",
    "xtick.color":       "#94A3B8",
    "ytick.color":       "#94A3B8",
    "text.color":        "#E2E8F0",
    "grid.color":        "#2E2E4E",
    "grid.linewidth":    0.6,
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "legend.fontsize":   10,
    "legend.facecolor":  "#1A1A2E",
    "legend.edgecolor":  "#2E2E4E",
})

def save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  saved: {path}")

print("SECTION 1: DATA LOADING & CLEANING")
df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "retail_sales_dataset.csv"))
df["Date"] = pd.to_datetime(df["Date"])
df = df.drop_duplicates()
df["Month"]      = df["Date"].dt.to_period("M")
df["Month_Name"] = df["Date"].dt.strftime("%b")
df["Month_Num"]  = df["Date"].dt.month
df["Quarter"]    = df["Date"].dt.to_period("Q")
df["Year"]       = df["Date"].dt.year
df["DayOfWeek"]  = df["Date"].dt.day_name()
bins   = [17, 25, 35, 45, 55, 65]
labels = ["18-25", "26-35", "36-45", "46-55", "56-65"]
df["Age_Group"] = pd.cut(df["Age"], bins=bins, labels=labels, right=True)
print(f"  Shape: {df.shape}, Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")

print("SECTION 2: DESCRIPTIVE STATISTICS")
numeric_cols = ["Age", "Quantity", "Price per Unit", "Total Amount"]
for col in numeric_cols:
    s = df[col]
    print(f"  {col}: mean={s.mean():.2f}, median={s.median():.2f}, mode={s.mode()[0]}, std={s.std():.2f}")

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Descriptive Statistics Dashboard", fontsize=16, fontweight="bold", color="#F8FAFC", y=1.01)
for ax, col, color in zip(axes.flat, numeric_cols, PALETTE):
    data = df[col]
    ax.hist(data, bins=28, color=color, alpha=0.85, edgecolor="#0F0F1A", linewidth=0.4)
    ax.axvline(data.mean(),   color="#FACC15", linewidth=2.0, linestyle="--",  label=f"Mean   {data.mean():.1f}")
    ax.axvline(data.median(), color="#34D399", linewidth=2.0, linestyle="-.",  label=f"Median {data.median():.1f}")
    ax.axvline(data.mode()[0],color="#F87171", linewidth=2.0, linestyle=":",   label=f"Mode   {data.mode()[0]:.0f}")
    ax.set_title(col, fontweight="bold"); ax.set_xlabel("Value"); ax.set_ylabel("Frequency")
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.4)
plt.tight_layout(); save(fig, "01_descriptive_statistics.png")

print("SECTION 3: TIME SERIES ANALYSIS")
monthly = df.groupby("Month", sort=True)["Total Amount"].agg(["sum","count","mean"]).rename(columns={"sum":"Revenue","count":"Transactions","mean":"Avg_Order"})
monthly.index = monthly.index.to_timestamp()
cat_monthly = df.groupby(["Month","Product Category"],sort=True)["Total Amount"].sum().unstack("Product Category").fillna(0)
cat_monthly.index = cat_monthly.index.to_timestamp()

fig, axes = plt.subplots(3, 1, figsize=(14, 13))
fig.suptitle("Time Series Analysis - Monthly Sales Trends", fontsize=16, fontweight="bold", color="#F8FAFC")
ax = axes[0]
ax.fill_between(monthly.index, monthly["Revenue"], alpha=0.25, color="#7C3AED")
ax.plot(monthly.index, monthly["Revenue"], color="#A78BFA", linewidth=2.5, marker="o", markersize=6, markerfacecolor="#F8FAFC", markeredgecolor="#7C3AED", markeredgewidth=1.5)
ax.set_title("Monthly Total Revenue", fontweight="bold"); ax.set_ylabel("Revenue"); ax.grid(True, alpha=0.3)
for x, y in zip(monthly.index, monthly["Revenue"]):
    ax.annotate(f"Rs{y:,.0f}", (x,y), textcoords="offset points", xytext=(0,8), ha="center", fontsize=7, color="#CBD5E1")
ax = axes[1]
for cat, color in CAT_COLORS.items():
    if cat in cat_monthly.columns:
        ax.plot(cat_monthly.index, cat_monthly[cat], color=color, linewidth=2.2, marker="s", markersize=5, label=cat)
        ax.fill_between(cat_monthly.index, cat_monthly[cat], alpha=0.12, color=color)
ax.set_title("Monthly Revenue by Category", fontweight="bold"); ax.set_ylabel("Revenue"); ax.legend(); ax.grid(True, alpha=0.3)
ax = axes[2]
bar_cols2 = [PALETTE[i % len(PALETTE)] for i in range(len(monthly))]
bars = ax.bar(monthly.index, monthly["Transactions"], width=18, color=bar_cols2, alpha=0.85, edgecolor="#0F0F1A", linewidth=0.4)
ax.set_title("Monthly Transaction Count", fontweight="bold"); ax.set_ylabel("Transactions"); ax.set_xlabel("Month"); ax.grid(True, axis="y", alpha=0.3)
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3, str(int(bar.get_height())), ha="center", va="bottom", fontsize=8, color="#CBD5E1")
plt.tight_layout(); save(fig, "02_time_series_monthly.png")

quarterly = df.groupby("Quarter")["Total Amount"].sum()
quarterly.index = [str(q) for q in quarterly.index]
dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
dow_rev = df.groupby("DayOfWeek")["Total Amount"].sum().reindex(dow_order)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Quarterly Revenue & Day-of-Week Patterns", fontsize=15, fontweight="bold", color="#F8FAFC")
wedge_colors = ["#7C3AED","#EC4899","#06B6D4","#10B981"]
wedges, texts, autotexts = ax1.pie(quarterly, labels=quarterly.index, autopct="%1.1f%%", colors=wedge_colors[:len(quarterly)], startangle=140, wedgeprops={"edgecolor":"#0F0F1A","linewidth":1.5}, textprops={"color":"#E2E8F0"})
for at in autotexts: at.set_fontsize(9); at.set_color("#F8FAFC"); at.set_fontweight("bold")
ax1.set_title("Revenue Share by Quarter", fontweight="bold")
bar_cols3 = [PALETTE[i % len(PALETTE)] for i in range(len(dow_rev))]
bars = ax2.bar(dow_rev.index, dow_rev.values, color=bar_cols3, alpha=0.85, edgecolor="#0F0F1A", linewidth=0.4)
ax2.set_title("Revenue by Day of Week", fontweight="bold"); ax2.set_ylabel("Total Revenue"); ax2.set_xticklabels(dow_rev.index, rotation=30, ha="right"); ax2.grid(True, axis="y", alpha=0.3)
plt.tight_layout(); save(fig, "03_quarterly_dow.png")

print("SECTION 4: CUSTOMER & PRODUCT ANALYSIS")
cust = df.groupby("Customer ID").agg(Total_Spend=("Total Amount","sum"), Num_Transactions=("Transaction ID","count"), Avg_Order_Value=("Total Amount","mean"))
cat_kpi = df.groupby("Product Category").agg(Revenue=("Total Amount","sum"), Transactions=("Transaction ID","count"), Avg_Price=("Price per Unit","mean"), Avg_Quantity=("Quantity","mean")).sort_values("Revenue", ascending=False)
gender_cat = df.groupby(["Gender","Product Category"])["Total Amount"].sum().unstack()
age_rev = df.groupby("Age_Group", observed=True)["Total Amount"].sum()
age_txn = df.groupby("Age_Group", observed=True)["Transaction ID"].count()
gender_rev = df.groupby("Gender")["Total Amount"].sum()

cats = cat_kpi.index.tolist()
colors_cat = [CAT_COLORS.get(c,"#94A3B8") for c in cats]
fig = plt.figure(figsize=(16, 10))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)
fig.suptitle("Product Category Analysis", fontsize=16, fontweight="bold", color="#F8FAFC")
ax_a = fig.add_subplot(gs[0,0])
bars = ax_a.bar(cats, cat_kpi["Revenue"].values, color=colors_cat, edgecolor="#0F0F1A", linewidth=0.5)
ax_a.set_title("Total Revenue",fontweight="bold"); ax_a.set_ylabel("Revenue"); ax_a.grid(True,axis="y",alpha=0.3)
for b in bars: ax_a.text(b.get_x()+b.get_width()/2, b.get_height()+500, f"Rs{b.get_height():,.0f}", ha="center", fontsize=8, color="#CBD5E1")
ax_b = fig.add_subplot(gs[0,1])
bars = ax_b.bar(cats, cat_kpi["Transactions"].values, color=colors_cat, edgecolor="#0F0F1A", linewidth=0.5)
ax_b.set_title("Transaction Count",fontweight="bold"); ax_b.set_ylabel("Transactions"); ax_b.grid(True,axis="y",alpha=0.3)
for b in bars: ax_b.text(b.get_x()+b.get_width()/2, b.get_height()+1, str(int(b.get_height())), ha="center", fontsize=8, color="#CBD5E1")
ax_c = fig.add_subplot(gs[0,2])
bars = ax_c.bar(cats, cat_kpi["Avg_Price"].values, color=colors_cat, edgecolor="#0F0F1A", linewidth=0.5)
ax_c.set_title("Avg Price per Unit",fontweight="bold"); ax_c.set_ylabel("Price"); ax_c.grid(True,axis="y",alpha=0.3)
ax_d = fig.add_subplot(gs[1,:2])
x = np.arange(len(gender_cat.columns)); width = 0.32; genders = gender_cat.index.tolist()
g_colors = [GENDER_COLS.get(g,"#94A3B8") for g in genders]
for i,(gender,g_color) in enumerate(zip(genders,g_colors)):
    vals=[gender_cat.loc[gender,cat] if cat in gender_cat.columns else 0 for cat in gender_cat.columns]
    offset=(i-(len(genders)-1)/2)*width
    ax_d.bar(x+offset,vals,width,label=gender,color=g_color,edgecolor="#0F0F1A",linewidth=0.4,alpha=0.88)
ax_d.set_title("Revenue by Gender & Category",fontweight="bold"); ax_d.set_ylabel("Revenue"); ax_d.set_xticks(x); ax_d.set_xticklabels(gender_cat.columns); ax_d.legend(); ax_d.grid(True,axis="y",alpha=0.3)
ax_e = fig.add_subplot(gs[1,2])
wedges,texts,ats = ax_e.pie(cat_kpi["Revenue"],labels=cats,autopct="%1.1f%%",colors=colors_cat,startangle=90,wedgeprops={"edgecolor":"#0F0F1A","linewidth":1.2},textprops={"color":"#E2E8F0"})
for at in ats: at.set_fontsize(9); at.set_color("#F8FAFC"); at.set_fontweight("bold")
ax_e.set_title("Revenue Share",fontweight="bold")
save(fig, "04_product_category_analysis.png")

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle("Customer Demographics Analysis", fontsize=15, fontweight="bold", color="#F8FAFC")
bar_cols4 = PALETTE[:len(age_rev)]
ax = axes[0]
bars = ax.bar(age_rev.index.astype(str), age_rev.values, color=bar_cols4, edgecolor="#0F0F1A", linewidth=0.5)
ax.set_title("Revenue by Age Group",fontweight="bold"); ax.set_ylabel("Revenue"); ax.set_xlabel("Age Group"); ax.grid(True,axis="y",alpha=0.3)
for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+300, f"Rs{b.get_height():,.0f}", ha="center", fontsize=7.5, color="#CBD5E1")
ax = axes[1]
bars = ax.bar(age_txn.index.astype(str), age_txn.values, color=bar_cols4, edgecolor="#0F0F1A", linewidth=0.5)
ax.set_title("Transactions by Age Group",fontweight="bold"); ax.set_ylabel("Transactions"); ax.set_xlabel("Age Group"); ax.grid(True,axis="y",alpha=0.3)
for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, str(int(b.get_height())), ha="center", fontsize=8, color="#CBD5E1")
ax = axes[2]
wc = [GENDER_COLS.get(g,"#94A3B8") for g in gender_rev.index]
wedges,texts,ats = ax.pie(gender_rev,labels=gender_rev.index,autopct="%1.1f%%",colors=wc,startangle=90,wedgeprops={"edgecolor":"#0F0F1A","linewidth":1.5,"width":0.6},textprops={"color":"#E2E8F0"})
for at in ats: at.set_fontsize(10); at.set_color("#F8FAFC"); at.set_fontweight("bold")
ax.set_title("Revenue Split: Male vs Female",fontweight="bold")
plt.tight_layout(); save(fig, "05_customer_demographics.png")

age_cat_pivot = df.pivot_table(values="Total Amount", index="Age_Group", columns="Product Category", aggfunc="sum", observed=True)
fig, ax = plt.subplots(figsize=(10,6))
fig.suptitle("Revenue Heatmap: Age Group x Product Category", fontsize=14, fontweight="bold", color="#F8FAFC")
sns.heatmap(age_cat_pivot, annot=True, fmt=",.0f", cmap="RdPu", linewidths=0.5, linecolor="#0F0F1A", annot_kws={"size":10,"weight":"bold"}, cbar_kws={"label":"Revenue"}, ax=ax)
ax.set_xlabel("Product Category",fontweight="bold"); ax.set_ylabel("Age Group",fontweight="bold")
plt.tight_layout(); save(fig, "06_heatmap_age_category.png")

print("SECTION 5: ADDITIONAL VISUALIZATIONS")
price_bins = [0,30,50,100,300,500,float("inf")]
price_labels = ["<=30","31-50","51-100","101-300","301-500",">500"]
df["Price_Band"] = pd.cut(df["Price per Unit"], bins=price_bins, labels=price_labels)
pb_rev = df.groupby("Price_Band",observed=True)["Total Amount"].sum()
pb_txn = df.groupby("Price_Band",observed=True)["Transaction ID"].count()
fig, (ax1,ax2) = plt.subplots(1,2,figsize=(14,6))
fig.suptitle("Price-Band Analysis", fontsize=15, fontweight="bold", color="#F8FAFC")
bar_cols5 = PALETTE[:len(pb_rev)]
ax1.bar(pb_rev.index.astype(str),pb_rev.values,color=bar_cols5,edgecolor="#0F0F1A",linewidth=0.5); ax1.set_title("Revenue by Price Band",fontweight="bold"); ax1.set_ylabel("Revenue"); ax1.grid(True,axis="y",alpha=0.3)
ax2.bar(pb_txn.index.astype(str),pb_txn.values,color=bar_cols5,edgecolor="#0F0F1A",linewidth=0.5); ax2.set_title("Transactions by Price Band",fontweight="bold"); ax2.set_ylabel("Transactions"); ax2.grid(True,axis="y",alpha=0.3)
plt.tight_layout(); save(fig, "07_price_band_analysis.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Quantity & Spending Patterns", fontsize=15, fontweight="bold", color="#F8FAFC")
ax = axes[0]
for cat, color in CAT_COLORS.items():
    sub = df[df["Product Category"]==cat]
    ax.scatter(sub["Quantity"],sub["Total Amount"],color=color,alpha=0.5,s=25,label=cat)
m,b,r,p,se = stats.linregress(df["Quantity"],df["Total Amount"])
xs = np.linspace(df["Quantity"].min(),df["Quantity"].max(),100)
ax.plot(xs,m*xs+b,color="#FACC15",linewidth=2,linestyle="--",label=f"Trend (R2={r**2:.2f})")
ax.set_title("Quantity vs Total Amount",fontweight="bold"); ax.set_xlabel("Quantity"); ax.set_ylabel("Total Amount"); ax.legend(); ax.grid(True,alpha=0.2)
ax = axes[1]
order_data = [df[df["Product Category"]==cat]["Total Amount"].values for cat in CAT_COLORS]
bp = ax.boxplot(order_data,patch_artist=True,notch=False,medianprops={"color":"#FACC15","linewidth":2},whiskerprops={"color":"#94A3B8"},capprops={"color":"#94A3B8"},flierprops={"marker":"o","markersize":3,"alpha":0.5})
for patch,color in zip(bp["boxes"],CAT_COLORS.values()): patch.set_facecolor(color); patch.set_alpha(0.7)
ax.set_xticklabels(list(CAT_COLORS.keys())); ax.set_title("Order Value Distribution by Category",fontweight="bold"); ax.set_ylabel("Total Amount"); ax.grid(True,axis="y",alpha=0.3)
plt.tight_layout(); save(fig, "08_quantity_spending.png")

corr_cols = ["Age","Quantity","Price per Unit","Total Amount"]
corr = df[corr_cols].corr()
fig, ax = plt.subplots(figsize=(8,6))
fig.suptitle("Feature Correlation Heatmap", fontsize=14, fontweight="bold", color="#F8FAFC")
sns.heatmap(corr,annot=True,fmt=".3f",cmap="coolwarm",center=0,vmin=-1,vmax=1,linewidths=0.5,linecolor="#0F0F1A",annot_kws={"size":12,"weight":"bold"},square=True,ax=ax)
plt.tight_layout(); save(fig, "09_correlation_heatmap.png")

month_cat_pivot = df.pivot_table(values="Total Amount",index="Month_Name",columns="Product Category",aggfunc="sum")
month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
month_cat_pivot = month_cat_pivot.reindex([m for m in month_order if m in month_cat_pivot.index])
fig, ax = plt.subplots(figsize=(11,7))
fig.suptitle("Monthly x Category Revenue Heatmap", fontsize=14, fontweight="bold", color="#F8FAFC")
sns.heatmap(month_cat_pivot,annot=True,fmt=",.0f",cmap="YlOrRd",linewidths=0.5,linecolor="#0F0F1A",annot_kws={"size":9,"weight":"bold"},cbar_kws={"label":"Revenue"},ax=ax)
ax.set_xlabel("Product Category",fontweight="bold"); ax.set_ylabel("Month",fontweight="bold")
plt.tight_layout(); save(fig, "10_monthly_category_heatmap.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Customer Spending Behaviour", fontsize=15, fontweight="bold", color="#F8FAFC")
ax = axes[0]
ax.hist(cust["Total_Spend"],bins=30,color="#7C3AED",alpha=0.85,edgecolor="#0F0F1A",linewidth=0.4)
ax.axvline(cust["Total_Spend"].mean(),color="#FACC15",linewidth=2,linestyle="--",label=f"Mean Rs{cust['Total_Spend'].mean():,.0f}")
ax.set_title("Distribution of Customer Total Spend",fontweight="bold"); ax.set_xlabel("Total Spend"); ax.set_ylabel("No. of Customers"); ax.legend(); ax.grid(True,axis="y",alpha=0.3)
ax = axes[1]
ax.hist(cust["Num_Transactions"],bins=range(1,cust['Num_Transactions'].max()+2),color="#EC4899",alpha=0.85,edgecolor="#0F0F1A",linewidth=0.4,align="left")
ax.set_title("Transactions per Customer",fontweight="bold"); ax.set_xlabel("Number of Transactions"); ax.set_ylabel("No. of Customers"); ax.grid(True,axis="y",alpha=0.3)
plt.tight_layout(); save(fig, "11_customer_spending.png")

print("SECTION 6: RECOMMENDATIONS")
best_month = monthly['Revenue'].idxmax(); worst_month = monthly['Revenue'].idxmin()
top_cat = cat_kpi['Revenue'].idxmax(); top_age = age_rev.idxmax(); top_gender = gender_rev.idxmax(); top_pb = pb_rev.idxmax()
recs = f'''
RETAIL SALES EDA - ACTIONABLE RECOMMENDATIONS
==============================================
Total Revenue     : Rs{df['Total Amount'].sum():,.0f}
Avg Order Value   : Rs{df['Total Amount'].mean():,.2f}
Top Category      : {top_cat}
Peak Month        : {best_month.strftime('%B %Y')} (Rs{monthly.loc[best_month,'Revenue']:,.0f})
Slowest Month     : {worst_month.strftime('%B %Y')} (Rs{monthly.loc[worst_month,'Revenue']:,.0f})
Top Age Group     : {top_age}
Top Gender        : {top_gender}
Best Price Band   : {top_pb}

RECOMMENDATIONS:
1. PEAK SEASON: Boost inventory & loyalty campaigns 2 months before {best_month.strftime('%B')}.
2. SLOW MONTHS: Run flash sales & bundles in {worst_month.strftime('%B')} to uplift revenue.
3. CATEGORY: Expand {top_cat} product lines; cross-sell with other categories.
4. AGE TARGETING: Focus personalized campaigns on {top_age} age group.
5. GENDER MARKETING: Tailor creatives for {top_gender} shoppers; A/B test landing pages.
6. PRICING: Introduce more products in the {top_pb} price band.
7. RETENTION: Launch loyalty card + re-engagement emails 30 days post-purchase.
8. UPSELL: Buy-3-Get-1-Free promotions to raise avg quantity per order.
9. INVENTORY: Align restocking cycles with monthly demand peaks.
10. DATA ENRICHMENT: Add geography, returns data, and CLV tracking.
'''
print(recs)
with open(os.path.join(OUTPUT_DIR,"recommendations.txt"),"w",encoding="utf-8") as f: f.write(recs)

print("EDA COMPLETE - all outputs saved to:", OUTPUT_DIR)
