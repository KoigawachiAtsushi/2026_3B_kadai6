"""
顧客データ.csv (列: 姓,名,性別,都道府県,電話番号,生年月日,カード番号,カード期限,先月利用額)
を都道府県ごとに集計し、日本の白地図にヒートマップ（コロプレス図）として描画する。
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from japanmap import pref_names, picture
from matplotlib.colors import LinearSegmentedColormap

# 日本語表示用フォント（Windows標準搭載のフォントを使用）
plt.rcParams["font.family"] = "Yu Gothic"

CSV_PATH = "顧客リスト.csv"  # 実際のファイル名に合わせて変更してください

# sequential（連続量）配色: 青の単色ランプ、薄い→濃い
SEQUENTIAL_BLUE = [
    "#cde2fb", "#9ec5f4", "#6da7ec",
    "#3987e5", "#256abf", "#184f95", "#0d366b",
]


# 性別など識別（カテゴリカル）用の固定順配色
CATEGORICAL = ["#2a78d6", "#1baf7a", "#eda100", "#4a3aa7"]
ACCENT_RED = "#e34948"


def load_pref_series(df: pd.DataFrame, metric: str = "count") -> pd.Series:
    """都道府県ごとの集計値を、47都道府県すべてを含むSeriesとして返す。

    metric="count" : 都道府県ごとの顧客数
    metric="mean"  : 都道府県ごとの先月利用額の平均（人数で正規化した値）
    """
    if metric == "count":
        s = df["都道府県"].value_counts()
    elif metric == "mean":
        s = df.groupby("都道府県")["先月利用額"].mean()
    else:
        raise ValueError(f"unknown metric: {metric}")

    # pref_names[0] はプレースホルダーなので pref_names[1:] が実際の47都道府県名
    all_prefs = pref_names[1:]
    return s.reindex(all_prefs, fill_value=0)


def draw_heatmap(series: pd.Series, title: str, out_path: str, vmin: float = 0) -> None:
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_BLUE)
    norm = plt.Normalize(vmin=vmin, vmax=series.max())

    # 値 -> 色(hex) に変換して picture() に渡す
    to_hex = lambda v: "#" + bytes(cmap(norm(v), bytes=True)[:3]).hex()
    pref_colors = series.apply(to_hex).to_dict()
    pic = picture(pref_colors)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(pic)
    ax.axis("off")
    ax.set_title(title, fontsize=14)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.7)
    cbar.set_label(title)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"saved: {out_path}")


# ---------------------------------------------------------------------------
# 追加の集計・調査
# ---------------------------------------------------------------------------


def analyze_names(df: pd.DataFrame) -> None:
    """1. 姓・名それぞれの最頻値と、同姓同名の有無を調べる。"""
    print("\n===== 1. 姓・名の最頻値 / 同姓同名 =====")

    sei_counts = df["姓"].value_counts()
    top_sei = sei_counts[sei_counts == sei_counts.max()]
    print(f"最も多い姓（{top_sei.iloc[0]}件）: {'、'.join(top_sei.index)}")

    mei_counts = df["名"].value_counts()
    top_mei = mei_counts[mei_counts == mei_counts.max()]
    print(f"最も多い名（{top_mei.iloc[0]}件）: {'、'.join(top_mei.index)}")

    fullname = df["姓"] + df["名"]
    dup_mask = fullname.duplicated(keep=False)
    if not dup_mask.any():
        print("同姓同名: なし")
        return

    groups = df[dup_mask].groupby(fullname[dup_mask])
    n_groups = groups.ngroups
    n_people = int(dup_mask.sum())
    print(f"同姓同名: {n_groups}組（該当 {n_people}人）")
    print(f"  ※ 姓が{df['姓'].nunique()}種類・名が{df['名'].nunique()}種類しかないため、"
          f"{len(df)}人中ほとんどが同姓同名になっています。上位10組のみ表示、"
          f"全件は duplicate_names.csv に出力します。")

    sizes = groups.size().sort_values(ascending=False)
    for name, size in sizes.head(10).items():
        prefs = "、".join(groups.get_group(name)["都道府県"])
        print(f"  {name}（{size}人）: {prefs}")

    out = (
        df[dup_mask]
        .assign(氏名=fullname[dup_mask])
        .sort_values("氏名")[["氏名", "姓", "名", "都道府県", "電話番号"]]
    )
    out.to_csv("duplicate_names.csv", index=False, encoding="utf-8-sig")
    print("saved: duplicate_names.csv")


def analyze_gender(df: pd.DataFrame, out_path: str = "gender_ratio.png") -> None:
    """2. 性別の比率を表示し、横積み上げ棒グラフにする。"""
    print("\n===== 2. 性別の比率 =====")
    counts = df["性別"].value_counts()
    ratio = (counts / counts.sum() * 100).round(1)
    for label, cnt in counts.items():
        print(f"  {label}: {cnt}人 ({ratio[label]}%)")

    fig, ax = plt.subplots(figsize=(7, 1.8))
    left = 0.0
    for i, (label, cnt) in enumerate(counts.items()):
        width = cnt / counts.sum()
        color = CATEGORICAL[i % len(CATEGORICAL)]
        ax.barh(0, width, left=left, height=0.5, color=color,
                label=f"{label}（{ratio[label]}%）")
        ax.text(left + width / 2, 0, f"{label}\n{ratio[label]}%", ha="center",
                va="center", color="white", fontsize=10)
        left += width
    ax.set_xlim(0, 1)
    ax.axis("off")
    ax.set_title("性別の比率")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15),
              ncol=len(counts), frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"saved: {out_path}")


def analyze_prefecture_share(df: pd.DataFrame, out_path: str = "pref_ranking.png") -> None:
    """3. 都道府県ごとの人数と全体に対する割合。"""
    print("\n===== 3. 都道府県別 人数・全体比率 =====")
    counts = load_pref_series(df, metric="count").sort_values(ascending=False)
    share = (counts / len(df) * 100).round(2)
    table = pd.DataFrame({"人数": counts, "割合(%)": share})
    print(table.to_string())

    fig, ax = plt.subplots(figsize=(7, 10))
    order = counts.sort_values(ascending=True)  # 横棒は下から積むので昇順
    ax.barh(order.index, order.values, height=0.6, color=SEQUENTIAL_BLUE[3])
    ax.set_xlabel("人数")
    ax.set_title("都道府県別 顧客数")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"saved: {out_path}")


def find_duplicates(df: pd.DataFrame, column: str, label: str) -> None:
    """4./5. 指定した列（電話番号・カード番号）の重複を調べる。"""
    print(f"\n===== {label} =====")
    dup_mask = df[column].duplicated(keep=False)
    if not dup_mask.any():
        print("重複なし")
        return

    for value, g in df[dup_mask].groupby(column):
        people = "、".join(
            f"{row['姓']}{row['名']}（{row['都道府県']}）" for _, row in g.iterrows()
        )
        print(f"  {value}: {people}")


def find_suspicious_phones(df: pd.DataFrame) -> None:
    """6. 090-1111-1111 のようなあからさまに不自然な電話番号を検出する。"""
    print("\n===== 6. 特徴のある(あからさまに不自然な)電話番号 =====")

    def is_sequential(block: str) -> bool:
        nums = [int(ch) for ch in block]
        asc = all(nums[i] + 1 == nums[i + 1] for i in range(len(nums) - 1))
        desc = all(nums[i] - 1 == nums[i + 1] for i in range(len(nums) - 1))
        return asc or desc

    def is_suspicious(phone: str) -> bool:
        digits = phone.replace("-", "")
        if len(set(digits)) == 1:            # 例: 000-0000-0000
            return True
        parts = phone.split("-")
        if len(parts) != 3:
            return False
        _, b, c = parts
        if b == c:                           # 例: 090-1234-1234
            return True
        if len(set(b)) == 1 or len(set(c)) == 1:  # 例: 090-1111-2222
            return True
        if is_sequential(b) or is_sequential(c):  # 例: 090-1234-5678
            return True
        return False

    hits = df[df["電話番号"].apply(is_suspicious)]
    if hits.empty:
        print("該当なし")
        return

    for _, row in hits.iterrows():
        print(f"  {row['電話番号']}: {row['姓']}{row['名']}（{row['都道府県']}）")


def analyze_amount(df: pd.DataFrame) -> None:
    """7. 先月利用額の統計量とグラフ。"""
    print("\n===== 7. 先月利用額の統計 =====")
    s = df["先月利用額"]
    stats = {
        "件数": s.count(),
        "平均値": s.mean(),
        "中央値": s.median(),
        "分散": s.var(),
        "標準偏差": s.std(),
        "最小値": s.min(),
        "最大値": s.max(),
        "第1四分位数(25%)": s.quantile(0.25),
        "第3四分位数(75%)": s.quantile(0.75),
        "四分位範囲(IQR)": s.quantile(0.75) - s.quantile(0.25),
        "歪度(skewness)": s.skew(),
        "尖度(kurtosis)": s.kurt(),
        "最頻値(mode)": s.mode().iloc[0],
    }
    for k, v in stats.items():
        print(f"  {k}: {v:,.2f}" if isinstance(v, float) else f"  {k}: {v:,}")

    # ヒストグラム（分布）
    # 歪度9超・尖度180超の強い右裾分布のため、線形軸だと外れ値でほぼ全体が
    # つぶれてしまう。桁をまたぐ分布を素直に見せるためx軸を対数にする。
    bins = np.logspace(np.log10(s[s > 0].min()), np.log10(s.max()), 40)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s, bins=bins, color=SEQUENTIAL_BLUE[3], edgecolor="white", linewidth=0.5)
    ax.axvline(s.mean(), color=SEQUENTIAL_BLUE[-1], linewidth=2,
               label=f"平均値: {s.mean():,.0f}")
    ax.axvline(s.median(), color=ACCENT_RED, linewidth=2,
               label=f"中央値: {s.median():,.0f}")
    ax.set_xscale("log")
    ax.set_title("先月利用額の分布（対数軸）")
    ax.set_xlabel("先月利用額（log）")
    ax.set_ylabel("人数")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("amount_hist.png", dpi=150)
    print("saved: amount_hist.png")

    # 箱ひげ図（四分位・外れ値）: 同じ理由でy軸を対数にする
    fig, ax = plt.subplots(figsize=(4, 5))
    ax.boxplot(
        s.dropna(), orientation="vertical", widths=0.4, patch_artist=True,
        boxprops=dict(facecolor=SEQUENTIAL_BLUE[3], color=SEQUENTIAL_BLUE[-1]),
        medianprops=dict(color=ACCENT_RED, linewidth=2),
        whiskerprops=dict(color=SEQUENTIAL_BLUE[-1]),
        capprops=dict(color=SEQUENTIAL_BLUE[-1]),
        flierprops=dict(markerfacecolor=SEQUENTIAL_BLUE[-1], markeredgecolor="none",
                        markersize=4, alpha=0.5),
    )
    ax.set_yscale("log")
    ax.set_title("先月利用額の箱ひげ図（対数軸）")
    ax.set_ylabel("先月利用額（log）")
    ax.set_xticks([])
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("amount_boxplot.png", dpi=150)
    print("saved: amount_boxplot.png")


if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH, encoding="utf-8")

    counts = load_pref_series(df, metric="count")
    draw_heatmap(counts, "都道府県別 顧客数", "heatmap_count.png")

    means = load_pref_series(df, metric="mean")
    # 平均額は0付近には来ないので、下限を実際の最小値にして県ごとの差を見えるようにする
    draw_heatmap(means, "都道府県別 先月利用額平均", "heatmap_mean.png", vmin=means.min())

    analyze_names(df)
    analyze_gender(df)
    analyze_prefecture_share(df)
    find_duplicates(df, "電話番号", "4. 電話番号の重複")
    find_duplicates(df, "カード番号", "5. カード番号の重複")
    find_suspicious_phones(df)
    analyze_amount(df)

    plt.show()
