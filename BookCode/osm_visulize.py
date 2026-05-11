from pathlib import Path

import contextily as cx
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd


# 中文字体
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Dataset" / "NYC_Citybike" / "2015"
OUTPUT_DIR = BASE_DIR / "output"
CACHE_DIR = BASE_DIR / "cache"

OUTPUT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)
cx.set_cache_dir(str(CACHE_DIR))

# 只看曼哈顿核心区，避免异常坐标把地图拉飞
BOUNDS = {
    "min_lon": -74.03,
    "max_lon": -73.95,
    "min_lat": 40.68,
    "max_lat": 40.82,
}

START_COLS = [
    "start station id",
    "start station name",
    "start station latitude",
    "start station longitude",
]
END_COLS = [
    "end station id",
    "end station name",
    "end station latitude",
    "end station longitude",
]
USECOLS = START_COLS + END_COLS


def filter_bounds(df, lon_col, lat_col):
    return df[
        (df[lon_col] > BOUNDS["min_lon"])
        & (df[lon_col] < BOUNDS["max_lon"])
        & (df[lat_col] > BOUNDS["min_lat"])
        & (df[lat_col] < BOUNDS["max_lat"])
    ]


def station_counts_from_chunk(chunk, prefix, month):
    id_col = f"{prefix} station id"
    name_col = f"{prefix} station name"
    lat_col = f"{prefix} station latitude"
    lon_col = f"{prefix} station longitude"

    chunk = chunk.dropna(subset=[id_col, lat_col, lon_col])
    chunk = filter_bounds(chunk, lon_col, lat_col)
    if chunk.empty:
        return pd.DataFrame()

    grouped = (
        chunk.groupby([id_col, name_col, lat_col, lon_col], dropna=False)
        .size()
        .reset_index(name=f"{prefix}_count")
    )
    grouped.columns = ["station_id", "station_name", "lat", "lon", f"{prefix}_count"]
    grouped["month"] = month
    return grouped


def read_year_station_counts():
    start_parts = []
    end_parts = []
    csv_files = sorted(DATA_DIR.glob("2015??-citibike-tripdata.csv"))
    if not csv_files:
        raise FileNotFoundError(f"没有找到数据文件：{DATA_DIR / '2015??-citibike-tripdata.csv'}")

    for csv_file in csv_files:
        month = int(csv_file.stem[4:6])
        print(f"正在读取 {csv_file.name} ...")
        for chunk in pd.read_csv(csv_file, usecols=USECOLS, chunksize=200_000):
            start_parts.append(station_counts_from_chunk(chunk, "start", month))
            end_parts.append(station_counts_from_chunk(chunk, "end", month))

    starts = pd.concat(start_parts, ignore_index=True)
    ends = pd.concat(end_parts, ignore_index=True)

    starts = (
        starts.groupby(["month", "station_id", "station_name", "lat", "lon"], as_index=False)
        ["start_count"]
        .sum()
    )
    ends = (
        ends.groupby(["month", "station_id", "station_name", "lat", "lon"], as_index=False)
        ["end_count"]
        .sum()
    )
    return starts, ends


def to_web_mercator(df):
    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )
    return gdf.to_crs(epsg=3857)


def add_basemap(ax):
    cx.add_basemap(ax, source=cx.providers.OpenStreetMap.Mapnik, crs="EPSG:3857")
    ax.set_axis_off()


def plot_station_volume(df, count_col, title, output_name, cmap="inferno"):
    gdf = to_web_mercator(df)
    fig, ax = plt.subplots(figsize=(10, 10))
    sizes = 8 + (gdf[count_col] ** 0.5) * 1.6
    gdf.plot(
        ax=ax,
        column=count_col,
        cmap=cmap,
        markersize=sizes,
        alpha=0.75,
        legend=True,
        legend_kwds={"label": "骑行次数"},
    )
    add_basemap(ax)
    ax.set_title(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / output_name, dpi=300)
    plt.show()


def plot_start_end_compare(starts_year, ends_year):
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    for ax, df, count_col, title, cmap in [
        (axes[0], starts_year, "start_count", "2015 全年起点热点", "Reds"),
        (axes[1], ends_year, "end_count", "2015 全年终点热点", "Blues"),
    ]:
        gdf = to_web_mercator(df)
        sizes = 8 + (gdf[count_col] ** 0.5) * 1.5
        gdf.plot(ax=ax, column=count_col, cmap=cmap, markersize=sizes, alpha=0.72, legend=True)
        add_basemap(ax)
        ax.set_title(title, fontsize=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "2015_start_end_compare.png", dpi=300)
    plt.show()


def plot_net_flow(starts_year, ends_year):
    merged = pd.merge(
        starts_year,
        ends_year[["station_id", "end_count"]],
        on="station_id",
        how="outer",
    )
    merged["start_count"] = merged["start_count"].fillna(0)
    merged["end_count"] = merged["end_count"].fillna(0)
    merged["net_start_minus_end"] = merged["start_count"] - merged["end_count"]
    merged = merged.dropna(subset=["lon", "lat"])

    gdf = to_web_mercator(merged)
    max_abs = gdf["net_start_minus_end"].abs().max()

    fig, ax = plt.subplots(figsize=(10, 10))
    gdf.plot(
        ax=ax,
        column="net_start_minus_end",
        cmap="coolwarm",
        vmin=-max_abs,
        vmax=max_abs,
        markersize=10 + (gdf["net_start_minus_end"].abs() ** 0.5) * 1.8,
        alpha=0.78,
        legend=True,
        legend_kwds={"label": "起点次数 - 终点次数"},
    )
    add_basemap(ax)
    ax.set_title("2015 全年站点净流向：红色偏起点，蓝色偏终点", fontsize=15)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "2015_net_start_minus_end.png", dpi=300)
    plt.show()


def plot_monthly_start_small_multiples(starts):
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    max_count = starts["start_count"].max()
    for month, ax in zip(range(1, 13), axes.ravel()):
        monthly = starts[starts["month"] == month]
        gdf = to_web_mercator(monthly)
        gdf.plot(
            ax=ax,
            column="start_count",
            cmap="Reds",
            vmin=0,
            vmax=max_count,
            markersize=3 + (gdf["start_count"] ** 0.5) * 0.9,
            alpha=0.72,
        )
        add_basemap(ax)
        ax.set_title(f"2015-{month:02d} 起点", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "2015_monthly_start_hotspots.png", dpi=300)
    plt.show()


def main():
    starts, ends = read_year_station_counts()

    starts_year = (
        starts.groupby(["station_id", "station_name", "lat", "lon"], as_index=False)
        ["start_count"]
        .sum()
    )
    ends_year = (
        ends.groupby(["station_id", "station_name", "lat", "lon"], as_index=False)
        ["end_count"]
        .sum()
    )

    starts_year.to_csv(OUTPUT_DIR / "2015_start_station_counts.csv", index=False, encoding="utf-8-sig")
    ends_year.to_csv(OUTPUT_DIR / "2015_end_station_counts.csv", index=False, encoding="utf-8-sig")

    plot_station_volume(starts_year, "start_count", "2015 全年 CitiBike 起点热点", "2015_start_hotspots.png")
    plot_station_volume(ends_year, "end_count", "2015 全年 CitiBike 终点热点", "2015_end_hotspots.png", cmap="viridis")
    plot_start_end_compare(starts_year, ends_year)
    plot_net_flow(starts_year, ends_year)
    plot_monthly_start_small_multiples(starts)

    print(f"完成，图片和聚合 CSV 已保存到：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
