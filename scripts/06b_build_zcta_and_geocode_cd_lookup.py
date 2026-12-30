"""Build complete ZCTA-to-CD (112th-119th) and geocoded-address-to-CD (112th-119th) lookup tables
using DuckDB spatial point-in-polygon against official Census TIGER/Line CD shapefiles.

Outputs:
  - ../outputs/zcta_cd_112_119.parquet (zcta, congress, cd)
  - ../outputs/rcpt_geocode_cd_112_119.parquet (rcpt_addr1, rcpt_city, rcpt_state, rcpt_zip5, congress, cd)

Usage: python scripts/06b_build_zcta_and_geocode_cd_lookup.py
"""
import zipfile
from pathlib import Path
import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
REF = HERE / "data" / "reference"
OUT = HERE / "outputs"

STATES50 = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())
AT_LARGE_ALWAYS = {"AK", "DE", "ND", "SD", "VT", "WY"}
FIPS_TO_ST = {"01":"AL","02":"AK","04":"AZ","05":"AR","06":"CA","08":"CO","09":"CT","10":"DE","11":"DC","12":"FL","13":"GA","15":"HI","16":"ID","17":"IL","18":"IN","19":"IA","20":"KS","21":"KY","22":"LA","23":"ME","24":"MD","25":"MA","26":"MI","27":"MN","28":"MS","29":"MO","30":"MT","31":"NE","32":"NV","33":"NH","34":"NJ","35":"NM","36":"NY","37":"NC","38":"ND","39":"OH","40":"OK","41":"OR","42":"PA","44":"RI","45":"SC","46":"SD","47":"TN","48":"TX","49":"UT","50":"VT","51":"VA","53":"WA","54":"WV","55":"WI","56":"WY"}

def norm_cd(st, num, cong):
    if st not in STATES50: return None
    if st in AT_LARGE_ALWAYS or (st == "MT" and cong <= 117): return f"{st}-00"
    try: d = int(str(num))
    except: return None
    if d == 0: return f"{st}-00"
    if d >= 98: return None
    return f"{st}-{d:02d}"

def load_zcta_gaz():
    with zipfile.ZipFile(REF / "2024_Gaz_zcta_national.zip") as z:
        name = [n for n in z.namelist() if n.endswith(".txt")][0]
        with z.open(name) as f:
            df = pd.read_csv(f, sep="\t", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    out = pd.DataFrame({
        "zcta": df["GEOID"].str.strip().str.zfill(5),
        "lat": pd.to_numeric(df["INTPTLAT"], errors="coerce"),
        "lon": pd.to_numeric(df["INTPTLONG"], errors="coerce"),
    }).dropna()
    return out

def main():
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")

    zcta = load_zcta_gaz()
    con.register("zcta_pts", zcta)
    con.execute("CREATE TABLE zpts AS SELECT zcta, ST_Point(lon, lat) AS pt FROM zcta_pts")

    # Map ZCTA centroids to 112..117 (118 and 119 already have official Census area-weighted relationship files!)
    z_rows = []
    # Official area-weighted 118 & 119
    z118_119 = pd.read_parquet(OUT / "zcta_cd_primary_118_119.parquet")[["zcta", "congress", "cd"]]
    z_rows.append(z118_119)

    for map_name, shp_dir, stcol, geocol, congs in [
        ("111", REF / "shp_cd111", "STATEFP10", "GEOID10", [112]),
        ("113", REF / "shp_cd113", "STATEFP", "GEOID", [113]),
        ("114", REF / "shp_cd114", "STATEFP", "GEOID", [114]),
        ("115", REF / "shp_cd115", "STATEFP", "GEOID", [115]),
        ("116", REF / "shp_cd116", "STATEFP", "GEOID", [116, 117]),
    ]:
        shp = list(shp_dir.glob("*.shp"))[0]
        df = con.execute(f"""
            SELECT z.zcta, d.{stcol} AS stfp, d.{geocol} AS cd_geoid
            FROM zpts z
            JOIN ST_Read('{shp}') d ON ST_Within(z.pt, d.geom)
        """).df()
        df["st"] = df["stfp"].map(FIPS_TO_ST)
        for cg in congs:
            tmp = df.copy()
            tmp["cd"] = [norm_cd(s, g[2:], cg) for s, g in zip(tmp["st"], tmp["cd_geoid"])]
            tmp = tmp[tmp["cd"].notna()].drop_duplicates("zcta")[["zcta", "cd"]].copy()
            tmp["congress"] = cg
            z_rows.append(tmp[["zcta", "congress", "cd"]])
        print(f"ZCTA spatial join map {map_name} -> {congs}: {len(df)} ZCTAs", flush=True)

    zall = pd.concat(z_rows, ignore_index=True).drop_duplicates(["zcta", "congress"])
    zall.to_parquet(OUT / "zcta_cd_112_119.parquet", index=False)
    print("Saved zcta_cd_112_119:", zall.shape, zall.groupby("congress").size().to_dict())

    # Now map cached recipient geocodes (4,797 exact addresses) to 112..119!
    gc = pd.read_csv(HERE / "data/recipient_geocodes.csv", dtype=str)
    gc["lon"] = pd.to_numeric(gc["lon"], errors="coerce")
    gc["lat"] = pd.to_numeric(gc["lat"], errors="coerce")
    gc_ok = gc[(gc["match"] == "Match") & gc["lon"].notna() & gc["lat"].notna()].copy().reset_index(drop=True)
    gc_ok["gid"] = range(len(gc_ok))
    con.register("gpts_df", gc_ok[["gid", "lon", "lat"]])
    con.execute("CREATE TABLE gpts AS SELECT gid, ST_Point(lon, lat) AS pt FROM gpts_df")

    g_rows = []
    # 112..117 via national shapefiles
    for map_name, shp_dir, stcol, geocol, congs in [
        ("111", REF / "shp_cd111", "STATEFP10", "GEOID10", [112]),
        ("113", REF / "shp_cd113", "STATEFP", "GEOID", [113]),
        ("114", REF / "shp_cd114", "STATEFP", "GEOID", [114]),
        ("115", REF / "shp_cd115", "STATEFP", "GEOID", [115]),
        ("116", REF / "shp_cd116", "STATEFP", "GEOID", [116, 117]),
    ]:
        shp = list(shp_dir.glob("*.shp"))[0]
        df = con.execute(f"""
            SELECT g.gid, d.{stcol} AS stfp, d.{geocol} AS cd_geoid
            FROM gpts g
            JOIN ST_Read('{shp}') d ON ST_Within(g.pt, d.geom)
        """).df()
        df["st"] = df["stfp"].map(FIPS_TO_ST)
        for cg in congs:
            tmp = df.copy()
            tmp["cd"] = [norm_cd(s, g[2:], cg) for s, g in zip(tmp["st"], tmp["cd_geoid"])]
            tmp = tmp[tmp["cd"].notna()].drop_duplicates("gid")[["gid", "cd"]].copy()
            tmp["congress"] = cg
            g_rows.append(tmp)
    # 118 and 119: state-level zips already in data/reference/ (tl_2022_*_cd118.zip & tl_2024_*_cd119.zip)
    for cong, pat, stcol, geocol in [(118, "tl_2022_*_cd118.zip", "STATEFP20", "GEOID20"),
                                     (119, "tl_2024_*_cd119.zip", "STATEFP", "GEOID")]:
        d_out = REF / f"shp_cd{cong}_states"
        d_out.mkdir(exist_ok=True)
        for zp in sorted(REF.glob(pat)):
            stem = zp.stem
            sub = d_out / stem
            if not sub.exists():
                sub.mkdir(exist_ok=True)
                with zipfile.ZipFile(zp) as z:
                    z.extractall(sub)
        shps = sorted(d_out.glob("*/*.shp"))
        sub_dfs = []
        for shp in shps:
            df = con.execute(f"""
                SELECT g.gid, d.{stcol} AS stfp, d.{geocol} AS cd_geoid
                FROM gpts g
                JOIN ST_Read('{shp}') d ON ST_Within(g.pt, d.geom)
            """).df()
            if len(df):
                sub_dfs.append(df)
        df = pd.concat(sub_dfs, ignore_index=True)
        df["st"] = df["stfp"].map(FIPS_TO_ST)
        df["cd"] = [norm_cd(s, g[2:], cong) for s, g in zip(df["st"], df["cd_geoid"])]
        df = df[df["cd"].notna()].drop_duplicates("gid")[["gid", "cd"]].copy()
        df["congress"] = cong
        g_rows.append(df)
        print(f"Geocode spatial join map {cong}: {len(df)} addresses", flush=True)

    gall = pd.concat(g_rows, ignore_index=True).merge(
        gc_ok[["gid", "rcpt_addr1", "rcpt_city", "rcpt_state", "rcpt_zip5"]], on="gid", how="left"
    ).drop(columns=["gid"])
    gall.to_parquet(OUT / "rcpt_geocode_cd_112_119.parquet", index=False)
    print("Saved rcpt_geocode_cd_112_119:", gall.shape)

if __name__ == "__main__":
    main()
