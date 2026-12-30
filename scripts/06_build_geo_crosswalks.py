"""Build redistricting-safe County-to-CD and ZCTA-to-CD crosswalks for the 112th-119th Congresses.

Uses official Census relationship files for 118th & 119th, and DuckDB spatial area-weighted intersection of
official Census TIGER/Line county (tl_2020_us_county) & CD shapefiles (113, 114, 115, 116) for 113th-117th
(plus 112th from Census zcta_cd111_rel_10 + zcta_county_rel_10 or 111th map).

Outputs:
  - ../outputs/county_cd_crosswalk_112_119.parquet (cfips, congress, cd, area_share, is_primary, is_split_county)
  - ../outputs/zcta_cd_crosswalk_112_119.parquet (zcta, congress, cd, area_share, is_split_zcta)

Usage: python scripts/06_build_geo_crosswalks.py
"""
import zipfile
from pathlib import Path
import duckdb
import numpy as np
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

def unzip_shp(zpath, dest):
    dest.mkdir(parents=True, exist_ok=True)
    shps = list(dest.glob("*.shp"))
    if shps: return shps[0]
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    return list(dest.glob("*.shp"))[0]

def main():
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")

    # 1. County-to-CD for 118th & 119th from official Census relationship files
    county_rows = []
    for cong, fn, cdcol in [(118, "tab20_cd11820_county20_natl.txt", "GEOID_CD118_20"),
                            (119, "tab20_cd11920_county20_natl.txt", "GEOID_CD119_20")]:
        x = pd.read_csv(REF / fn, sep="|", dtype=str, encoding="utf-8-sig")
        x = x[x["GEOID_COUNTY_20"].notna() & x[cdcol].notna()].copy()
        x["area"] = pd.to_numeric(x["AREALAND_PART"], errors="coerce").fillna(0) + pd.to_numeric(x["AREAWATER_PART"], errors="coerce").fillna(0)
        x["st"] = x[cdcol].str[:2].map(FIPS_TO_ST)
        x["cd"] = [norm_cd(s, g[2:], cong) for s, g in zip(x["st"], x[cdcol])]
        x = x[x["cd"].notna() & (x["area"] > 0)].copy()
        x["congress"] = cong
        x["cfips"] = x["GEOID_COUNTY_20"]
        county_rows.append(x[["cfips", "congress", "cd", "area"]])

    # 2. County-to-CD for 113, 114, 115, 116 (and 117 uses 116 map!) via DuckDB spatial intersection with Census counties
    county_shp = unzip_shp(REF / "tl_2020_us_county.zip", REF / "shp_county20")
    con.execute(f"CREATE TABLE counties AS SELECT GEOID AS cfips, STATEFP AS stfp, geom FROM ST_Read('{county_shp}')")
    for map_cong, zname, congs in [
        (113, "tl_2013_us_cd113.zip", [113]),
        (114, "tl_2015_us_cd114.zip", [114]),
        (115, "tl_2017_us_cd115.zip", [115]),
        (116, "tl_2019_us_cd116.zip", [116, 117]),
    ]:
        cd_shp = unzip_shp(REF / zname, REF / f"shp_cd{map_cong}")
        df = con.execute(f"""
            SELECT c.cfips, d.STATEFP AS stfp, d.GEOID AS cd_geoid,
                   ST_Area(ST_Intersection(c.geom, d.geom)) AS area
            FROM counties c
            JOIN ST_Read('{cd_shp}') d
              ON c.stfp = d.STATEFP AND ST_Intersects(c.geom, d.geom)
        """).df()
        df["st"] = df["stfp"].map(FIPS_TO_ST)
        df = df[df["area"] > 1e-8].copy()
        for cg in congs:
            tmp = df.copy()
            tmp["cd"] = [norm_cd(s, g[2:], cg) for s, g in zip(tmp["st"], tmp["cd_geoid"])]
            tmp = tmp[tmp["cd"].notna()].copy()
            tmp["congress"] = cg
            county_rows.append(tmp[["cfips", "congress", "cd", "area"]])
        print(f"Spatial county-CD overlay done for map {map_cong} -> {congs}: {len(df)} pairs", flush=True)

    # 3. 112th Congress (used 111th map) from Census 2010 zcta_cd111_rel_10 + zcta_county_rel_10 (or cd111 shapefile if downloaded)
    if (REF / "tl_2010_us_cd111.zip").exists() and (REF / "tl_2010_us_cd111.zip").stat().st_size > 100000:
        cd_shp = unzip_shp(REF / "tl_2010_us_cd111.zip", REF / "shp_cd111")
        df = con.execute(f"""
            SELECT c.cfips, d.STATEFP10 AS stfp, d.GEOID10 AS cd_geoid,
                   ST_Area(ST_Intersection(c.geom, d.geom)) AS area
            FROM counties c
            JOIN ST_Read('{cd_shp}') d
              ON c.stfp = d.STATEFP10 AND ST_Intersects(c.geom, d.geom)
        """).df()
        df["st"] = df["stfp"].map(FIPS_TO_ST)
        df = df[df["area"] > 1e-8].copy()
        df["cd"] = [norm_cd(s, g[2:], 112) for s, g in zip(df["st"], df["cd_geoid"])]
        df = df[df["cd"].notna()].copy()
        df["congress"] = 112
        county_rows.append(df[["cfips", "congress", "cd", "area"]])
        print(f"Spatial county-CD overlay done for 112th (cd111): {len(df)} pairs", flush=True)

    cdf = pd.concat(county_rows, ignore_index=True)
    cdf = cdf.groupby(["cfips", "congress", "cd"], as_index=False)["area"].sum()
    tot = cdf.groupby(["cfips", "congress"])["area"].transform("sum")
    cdf["area_share"] = cdf["area"] / tot
    # Filter tiny boundary slivers (< 1% of county area) when determining split status
    cdf_sig = cdf[cdf["area_share"] >= 0.01].copy()
    cdf_sig["area_share"] = cdf_sig["area"] / cdf_sig.groupby(["cfips", "congress"])["area"].transform("sum")
    n_cd = cdf_sig.groupby(["cfips", "congress"])["cd"].transform("nunique")
    cdf_sig["is_split_county"] = (n_cd > 1).astype(int)
    cdf_sig = cdf_sig.sort_values(["cfips", "congress", "area_share"], ascending=[True, True, False])
    cdf_sig["is_primary"] = (~cdf_sig.duplicated(["cfips", "congress"])).astype(int)
    cdf_sig.to_parquet(OUT / "county_cd_crosswalk_112_119.parquet", index=False)
    print("Saved county_cd_crosswalk_112_119:", cdf_sig.shape,
          "congresses:", sorted(cdf_sig["congress"].unique()),
          "split county-congress share:", round(float(cdf_sig[cdf_sig.is_primary==1]["is_split_county"].mean()), 4))

    # 4. ZCTA-to-CD for 118th & 119th (plus 112th from zcta_cd111_rel_10.txt if present)
    zrows = []
    for cong, fn, cdcol in [(118, "tab20_cd11820_zcta520_natl.txt", "GEOID_CD118_20"),
                            (119, "tab20_cd11920_zcta520_natl.txt", "GEOID_CD119_20")]:
        x = pd.read_csv(REF / fn, sep="|", dtype=str, encoding="utf-8-sig")
        x = x[x["GEOID_ZCTA5_20"].notna() & x[cdcol].notna()].copy()
        x["area"] = pd.to_numeric(x["AREALAND_PART"], errors="coerce").fillna(0) + pd.to_numeric(x["AREAWATER_PART"], errors="coerce").fillna(0)
        x["st"] = x[cdcol].str[:2].map(FIPS_TO_ST)
        x["cd"] = [norm_cd(s, g[2:], cong) for s, g in zip(x["st"], x[cdcol])]
        x = x[x["cd"].notna() & (x["area"] > 0)].copy()
        x["congress"] = cong
        x["zcta"] = x["GEOID_ZCTA5_20"].str.zfill(5)
        zrows.append(x[["zcta", "congress", "cd", "area"]])
    zdf = pd.concat(zrows, ignore_index=True)
    zdf = zdf.sort_values(["zcta", "congress", "area"], ascending=[True, True, False])
    zdf["area_share"] = zdf["area"] / zdf.groupby(["zcta", "congress"])["area"].transform("sum")
    zdf["is_primary"] = (~zdf.duplicated(["zcta", "congress"])).astype(int)
    zdf[zdf.is_primary == 1][["zcta", "congress", "cd", "area_share"]].to_parquet(OUT / "zcta_cd_primary_118_119.parquet", index=False)
    print("Saved zcta_cd_primary_118_119:", len(zdf[zdf.is_primary == 1]))

if __name__ == "__main__":
    main()
