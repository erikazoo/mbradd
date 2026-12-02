"""Common setup shared by all three models.

Cleans the raw CMS file, builds the four features, assigns every record to a
peer group (with fallback) and computes robust Z-scores within that group.
All models read these files, so they use the same records, features and
peer groups, joined on row_id.

Input:  raw 2024 CMS file, parquet or CSV (default: medicare_2024.parquet)
Output: data/processed/features.parquet  (row_id, keys, 4 features)
        data/processed/peers_{size}.parquet
        (row_id, peer_level, peer_id, peer_n, robust Z-score of each feature)

Peer levels (first level whose group has at least `size` records):
    1: provider type + HCPCS code + place of service
    2: HCPCS code + place of service
    3: HCPCS code
    0: unscored (no group large enough)

Run: python common_setup.py, or call build_common_setup() from master_file.py.
"""
import os
import numpy as np
import pandas as pd

FEATS = ["log_pay", "log_benes", "srvcs_per_bene", "markup"]
RZ_COLS = [f + "_rz" for f in FEATS]
LEVELS = {1: ["Rndrng_Prvdr_Type", "HCPCS_Cd", "Place_Of_Srvc"],
          2: ["HCPCS_Cd", "Place_Of_Srvc"],
          3: ["HCPCS_Cd"]}


def load_clean(raw_path, type):
    """Load the raw file (type: "parquet" or "csv"), remove invalid records and add row_id."""
    print(f"Loading File...".ljust(40), end="\r", flush=True)

    if type == "parquet":
        cols = ["Rndrng_NPI", "Rndrng_Prvdr_Type", "HCPCS_Cd", "Place_Of_Srvc", "Rndrng_Prvdr_Cntry",
                "Tot_Benes", "Tot_Srvcs", "Tot_Bene_Day_Srvcs",
                "Avg_Sbmtd_Chrg", "Avg_Mdcr_Alowd_Amt", "Avg_Mdcr_Stdzd_Amt"]
        df = pd.read_parquet(raw_path, columns=cols)
    elif type == "csv":
        df = pd.read_csv(raw_path, low_memory=False)
    else:
        return False

    # remove logically invalid rows
    print(f"Removing Rows...".ljust(40), end="\r", flush=True)

    keep = ((df["Rndrng_Prvdr_Cntry"] == "US")
            & (df["Tot_Srvcs"] >= df["Tot_Benes"])
            & (df["Tot_Bene_Day_Srvcs"] <= df["Tot_Srvcs"])
            & (df["Avg_Mdcr_Alowd_Amt"] > 0))
    df = df[keep].reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    return df


def add_features(df):
    """Add the four log-scale features."""
    print(f"Adding Features...".ljust(40), end="\r", flush=True)

    df["log_pay"] = np.log(df["Avg_Mdcr_Stdzd_Amt"].clip(lower=1e-6))  # payment level (avoid log(0))
    df["log_benes"] = np.log(df["Tot_Benes"])  # volume
    df["srvcs_per_bene"] = np.log(df["Tot_Srvcs"] / df["Tot_Benes"])  # intensity
    df["markup"] = np.log(df["Avg_Sbmtd_Chrg"].clip(lower=1e-6) / df["Avg_Mdcr_Alowd_Amt"])  # charge vs allowed
    return df


def add_groups(df):
    """Add a group id and group size for each peer level, using all records."""
    print(f"Adding Groups...".ljust(40), end="\r", flush=True)

    total = len(LEVELS.items())
    i = 0
    for lvl, keys in LEVELS.items():
        i += 1
        print(f"LEVEL {i:,}/{total:,}".ljust(40), end="\r", flush=True)
        df[f"gid{lvl}"] = df.groupby(keys, observed=True).ngroup() + lvl * 10_000_000  # group id, 10M apart per level
        df[f"size{lvl}"] = df.groupby(keys, observed=True)["row_id"].transform("size")  # rows in the group
    return df


def robust_z(df, keys):
    """Robust Z-score of each feature within the groups defined by keys."""
    med = df.groupby(keys, observed=True)[FEATS].transform("median")  # group median
    dev = (df[FEATS] - med).abs()  # distance from the median
    dev[keys] = df[keys]  # add group columns so we can group the deviations
    mad = dev.groupby(keys, observed=True)[FEATS].transform("median")
    mean_dev = dev.groupby(keys, observed=True)[FEATS].transform("mean")
    scale = (1.4826 * mad).where(mad > 0, 1.2533 * mean_dev)  # if MAD = 0, use mean abs deviation
    return ((df[FEATS] - med) / scale.where(scale > 0)).astype("float32")


def make_peers(df, rz_levels, min_size):
    """Assign each record to the first level with a group of at least min_size."""
    p = df[["row_id"]].copy()
    p["peer_level"] = 0  # 0 = unscored
    p["peer_id"] = -1
    p["peer_n"] = 0
    for lvl in [1, 2, 3]:
        take = (p["peer_level"] == 0) & (df[f"size{lvl}"] >= min_size)  # not assigned yet + group is big enough
        p.loc[take, "peer_level"] = lvl
        p.loc[take, "peer_id"] = df.loc[take, f"gid{lvl}"]
        p.loc[take, "peer_n"] = df.loc[take, f"size{lvl}"]

    p[RZ_COLS] = np.nan  # unscored rows stay NaN
    for lvl in [1, 2, 3]:
        rows = p["peer_level"] == lvl
        p.loc[rows, RZ_COLS] = rz_levels[lvl].loc[rows].to_numpy()  # z-scores from the chosen level
    p[RZ_COLS] = p[RZ_COLS].astype("float32")
    return p


def build_common_setup(type = "parquet", raw_path="medicare_2024.parquet", out_dir="data/processed", size=100 ):
    """Run all steps and save features.parquet and peers_{size}.parquet."""
    os.makedirs(out_dir, exist_ok=True)

    df = add_groups(add_features(load_clean(raw_path, type=type)))

    keep_cols = ["row_id", "Rndrng_NPI", "Rndrng_Prvdr_Type", "HCPCS_Cd", "Place_Of_Srvc"] + FEATS
    df[keep_cols].to_parquet(os.path.join(out_dir, "features.parquet"), index=False)
    rz_levels = {lvl: robust_z(df, keys) for lvl, keys in LEVELS.items()}  # z-scores if every row used this level
    p = make_peers(df, rz_levels, size)
    p.to_parquet(os.path.join(out_dir, f"peers_{size}.parquet"), index=False)
    levels = p["peer_level"].value_counts(normalize=True).mul(100).round(2).to_dict()
    #print(f"min size {size}: % of rows per level {levels}")
    print(f"rows: {len(df):,}, files saved to {out_dir}")


if __name__ == "__main__":
    build_common_setup()
