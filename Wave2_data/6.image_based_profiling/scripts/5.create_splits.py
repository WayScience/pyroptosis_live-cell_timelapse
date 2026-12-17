#!/usr/bin/env python
# coding: utf-8

# # Split the data prior to normalization. This is to avoid data leakage from the test set into the training set during normalization.
#
# ## Splitting strategy
# Two levels of holdout are generated:
#
# 1. **Whole-well holdouts.** Per treatment condition (inducer1/inducer2/inhibitor + doses) with at least `MIN_REPLICATES_FOR_HOLDOUT` replicate wells, `N_HOLDOUT_WELLS_PER_CONDITION` well is held out entirely. Every cell of every FOV in a held-out well is labelled `holdout`, so no cell from that well is used to fit normalization or feature selection. At least `MIN_TRAIN_WELLS_PER_CONDITION` wells per condition always stay in train/test. Wells are chosen with a fixed seed.
# 2. **Within-well cell splits.** For every remaining well_fov, 80% of the cells are randomly sampled for `train` and 20% for `test`. The random seed is set to 0 for reproducibility.
#
# The split index is the well_fov. In addition, an aggregation-level (well) manifest, `agg_level_train_test_manifest`, is written to `manifests/` so it can be shipped to the analysis repo.

# ## Import libraries

# In[1]:


import argparse
import os
import pathlib
import re

import pandas as pd
from sklearn.model_selection import train_test_split
from timelapse_utils.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)

root_dir, in_notebook = init_notebook()


# ## Set paths and variables

# In[2]:


if in_notebook:
    import tqdm.notebook as tqdm

    plate_name = "plate_2"
else:
    import tqdm

    argparser = argparse.ArgumentParser()

    argparser.add_argument(
        "--plate_name",
        type=str,
        help="Name of the plate to analyze",
    )
    args = argparser.parse_args()
    plate_name = args.plate_name


# In[3]:


TEST_SPLIT_SEED = 0
TRAIN_SPLIT_FRAC = 0.8
HOLDOUT_SEED = 0
N_HOLDOUT_WELLS_PER_CONDITION = 1
# a condition needs this many replicate wells before any can be held out
MIN_REPLICATES_FOR_HOLDOUT = 3
# wells per condition that must stay in the train/test pool
MIN_TRAIN_WELLS_PER_CONDITION = 2
CONDITION_COLS = [
    "Metadata_Inducer1",
    "Metadata_Inducer1_dose",
    "Metadata_Inducer1_unit",
    "Metadata_Inducer2",
    "Metadata_Inducer2_dose",
    "Metadata_Inducer2_unit",
    "Metadata_Inhibitor",
    "Metadata_Inhibitor_dose",
    "Metadata_Inhibitor_unit",
]


def standardize_well(well: str) -> str:
    """Platemap wells are zero padded (B02), file names are not (B2). Return the unpadded form."""
    match = re.fullmatch(r"([A-Za-z]+)0*(\d+)", well)
    return f"{match.group(1).upper()}{int(match.group(2))}"


def select_holdout_wells(
    platemap_df: pd.DataFrame,
    n_holdout: int = 1,
    min_replicates: int = 3,
    min_train_wells: int = 2,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Choose whole wells to hold out, per treatment condition.

    Returns the platemap with `well`, `condition_id` and `well_split_role`
    ("holdout" or "train_test") columns added.
    """
    df = platemap_df.copy()
    df["well"] = df["Metadata_Well"].map(standardize_well)
    df["condition_id"] = df.groupby(CONDITION_COLS, dropna=False).ngroup()
    df["well_split_role"] = "train_test"
    for _, group in df.groupby("condition_id"):
        n_hold = min(n_holdout, len(group) - min_train_wells)
        if len(group) < min_replicates or n_hold < 1:
            continue
        chosen = group.sample(n=n_hold, random_state=seed)
        df.loc[chosen.index, "well_split_role"] = "holdout"
    return df


def create_train_test_split(
    df: pd.DataFrame, train_frac: float = 0.8, seed: int = 0
) -> pd.DataFrame:
    """
    Create the combined train_test_index split dataframe

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing image-based profile per well_fov

    train_frac : float, optional
        Fraction of the data to use for training, by default 0.8
    seed : int, optional
        Random seed for reproducibility, by default 0

    Returns
    -------
    pd.DataFrame
        The combined train_test_index split dataframe
    """

    # get the train and test splits.
    df = df.reset_index()
    train, test = train_test_split(
        df,  # no need to stratify by well_fov since we are splitting by well_fov already
        train_size=train_frac,
        random_state=seed,
        shuffle=True,
    )
    # retrieve the index of the train and test splits
    train_index = train["index"].values
    test_index = test["index"].values
    # save the train and test splits as parquet files
    train_index_df = pd.DataFrame({"index": train_index})
    train_index_df.insert(0, "train_test_split", "train")
    test_index_df = pd.DataFrame({"index": test_index})
    test_index_df.insert(0, "train_test_split", "test")
    train_test_split_df = pd.concat([train_index_df, test_index_df], axis=0)
    return train_test_split_df


# In[4]:


# load in platemap file as a pandas dataframe
platemap_path = pathlib.Path(
    f"{root_dir}/Wave2_data/0.download_data/platemap/{plate_name}/platemap.csv"
).resolve(strict=True)

image_base_dir = bandicoot_check(
    bandicoot_mount_path=pathlib.Path(f"{os.path.expanduser('~')}/mnt/bandicoot/"),
    root_dir=root_dir,
)
image_base_dir = pathlib.Path(f"{image_base_dir}/processed_data/").resolve(strict=True)
sc_tracks_path = pathlib.Path(
    f"{image_base_dir}/9.single_Cell_tracks_merged/{plate_name}/"
).resolve(strict=True)
sc_track_profiles_list = list(sc_tracks_path.glob("*.parquet"))
train_test_split_path = pathlib.Path(
    f"{root_dir}/Wave2_data/6.image_based_profiling/train_test_split_indices/{plate_name}/"
).resolve()
train_test_split_path.mkdir(exist_ok=True, parents=True)
manifest_dir = pathlib.Path(
    f"{root_dir}/Wave2_data/6.image_based_profiling/manifests/"
).resolve()
manifest_dir.mkdir(exist_ok=True, parents=True)
agg_level_manifest_path = (
    manifest_dir / f"{plate_name}_agg_level_train_test_manifest.csv"
)


# ## Select the whole-well holdouts

# In[5]:


platemap_df = pd.read_csv(platemap_path)
platemap_df = select_holdout_wells(
    platemap_df,
    n_holdout=N_HOLDOUT_WELLS_PER_CONDITION,
    min_replicates=MIN_REPLICATES_FOR_HOLDOUT,
    min_train_wells=MIN_TRAIN_WELLS_PER_CONDITION,
    seed=HOLDOUT_SEED,
)
holdout_wells = set(
    platemap_df.loc[platemap_df["well_split_role"] == "holdout", "well"]
)
print(
    f"Holding out {len(holdout_wells)} of {platemap_df.shape[0]} wells: {sorted(holdout_wells)}"
)


# ## Create the per-well_fov split indices

# In[6]:


for well_fov_profile_path in tqdm.tqdm(
    sc_track_profiles_list, total=len(sc_track_profiles_list)
):
    well_fov = well_fov_profile_path.stem.replace("_sc_tracks_merged", "")
    is_holdout = well_fov.split("_")[0] in holdout_wells

    train_test_split_output_file_path = (
        train_test_split_path / f"{well_fov}_train_test_split.parquet"
    )
    if train_test_split_output_file_path.exists():
        # only reuse a split whose labels agree with the current holdout selection
        existing_labels = set(
            pd.read_parquet(
                train_test_split_output_file_path, columns=["train_test_split"]
            )["train_test_split"]
        )
        if ("holdout" in existing_labels) == is_holdout:
            continue
    df = pd.read_parquet(well_fov_profile_path)
    if is_holdout:
        # whole well held out: every cell is excluded from fitting
        train_test_split_df = pd.DataFrame({"index": df.reset_index()["index"].values})
        train_test_split_df.insert(0, "train_test_split", "holdout")
    else:
        train_test_split_df = create_train_test_split(
            df=df,
            train_frac=TRAIN_SPLIT_FRAC,
            seed=TEST_SPLIT_SEED,
        )
    train_test_split_df.insert(0, "well_fov", well_fov)
    train_test_split_df.to_parquet(train_test_split_output_file_path, index=False)


# ## Build the aggregation-level train/test manifest
# One row per well (the aggregation level used in module 9). `well_split_role` is `holdout` for whole-well holdouts and `train_test` for wells split at the cell level. Cell counts are read back from the split indices, so the manifest reflects what was actually written. Ship `manifests/<plate>_agg_level_train_test_manifest.csv` to the analysis repo.

# In[7]:


split_files = sorted(train_test_split_path.glob("*_train_test_split.parquet"))
counts_df = (
    pd.concat(
        [
            pd.read_parquet(f, columns=["well_fov", "train_test_split"])
            for f in split_files
        ]
    )
    .assign(well=lambda x: x["well_fov"].str.split("_").str[0])
    .groupby(["well", "train_test_split"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=["train", "test", "holdout"], fill_value=0)
    .add_prefix("n_cells_")
    .rename(columns=lambda c: c.replace("n_cells_", "n_") + "_cells")
    .reset_index()
)
fov_counts_df = (
    pd.concat(
        [
            pd.read_parquet(f, columns=["well_fov"]).drop_duplicates()
            for f in split_files
        ]
    )
    .assign(well=lambda x: x["well_fov"].str.split("_").str[0])
    .groupby("well")
    .size()
    .rename("n_fovs")
    .reset_index()
)
agg_level_train_test_manifest = (
    platemap_df[
        ["well", "Metadata_Well", "condition_id", *CONDITION_COLS, "well_split_role"]
    ]
    .merge(fov_counts_df, on="well", how="left")
    .merge(counts_df, on="well", how="left")
    .assign(
        plate=plate_name,
        train_frac=TRAIN_SPLIT_FRAC,
        cell_split_seed=TEST_SPLIT_SEED,
        holdout_seed=HOLDOUT_SEED,
    )
    .rename(columns={"well": "Metadata_Well_unpadded"})
)
# sanity checks: holdout wells have only holdout cells, other wells have none
holdout_rows = agg_level_train_test_manifest["well_split_role"] == "holdout"
assert (
    (
        agg_level_train_test_manifest.loc[
            holdout_rows, ["n_train_cells", "n_test_cells"]
        ]
        == 0
    )
    .all()
    .all()
)
assert (
    agg_level_train_test_manifest.loc[~holdout_rows, "n_holdout_cells"].fillna(0) == 0
).all()
# every condition keeps train wells
assert (
    agg_level_train_test_manifest.groupby("condition_id")["well_split_role"]
    .apply(lambda s: (s == "train_test").any())
    .all()
)
agg_level_train_test_manifest.to_csv(agg_level_manifest_path, index=False)
print(f"Wrote {agg_level_manifest_path}")
agg_level_train_test_manifest.head()
