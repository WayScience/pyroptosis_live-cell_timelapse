#!/bin/bash
#SBATCH --job-name=ibp_pipe
#SBATCH --output=ibp_pipe_%j.out
#SBATCH --nodes=1
#SBATCH --mem=1000GB
#SBATCH --time=2:00:00 # D-HH:MM:SS
#SBATCH --partition=amem
#SBATCH --qos=mem-normal

# establish the git root and load the list of well_fov_times to process
git_root=$(git rev-parse --show-toplevel)
PLATE_NAME="${PLATE_NAME:-plate_2}"
# establish the load data and load it into an array
load_data_well_fov_file_path="${git_root}/Wave2_data/6.image_based_profiling/load_data/load_file_well_fov.txt"

readarray -t well_fovs < "$load_data_well_fov_file_path"

module load anaconda
conda activate timelapse_ibp_env

# Optional: regenerate scripts from notebooks
jupyter nbconvert --to=script --FilesWriter.build_directory=scripts/ notebooks/*.ipynb

cd scripts/ || exit
python 00.generate_load_list.py

echo "Combining sc"
python 1.combine_sc.py
echo "Single cells combined. Starting QC."
python 2.qc.py
echo "QC done. Starting annotation."
python 3.annotate_sc.py --plate_name "$PLATE_NAME"
echo "Annotation done. Starting single cell track merging placeholder."
python 4.single_celltrack_merging_placeholder.py
echo "Single cell track merging placeholder done. Starting train/test split."
python 5.create_splits.py --plate_name "$PLATE_NAME"
echo "Splits done. Starting normalization."
python 6.normalize_sc.py --plate_name "$PLATE_NAME"
echo "Normalization done. Starting feature selection."
python 7.feature_select_sc.py --plate_name "$PLATE_NAME"
echo "Feature selection done. Starting profile aggregation."
python 8.aggregate_profiles.py --plate_name "$PLATE_NAME"
echo "Profile aggregation done. Starting featurization."

