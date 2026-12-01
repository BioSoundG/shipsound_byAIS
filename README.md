# AIS and WAV Processing Project

This project is designed to process AIS (Automatic Identification System) data, WAV audio files, and associated metadata to analyze vessel trajectories, calculate distances, cut relevant audio segments, and generate visualizations like geolocation plots and time-averaged spectrograms. The project is modular, with functionalities separated across multiple files and configured via a central TOML file.

## Project Structure

```bash
.
├── audio_processing.py       # Audio processing: WAV file cutting and metadata generation
├── data_processing.py        # Data processing: reading and interpolating AIS data
├── distance_calculation.py   # Distance calculation between vessels and recording position
├── visualization.py          # Visualization: geographical plots and spectrograms
├── main.py                   # Main execution script coordinating the workflow
├── config.toml               # Configuration file for parameters and flags
├── metadata.toml             # Metadata template
├── metadata_izuoshima.toml   # Location-specific metadata file 
├── check_csv.py              # CSV data checking utility
├── test_plot_geo.py          # Geographical plot testing utility
├── test_plot_geo_debug.py    # Debug version of geographical plot utility
├── test_visualization.py     # Visualization testing utility
├── requirements.txt          # Dependencies required for the project
├── test/                     # Directory containing unit tests
│   ├── test_audio_processing.py  # Tests for audio processing
│   ├── test_data_processing.py   # Tests for data processing
│   ├── test_distance_calculation.py # Tests for distance calculations
│   ├── test_main.py              # Tests for main script
│   ├── test_visualization.py     # Tests for visualization
│   ├── run_tests.py              # Test runner script
│   ├── README.md                 # Test specifications 
│   └── __init__.py               # Package initialization file
├── test_output/              # Test output directory
├── test_output_debug/        # Debug test output directory
├── ais_example/              # Sample AIS data
├── wav_example/              # Sample WAV files
├── prompt/                   # Project prompt information
├── Cases_of_caution.md       # Notes on development practices and optimization
├── .gitignore                # Specifies intentionally untracked files for Git
└── README.md                 # Project documentation (this file)
```

## Modules Overview

### `data_processing.py`
Contains functions for reading and processing AIS data, converting timestamps, and complementing vessel trajectories with interpolated data.

### `distance_calculation.py`
Contains functions to calculate the shortest distance between vessels and the recording position, using the Haversine formula.

### `visualization.py`
Includes functions for generating visualizations:
- **Geolocation Plots:** Show vessel trajectories relative to the recording point.
- **Time-Averaged Spectrograms:** Display the frequency content of the mother source WAV file over its entire duration. For long files, the spectrogram represents time-averaged power spectral density to manage memory usage. Vertical lines indicate the calculated cut sections for nearby vessels.

### `audio_processing.py`
Contains functions to cut WAV audio files based on calculated time ranges (derived from vessel proximity) and generate corresponding metadata appendix files. The cutting process considers multiple conditions:

1. **Time Range Selection:** The time range for each cut is centered around the time of minimum distance between the vessel and recording position.
2. **Distance Threshold:** Only vessels that come within a configurable maximum distance (`max_cut_distance` in config.toml) are considered for cutting.
3. **Isolation Condition:** A vessel segment is only cut when, at its time of minimum distance, it is the closest vessel to the recording position (compared to all other vessels).
4. **Margin Configuration:** The time margin before and after the minimum distance point is configurable (`cut_margin_minutes` in config.toml).

The cut WAV files are stored with metadata about the vessel, including MMSI, vessel type, vessel name, minimum distance, and timestamps.

### `main.py`
The main script that integrates all modules. It reads the configuration from `config.toml`, executes the pipeline (reading data, calculating distances, optionally creating visualizations and cutting WAV files based on the config), and saves the results.

### `config.toml`
A configuration file using the TOML format to set parameters for various processing steps, such as file paths, calculation thresholds, plot settings, and output flags (e.g., whether to generate figures or cut audio). This allows easy modification of the project's behavior without changing the code.

Key audio processing parameters include:
- `cut_margin_minutes`: The time margin (in minutes) before and after the point of minimum distance for WAV cutting
- `max_cut_distance`: Maximum distance threshold (in meters) for vessel consideration
- `check_other_vessels`: Whether to check if a vessel is the closest at its minimum distance time

## Requirements

1.  **Python:** (Specify version if applicable, e.g., Python 3.8+ recommended)
2.  **Dependencies:** Install the necessary libraries using `requirements.txt`:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Configuration File:** A `config.toml` file must be present in the project root directory. You can copy and modify the provided template or create your own based on the required parameters. See `config.toml.template` (if provided) or the parameter usage within the scripts for details.

## Usage

To match existing ship recordings to AIS, overwrite their source TOMLs with
vessel information, and generate overview reports:

```bash
python load_ship_data.py -a AIS_CSV_DIR --ship-root SHIP_WAV_ROOT -o ais_matched_metadata
```

The AIS folder must contain CSV files directly. The ship recording root is the
parent of the device/date folders, with this layout:

```text
SHIP_WAV_ROOT/
  8782.240906/
    ship_1/
      ship_1.wav
      ship_1.toml
    ship_2/
      ship_2.wav
      ship_2.toml
  8782.240907/
    ship_3/
      ship_3.wav
      ship_3.toml
```

The script combines AIS rows using the existing column normalization and retains
the originating CSV in `source_csv`. Each recording retains its device ID, folder
date, complete TOML metadata, file paths, and WAV sample rate, channel count, and
duration. WAVs are paired using `source_info.cut_source_name`, falling back to
the TOML filename with a `.wav` extension when that field is absent. If the
declared WAV is missing but the same-stem WAV exists, it is used with a warning;
otherwise, a folder containing exactly one TOML and one WAV can also be paired
with a warning. The original metadata is retained. Missing TOMLs, missing WAVs,
and missing paired WAVs are always reported with a warning and skipped, without
requiring `--skip-errors`. If every recording is skipped, processing completes
with zero TOML updates and an empty summary CSV. Add `--skip-errors` (or
`skip_errors=True` when calling `load_inputs`) to also warn and continue past
malformed TOMLs or unreadable recordings; AIS read errors still stop processing.

The command prints progress for AIS CSV reading, WAV/TOML folder loading, and
AIS matching/TOML output. It shows the current file or folder and item counts;
matching also reports completion percentage, MMSI/distance, or unmatched status.
Messages are flushed immediately so they remain visible in terminals and job
logs without additional flags. Python callers can receive the same messages
by passing a `progress` callback to `load_inputs` and `annotate_recordings`.

WAV headers are read initially to avoid loading large recordings into memory.
For subsequent processing, import `load_inputs` and read samples as needed:

```python
from load_ship_data import load_inputs

inputs = load_inputs("AIS_CSV_DIR", "SHIP_WAV_ROOT")
ais_data = inputs.ais_data
recording = inputs.ship_recordings[0]
metadata = recording.metadata
audio, sample_rate = recording.read_audio(0, min(recording.sample_rate, recording.frames))
```

`read_audio` uses sample frame indices, with an exclusive stop, and returns a
float32 array shaped `(frames, channels)` plus its sample rate. Calling it without
arguments reads the full recording.

The command also matches each clip to the vessel that comes closest to the
recording position during its annotated interval. It derives the interval from
the TOML fields (both counts are interpreted as sample frames):

```text
clip_start = mother_source_start_time + cut_source_start_time_in_mother_source / fs
clip_end   = clip_start + duration / fs
```

`fs` comes from `observation_info.record_info.fs`, falling back to the WAV sample
rate when absent. Interval duration follows `source_info.duration`, including
when it differs from the physical WAV duration. Timezone-naive source timestamps
use `observation_info.date_info.time_zone` (`JST` is supported); AIS timestamps are
UTC. The comparison always uses UTC.

AIS observations are validated, deduplicated by MMSI/time, and sorted by vessel
and timestamp. The closest approach is selected from observations within the
clip and interpolated segments crossing it. Linear interpolation uses a local
plane to estimate closest approach and Haversine distance to evaluate it. AIS
gaps above 300 seconds are excluded from interpolation; change the limit with
`--max-interpolation-gap-seconds`. Positions are never extrapolated beyond the
available track. Distance includes recording depth; horizontal distance is also
reported. Vessel attributes come from the nearest supporting AIS observation.

The command writes the following structure under the output directory:

```text
ais_matched_metadata/
  ais_match_summary.csv
  ais_match_overview.txt
  distance_violin.png
  distance_violin_log.png
  vessel_routes_overview.png
  routes/
    8782.240906/
      ship_1/
        ship_1_route.png
```

Matched source TOMLs are overwritten in their original folders, using the same
`source_info` format as the existing audio-cutting
pipeline: `category = 1`, `sound_source = "vessel_type(vessel_name)"`,
`reliability = 2`, `condition = "Ship distance: 123.45m"`, and an `appendix`
containing `mmsi`, `vessel_type`, `length`, `width`, `min_distance_m`, and
`min_distance_time` in that order. Missing vessel attributes become `Unknown`.
The closest time uses the recording timezone and `YYYY-MM-DDTHH:MM:SS` format.
As in the existing pipeline, this replaces the original `appendix` with vessel
information. `cut_source_name` is corrected to the WAV filename actually loaded,
including when the filename fallback was used. Other metadata values are
retained. Updates use a temporary file in the same directory and atomic
replacement, retaining file permissions. The same TOML writer as the existing
pipeline is used; comments and whitespace may be reformatted.

If no suitable AIS positions exist, the source TOML is left unchanged. The
summary CSV records `matched = false` and the reason, and also retains detailed
match positions, supporting AIS timestamps, original file paths, and a
`toml_updated` flag. Both TOML updates and reports can be regenerated by running
the command again with the same output directory.

`ais_match_overview.txt` records total WAV files, AIS-matched WAV files, unmatched
or skipped WAV files, and the matched WAV count within 1 km (`distance_m <= 1000`).
Totals count WAV files in all dated `ship_*` folders, including files without
readable metadata. WAVs are counted once even if referenced by multiple TOMLs;
their smallest matched distance is used for the distance distribution and
threshold count. Distances include recording depth, as in the existing pipeline.

`distance_violin.png` shows the matched WAV distances in kilometers and marks the
1 km threshold. Every WAV distance is drawn as a point in front of a translucent
violin density. Points have deterministic horizontal jitter to show overlaps;
their distance values are unchanged. When no WAVs match it shows an empty-data
message; single or constant distances are shown as points/line because a density
cannot be estimated. The plot is written without a graphical desktop and can
run on HPC servers.

`distance_violin_log.png` adds the same distribution with a logarithmic distance
axis. Its violin density is estimated in log10 distance space, while points and
labels retain the physical distances in kilometers. Zero distances are omitted
from this plot and their count is noted in the figure; TXT/CSV counts and the
linear plot still include them. Both plots are generated automatically.

To regenerate the two distance plots from an existing matching summary CSV:

```bash
python ship_ais_summary.py -i ais_matched_metadata/ais_match_summary.csv
```

The plots are saved beside the input CSV, or to the directory given with `-o`.
This command uses the existing matching results and writes only the two PNGs.

`vessel_routes_overview.png` shows matched vessel routes, recording positions
(stars), and closest-approach vessel positions (red X marks) in longitude and
latitude. Individual plots are saved under
`routes/<device ID.YYMMDD>/<ship folder>/<TOML stem>_route.png`. Each individual
plot also shows observed AIS fixes, a dashed line to the recording position,
clip times, closest-approach time, MMSI, and distance. Routes are clipped to the
audio interval, including interpolated boundary positions. Gaps longer than
`--max-interpolation-gap-seconds` are not connected. Closest positions come from
the same AIS matching result used to update the TOML. The CSV's `route_plot_file`
column links each matched result to its individual plot. With no matches, an
overview containing an empty-data message is still produced.

To use the matching stage from Python:

```python
from ship_ais_matching import annotate_recordings

summary = annotate_recordings(inputs, "ais_matched_metadata", skip_errors=True)
```

To execute the pipeline, run the `main.py` script, providing the necessary command-line arguments:

```bash
python main.py -a AIS_PATH -w WAV_PATH -m TOML_PATH -t RECORD_START_TIME [-c CONFIG_PATH] [-ff] [-mf] [-cf]
```

To combine multiple `acoustic_features.csv` files and generate plots from the
combined dataset:

```bash
python aggregate_acoustic_features.py -i OUTPUT_DIR_OR_CSV [MORE_DIRS_OR_CSVS ...] -o combined_acoustic_features_analysis
```

To limit the analysis to a vessel speed range, add `--speed-min` and/or
`--speed-max`:

```bash
python aggregate_acoustic_features.py -i OUTPUT_DIR_OR_CSV -o combined_acoustic_features_analysis --speed-min 1 --speed-max 40
```

When an input is a directory, the script searches it recursively for files named
`acoustic_features.csv`. It saves `combined_acoustic_features.csv`, a summary
text file, and the generated figures in the output directory.

To estimate vessel tonnage from AIS static fields and plot a log-scale tonnage
frequency distribution:

```bash
python plot_vessel_tonnage_distribution.py -a AIS_CSV_DIR [MORE_AIS_DIRS_OR_CSVS ...] -t CUT_TOML_DIR [MORE_CUT_TOML_DIRS_OR_FILES ...] -o vessel_tonnage_distribution
```

The script reads target MMSIs from the cut metadata TOML files, then looks up
those vessels in all AIS CSV files found under the AIS input directories. It
creates one row per TOML file, so repeated MMSI values are kept as separate
records. For each TOML, the AIS row with the same MMSI nearest to the TOML
`min_distance_time` is used. Tonnage is estimated from AIS `length`, `width`,
and `draught` fields when available. If draught is unavailable, it falls back to
`length * width * coefficient`. The plot uses 300 tons as the default lower
x-axis limit. Vessels below 300 tons are excluded from the plotted histogram and
reported separately in `vessel_tonnage_distribution_summary.txt`. The script
also saves `vessel_tonnage_estimates.csv`.

### Command-line Arguments

The script accepts the following arguments:

- `-a`, `--ais_path` (required): Path to the folder containing AIS data CSV files.
- `-w`, `--wav_path` (required): Path to the folder containing WAV audio files.
- `-m`, `--toml_path` (required): Path to the TOML metadata file with observation information.
- `-t`, `--record_start_time` (required): Record start time in ISO format (e.g., '2024-03-19T06:53:00').
- `-c`, `--config_path` (optional): Path to the configuration TOML file. Defaults to 'config.toml'.
- `-ff`, `--fig_flag` (flag): Generate visualization figures (geolocation plots and spectrograms).
- `-mf`, `--movie_flag` (flag): Generate movies (not currently implemented).
- `
