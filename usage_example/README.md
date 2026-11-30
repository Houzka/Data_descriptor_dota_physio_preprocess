# Viewing synchronized LOGPLAY streams

[logplay_timeline.py](logplay_timeline.py) is a standalone Python 3.10+ script for loading, aligning, and inspecting LOGPLAY recordings. It uses the standard library and writes an offline HTML viewer. Place the script anywhere on your computer and pass the path to the downloaded LOGPLAY release.

The release directory contains the participant ZIPs or extracted participant directories. Match-based views also use the release's lab_match_timestamps.csv.

## Open a clip

From the directory with the script, replace `path/to/LOGPLAY` with your release directory:

~~~sh
python logplay_timeline.py "path/to/LOGPLAY" --open
~~~

The command creates `logplay_timeline.html` in the current directory and opens it in the default browser. Alternatively, open the HTML file directly. Set `--output` to choose a different location. The default view shows TP9 EEG, Polar H10 R–R intervals, and hero health from participant 1, match 1, between 300 and 420 seconds after match start. Use `--participant`, `--match`, `--offset`, and `--duration` to select a different interval. The `--session` option measures the offset from the first ExperimentLauncher marker, which lets you select resting, task, and inter-match periods.

## Select streams and channels

~~~sh
python logplay_timeline.py "path/to/LOGPLAY" --participant 1 --list-streams
python logplay_timeline.py "path/to/LOGPLAY" --participant 1 --all-streams --open
python logplay_timeline.py "path/to/LOGPLAY" --participant 1 --session --offset 45 --duration 45 --track eeg:TP9 --track rr --track events:RelaxationBlock --open
~~~

Repeat `--track` to choose individual channels. For example, `eeg:TP9` selects one electrode and `eeg` selects all raw EEG channels. Available streams depend on the recording. For GSI, `--gsi-field` changes the displayed numeric or boolean field under `payload.data`. For example, use `--gsi-field player.kills`.

| Release types | Streams and time coordinates |
| --- | --- |
| .npz | Raw EEG/EOG, PPG, acceleration, gyroscope, Muse diagnostics, Polar HR and R–R. Uses time_stamps. |
| .csv.gz | Experiment, task, relaxation, questionnaire, game-boundary, keyboard, and mouse events. Uses lsl_timestamp. |
| .jsonl.gz | Dota 2 GSI updates. Uses the outer lsl_timestamp. |
| .fif and .npy | Post-ICA EEG from the release's raw FIF buffers with sample-order recorder timestamps. Uses the corrected sidecar for participants 54 and 56. |
| .zip | Reads the stream members from the participant archive directly. |

## Common time axis

The selected match or session determines a single time origin and a single `[start, stop)` window on the released LSL recorder clock. For every stream, the reader keeps observations with recorder timestamps in that window. The viewer subtracts the same origin from each timestamp to display seconds from match or session start. Streams keep their own sampling times. The CSV includes both recorder and relative timestamps.

## Inspect and export

Open **Choose visible tracks** to select channels in the HTML viewer. Zoom and move the shared time window together for every visible channel. Hover or tap to see the nearest recorded sample or event in each stream and its time difference from the cursor. **Download view as CSV** exports the visible observations in long format.

An empty track means that the stream has no observations in that clip or is absent from the recording. For instance, relaxation markers are easier to inspect in session mode. The viewer preserves observed samples and timestamps without interpolating across modalities. Device and acquisition delays can still differ. The generated HTML embeds the selected observations for offline use.

## Verification

The stream catalog was checked against all 57 participant ZIPs in the final release. It represents 938 raw or post-ICA stream files, with the matching FIF timestamp sidecars. The standalone FIF read was checked against MNE on participant 56 and matched the calibrated values and recorder times exactly. The runtime requires no external Python packages.
