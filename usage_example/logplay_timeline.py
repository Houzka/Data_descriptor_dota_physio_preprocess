#!/usr/bin/env python3
"""Open synchronized sensor, event and gameplay streams from the LOGPLAY release.

Run with Python 3.10+ (standard library only):
    python logplay_timeline.py /path/to/LOGPLAY --open
    python logplay_timeline.py /path/to/LOGPLAY --list-streams
    python logplay_timeline.py /path/to/LOGPLAY --all-streams --open
    python logplay_timeline.py /path/to/LOGPLAY --session --all-streams --open

The release directory must contain lab_match_timestamps.csv and either a
participant_NNN.zip archive or an extracted participants/N/ directory.
Every stream is clipped to the same [start, stop) interval on the released
recorder clock. The output is an offline HTML file with the samples embedded.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import io
import json
import math
import struct
import sys
import webbrowser
from array import array
from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile


STREAM_ROOT = "raw/streams/"
EEG_CHANNELS = ("TP9", "AF7", "AF8", "TP10", "Aux EOG")
NUMERIC_STREAMS = {
    "eeg": ("Raw EEG", "PetalStream_eeg", "µV", EEG_CHANNELS, 0.25),
    "rr": ("Polar H10 R–R", "PolarH10_RR", "s", (), None),
    "hr": ("Polar H10 heart rate", "PolarH10_HR", "bpm", (), None),
    "ppg": ("Muse PPG", "PetalStream_ppg", "device units", ("1", "2", "3"), 0.25),
    "acc": ("Muse accelerometer", "PetalStream_acceleration", "g", ("X", "Y", "Z"), 0.25),
    "gyro": ("Muse gyroscope", "PetalStream_gyroscope", "°/s", ("X", "Y", "Z"), 0.25),
    "telemetry": ("Muse telemetry", "PetalStream_telemetry", "device units", ("1", "2", "3"), None),
    "connection": ("Muse connection status", "PetalStream_connection_status", "state", (), None),
}
FIF_CHANNELS = ("EEG1", "EEG2", "EEG3", "EEG4", "EOG(ch5)")
DEFAULT_GSI_FIELD = "hero.health_percent"


@dataclass(frozen=True)
class Track:
    key: str
    member: str
    label: str
    unit: str
    gap: float | None = None
    channel: int | str = 0


def get_match_bounds(root: Path, participant: int, match: int) -> tuple[float, float]:
    with (root / "lab_match_timestamps.csv").open(encoding="utf-8-sig", newline="") as file:
        matches = [
            row for row in csv.DictReader(file)
            if int(row["participant_id"]) == participant and int(row["lab_match_order"]) == match
        ]
    if len(matches) != 1:
        raise ValueError(f"Expected one index entry for participant {participant}, match {match}.")
    start = float(matches[0]["match_start_lsl_s"])
    stop = float(matches[0]["match_end_lsl_s"])
    if not (math.isfinite(start) and math.isfinite(stop) and start < stop):
        raise ValueError("The selected match has invalid recorder-time boundaries.")
    return start, stop


def get_session_bounds(open_member) -> tuple[float, float]:
    path = STREAM_ROOT + "ExperimentLauncher.csv.gz"
    with open_member(path) as file, gzip.open(file, "rt", encoding="utf-8-sig", newline="") as source:
        times = [float(row["lsl_timestamp"]) for row in csv.DictReader(source)]
    if len(times) < 2 or not all(map(math.isfinite, times)) or min(times) == max(times):
        raise ValueError("Session selection requires at least two distinct ExperimentLauncher recorder times.")
    return min(times), math.nextafter(max(times), math.inf)


@contextmanager
def open_recording(root: Path, participant: int):
    """Expose only the requested files, without unpacking the whole recording."""
    directory = root / "participants" / str(participant)
    filename = root / f"participant_{participant:03d}.zip"
    if directory.is_dir():
        members = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
        yield (lambda name: (directory / name).open("rb")), members
    else:
        with ZipFile(filename) as archive:
            prefix = f"participants/{participant}/"

            def open_member(name):
                try:
                    return archive.open(prefix + name)
                except KeyError as error:
                    raise FileNotFoundError(name) from error

            members = {info.filename.removeprefix(prefix) for info in archive.infolist()
                        if info.filename.startswith(prefix) and not info.is_dir()}
            yield open_member, members


def read_npy_header(file) -> tuple[str, tuple[int, ...], bool]:
    if file.read(6) != b"\x93NUMPY":
        raise ValueError("Invalid NPY signature in numeric stream.")
    version = file.read(2)
    if version not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise ValueError(f"Unsupported NPY version {tuple(version)}.")
    length_format = "<H" if version[0] == 1 else "<I"
    header_length = struct.unpack(length_format, file.read(struct.calcsize(length_format)))[0]
    encoding = "utf-8" if version[0] == 3 else "latin-1"
    header = ast.literal_eval(file.read(header_length).decode(encoding))
    return header["descr"], header["shape"], header["fortran_order"]


def read_npy(file) -> tuple[array, tuple[int, ...]]:
    """Read the C-order numeric arrays used on the recorder timeline."""
    layout, shape, fortran = read_npy_header(file)
    codes = {"f4": "f", "f8": "d", "i1": "b", "i2": "h", "i4": "i", "i8": "q",
             "u1": "B", "u2": "H", "u4": "I", "u8": "Q", "b1": "B"}
    if (fortran or not isinstance(layout, str) or len(layout) < 3 or
            layout[0] not in "<>=|" or layout[1:] not in codes):
        raise ValueError(f"Unsupported array layout for this example: {layout!r}.")
    if len(shape) not in (1, 2) or any(size < 0 for size in shape):
        raise ValueError(f"Unexpected numeric stream shape {shape}.")
    values = array(codes[layout[1:]])
    if values.itemsize != int(layout[2:]):
        raise ValueError(f"Native numeric type does not match the file's {layout!r} width.")
    values.frombytes(file.read())
    if len(values) != math.prod(shape):
        raise ValueError("Numeric stream length does not match its NPY header.")
    if layout[0] in "<>" and (layout[0] == "<") != (sys.byteorder == "little"):
        values.byteswap()
    return values, shape


def read_fif_samples(file, start, stop):
    """Read a sample range from the sequential raw FIF buffers used in this release."""
    data_types = {2: "h", 3: "i", 4: "f", 5: "d", 16: "h"}
    nchan, rate, samples_seen = 0, None, 0
    names, scales, samples = [], [], []
    if file.read(4) != struct.pack(">i", 100):
        raise ValueError("Invalid FIFF file identifier.")
    file.seek(0)
    while header := file.read(16):
        if len(header) != 16:
            raise ValueError("Truncated FIFF tag.")
        kind, dtype, size, next_tag = struct.unpack(">iiii", header)
        if size < 0:
            raise ValueError("Invalid FIFF tag length.")
        if kind == 200:  # FIFF_NCHAN
            nchan = struct.unpack(">i", file.read(size))[0]
        elif kind == 201:  # FIFF_SFREQ
            rate = struct.unpack(">f", file.read(size))[0]
        elif kind == 203:  # FIFF_CH_INFO
            channel = file.read(size)
            gain, calibration = struct.unpack_from(">ff", channel, 12)
            names.append(channel[80:96].split(b"\0", 1)[0].decode("latin-1"))
            scales.append(gain * calibration)
        elif kind == 300:  # FIFF_DATA_BUFFER
            code = data_types.get(dtype)
            if code is None or nchan < 1 or len(names) != nchan:
                raise ValueError("Unsupported raw FIFF data buffer or channel metadata.")
            row_format = ">" + code * nchan
            row_size = struct.calcsize(row_format)
            length, remainder = divmod(size, row_size)
            if remainder:
                raise ValueError("FIFF buffer length does not match its channel count.")
            local_start = max(0, start - samples_seen)
            local_stop = min(length, stop - samples_seen)
            if local_start < local_stop:
                file.seek(row_size * local_start, 1)
                segment = file.read(row_size * (local_stop - local_start))
                if len(segment) != row_size * (local_stop - local_start):
                    raise ValueError("Truncated FIFF data buffer.")
                samples.extend([value * scale for value, scale in zip(row, scales)]
                               for row in struct.iter_unpack(row_format, segment))
                file.seek(row_size * (length - local_stop), 1)
            else:
                file.seek(size, 1)
            samples_seen += length
            if samples_seen >= stop:
                break
        elif kind in (301, 303):
            raise ValueError("This preview expects continuous raw FIFF buffers. The file is available to download.")
        else:
            file.seek(size, 1)
        if next_tag < 0:
            break
        if next_tag > 0:
            if next_tag < file.tell():
                raise ValueError("Unexpected backward FIFF tag pointer.")
            file.seek(next_tag)
    if not samples:
        raise ValueError("No raw FIFF samples were found in the requested interval.")
    return names, rate, samples


def read_numeric_clip(open_member, path, columns, start, stop, sorted_source):
    with open_member(path) as file, ZipFile(io.BytesIO(file.read())) as archive:
        with archive.open("time_stamps.npy") as timestamps_file:
            timestamps, time_shape = read_npy(timestamps_file)
        with archive.open("time_series.npy") as values_file:
            values, value_shape = read_npy(values_file)
    width = value_shape[1] if len(value_shape) == 2 else 1
    if len(time_shape) != 1 or time_shape[0] != value_shape[0] or max(columns) >= width:
        raise ValueError(f"Inconsistent timestamps, values or channel in {path}.")

    if path in sorted_source:
        indices = range(bisect_left(timestamps, start), bisect_left(timestamps, stop))
    else:
        indices = [index for index, timestamp in enumerate(timestamps) if start <= timestamp < stop]
    return {column: [(timestamps[index], values[index * width + column]) for index in indices
                     if math.isfinite(values[index * width + column])] for column in columns}


def read_gsi_clip(open_member, field, start, stop, tail_margin):
    path = STREAM_ROOT + "dota2_game_state.jsonl.gz"
    points = []
    parts = field.split(".")
    with open_member(path) as file, gzip.open(file, "rt", encoding="utf-8-sig") as entries:
        for line in entries:
            row = json.loads(line)
            timestamp = float(row["lsl_timestamp"])
            if tail_margin is not None and timestamp > stop + tail_margin:
                break
            if start <= timestamp < stop:
                value = (row.get("payload") or {}).get("data")
                for part in parts:
                    value = value.get(part) if isinstance(value, dict) else None
                if isinstance(value, (int, float)) and math.isfinite(value):
                    if field != DEFAULT_GSI_FIELD or 0 <= value <= 100:
                        points.append((timestamp, int(value) if isinstance(value, bool) else value))
    return points


def read_event_clip(open_member, path, start, stop, tail_margin):
    points = []
    with open_member(path) as file, gzip.open(file, "rt", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            timestamp = float(row["lsl_timestamp"])
            if tail_margin is not None and timestamp > stop + tail_margin:
                break
            if start <= timestamp < stop:
                payload = json.loads(row["channel_values_json"])
                label = str(payload[0]) if len(payload) == 1 else json.dumps(payload, ensure_ascii=False)
                points.append((timestamp, 1, label))
    return points


def post_ica_sidecar(participant):
    stem = f"preprocessed/eeg/data/{participant}_manual_ica_removed"
    return ("timing/eeg_post_ica_recorder_primary_s.npy" if participant in (54, 56)
            else stem + "_lsl_timestamps.npy")


def read_post_ica_clip(open_member, participant, path, channels, start, stop):
    with open_member(post_ica_sidecar(participant)) as file:
        timestamps, shape = read_npy(file)
    if len(shape) != 1:
        raise ValueError("Expected a one-dimensional FIF timestamp sidecar.")
    indices = [index for index, timestamp in enumerate(timestamps) if start <= timestamp < stop]
    if not indices:
        return {channel: [] for channel in channels}
    first, last = indices[0], indices[-1] + 1
    with open_member(path) as file:
        names, _, values = read_fif_samples(file, first, last)
    if len(values) != last - first:
        raise ValueError("FIF ended before the matching timestamp interval.")
    by_channel = {}
    for name in channels:
        if name not in names:
            by_channel[name] = []
            continue
        column = names.index(name)
        by_channel[name] = [(timestamps[index], values[index - first][column] * 1e6) for index in indices
                            if math.isfinite(values[index - first][column])]
    return by_channel


def stream_catalog(open_member, members, participant, gsi_field):
    catalog = {}
    for key, (title, name, unit, channels, gap) in NUMERIC_STREAMS.items():
        path = f"{STREAM_ROOT}numeric/{name}.npz"
        if channels:
            for column, label in enumerate(channels):
                track_key = f"{key}:{label}"
                catalog[track_key] = Track(track_key, path, f"{title} · {label}", unit, gap, column)
        else:
            catalog[key] = Track(key, path, title, unit, gap)

    path = f"preprocessed/eeg/data/{participant}_manual_ica_removed_raw.fif"
    if path in members and post_ica_sidecar(participant) in members:
        with open_member(path) as file:
            names, _, _ = read_fif_samples(file, 0, 1)
        for raw_name, post_name in zip(EEG_CHANNELS, FIF_CHANNELS):
            if post_name in names:
                key = f"post-ica:{raw_name}"
                catalog[key] = Track(key, path, f"Post-ICA EEG · {raw_name}", "µV", 0.25, post_name)

    path = STREAM_ROOT + "dota2_game_state.jsonl.gz"
    title = "Dota 2 hero health" if gsi_field == DEFAULT_GSI_FIELD else f"Dota 2 · {gsi_field}"
    unit = "%" if gsi_field == DEFAULT_GSI_FIELD else "value"
    catalog["gsi"] = Track("gsi", path, title, unit)

    for path in sorted(members):
        if not path.startswith(STREAM_ROOT) or not path.endswith(".csv.gz"):
            continue
        name = PurePosixPath(path).name.removesuffix(".csv.gz")
        key = f"events:{name}"
        catalog[key] = Track(key, path, name, "event")
    return catalog


def select_tracks(catalog, requested, channel, all_streams, members):
    if all_streams:
        return [track for track in catalog.values() if track.member in members]
    if not requested:
        requested = (f"eeg:{channel}", "rr", "gsi")
    keys = []
    for selection in requested:
        matching = [key for key in catalog if key == selection or key.startswith(selection + ":")]
        if not matching:
            raise ValueError(f"Unknown track {selection!r}. Use --list-streams to see available names.")
        keys.extend(matching)
    return [catalog[key] for key in dict.fromkeys(keys)]


def load_tracks(open_member, members, participant, selected, gsi_field, match_start, start, stop):
    clock_margins = {}
    if "timing_manifest.json" in members:
        with open_member("timing_manifest.json") as file:
            prefix = f"participants/{participant}/"
            for row in json.load(file)["streams"]:
                qc = row.get("primary_qc", {})
                negative_steps, minimum_step = qc.get("negative_steps"), qc.get("min_step_s")
                path = row["release_member"].removeprefix(prefix)
                if negative_steps == 0:
                    clock_margins[path] = 0.0
                elif isinstance(negative_steps, int) and negative_steps > 0 and minimum_step is not None:
                    # Once beyond this worst-case total backward movement, later rows cannot enter the clip.
                    clock_margins[path] = negative_steps * abs(minimum_step)
    sorted_source = {path for path, margin in clock_margins.items() if margin == 0}

    by_file = {}
    for track in selected:
        if track.member in members:
            by_file.setdefault(track.member, []).append(track.channel)
    contents = {}
    for path, channels in by_file.items():
        if path.endswith(".npz"):
            contents[path] = read_numeric_clip(open_member, path, channels, start, stop, sorted_source)
        elif path.endswith(".fif"):
            contents[path] = read_post_ica_clip(open_member, participant, path, channels, start, stop)
        elif path.endswith(".jsonl.gz"):
            contents[path] = {0: read_gsi_clip(open_member, gsi_field, start, stop, clock_margins.get(path))}
        else:
            contents[path] = {0: read_event_clip(open_member, path, start, stop, clock_margins.get(path))}

    tracks = []
    for track in selected:
        rows = contents.get(track.member, {}).get(track.channel, [])
        if track.member not in members:
            note = "Stream absent in this recording."
        elif not rows:
            note = "No observations in this clip."
        else:
            note = ""
        gap = track.gap
        if any(first[0] >= second[0] for first, second in pairwise(rows)):
            rows.sort(key=lambda row: row[0])
            if gap is not None:
                gap = None
                note = "Repeated or backward timestamps. Showing observations as points."
        tracks.append({"key": track.key, "label": track.label, "unit": track.unit,
                       "gap": gap, "note": note, "samples": [[row[0] - match_start, *row[1:]] for row in rows]})
    return tracks


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LOGPLAY recording timeline</title>
<style>
  :root { color-scheme: light; font: 14px/1.4 Arial, sans-serif; color: #111; background: #fff; }
  body { max-width: 1040px; margin: 0 auto; padding: 22px 16px; }
  h1 { font-size: 21px; margin: 0 0 5px; }
  p { margin: 5px 0; }
  .muted, output { color: #444; font-size: 12px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; margin: 14px 0 8px; }
  .controls label { display: flex; gap: 6px; align-items: center; }
  input, select, button { font: inherit; accent-color: #333; }
  input[type=range] { max-width: 35vw; }
  button, select { padding: 3px 6px; background: #fff; color: #111; border: 1px solid #888; border-radius: 0; }
  button { cursor: pointer; }
  .track { border-top: 1px solid #ccc; padding: 6px 0 0; }
  .track-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 10px; }
  h2 { margin: 0; font-size: 13px; }
  canvas { display: block; width: 100%; height: 110px; touch-action: pan-y; }
  details { margin: 8px 0 12px; }
  summary { cursor: pointer; }
  #track-options { display: flex; flex-wrap: wrap; gap: 6px 14px; margin: 8px 0; }
  #track-options label { font-size: 12px; }
</style>
<main>
  <h1>LOGPLAY recording timeline</h1>
  <p id="recording"></p>
  <p class="muted" id="instructions"></p>
  <div class="controls">
    <label>View length <select id="zoom"><option value="full">Full clip</option></select></label>
    <label>View start <input id="position" type="range" aria-label="View start in seconds"></label>
    <button id="reset" type="button">Reset view</button>
    <button id="export" type="button">Download view as CSV</button>
    <output id="range"></output>
  </div>
  <details id="track-picker">
    <summary>Choose visible tracks</summary>
    <div id="track-options"></div>
    <button id="show-all" type="button">Show all tracks</button>
    <button id="hide-empty" type="button">Show tracks with observations</button>
  </details>
  <div id="tracks"></div>
  <p class="muted" id="clock"></p>
</main>
<script type="application/json" id="recording-data">__RECORDING_DATA__</script>
<script>
(() => {
"use strict";
const data = JSON.parse(document.querySelector("#recording-data").textContent);
const zoom = document.querySelector("#zoom");
const position = document.querySelector("#position");
const rangeLabel = document.querySelector("#range");
const span = data.clipStop - data.clipStart;
const left = 64;
const right = 16;
const top = 10;
let cursor = null;
let redraw = 0;

const session = data.match === null;
document.querySelector("#recording").textContent = session ?
    `Participant ${data.participant} · Experimental session` :
    `Participant ${data.participant} · Laboratory match ${data.match}`;
document.querySelector("#instructions").textContent = "All tracks share the recorder clock. " +
    `The horizontal axis shows seconds from ${session ? "the first ExperimentLauncher marker" : "match start"}.`;
document.querySelector("#clock").textContent =
    `Recorder time at 0 s: ${data.origin.toFixed(6)} s. ` +
    "Hover or tap to inspect the nearest recorded samples.";
for (const length of [60, 30, 10, 2, 0.5]) {
  if (length < span) zoom.add(new Option(`${length} s`, String(length)));
}
position.min = String(data.clipStart);
position.step = "any";
position.value = String(data.clipStart);

const common = new Set(["eeg:TP9", "rr", "gsi"]);
const hasCommon = data.tracks.some(track => common.has(track.key) && track.samples.length);
const tracks = data.tracks.map((track, index) => {
  const section = document.createElement("section");
  section.className = "track";
  const heading = document.createElement("div");
  heading.className = "track-head";
  const title = document.createElement("h2");
  title.textContent = `${track.label} (${track.unit})`;
  const readout = document.createElement("output");
  heading.append(title, readout);
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-label", `${track.label} over time`);
  section.append(heading, canvas);
  document.querySelector("#tracks").append(section);
  canvas.addEventListener("pointermove", inspect);
  canvas.addEventListener("pointerdown", inspect);
  const toggle = document.createElement("input");
  toggle.type = "checkbox";
  toggle.checked = data.tracks.length <= 8 || (hasCommon ? common.has(track.key) : index < 3);
  section.hidden = !toggle.checked;
  toggle.addEventListener("change", () => { section.hidden = !toggle.checked; scheduleDraw(); });
  const option = document.createElement("label");
  option.append(toggle, track.label);
  document.querySelector("#track-options").append(option);
  return {...track, canvas, readout, section, toggle};
});
function setVisibility(predicate) {
  for (const track of tracks) {
    track.toggle.checked = predicate(track);
    track.section.hidden = !track.toggle.checked;
  }
  scheduleDraw();
}
document.querySelector("#show-all").addEventListener("click", () => setVisibility(() => true));
document.querySelector("#hide-empty").addEventListener("click", () => setVisibility(track => track.samples.length > 0));

function bounds() {
  const length = zoom.value === "full" ? span : Number(zoom.value);
  const maxStart = Math.max(data.clipStart, data.clipStop - length);
  position.max = String(maxStart);
  position.disabled = maxStart === data.clipStart;
  const start = Math.max(data.clipStart, Math.min(maxStart, Number(position.value)));
  return [start, Math.min(data.clipStop, start + length)];
}

function inspect(event) {
  const box = event.currentTarget.getBoundingClientRect();
  const f = Math.max(0, Math.min(1, (event.clientX - box.left - left) / (box.width - left - right)));
  const [start, stop] = bounds();
  cursor = start + f * (stop - start);
  scheduleDraw();
}

function lowerBound(samples, time) {
  let start = 0;
  let stop = samples.length;
  while (start < stop) {
    const middle = (start + stop) >>> 1;
    if (samples[middle][0] < time) start = middle + 1;
    else stop = middle;
  }
  return start;
}

function drawTrack(track, start, stop, showTimeAxis) {
  const canvas = track.canvas;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const bottom = showTimeAxis ? 22 : 8;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.font = "11px Arial, sans-serif";
  const x = t => left + (t - start) / (stop - start) * (width - left - right);
  const first = lowerBound(track.samples, start);
  const last = lowerBound(track.samples, stop);

  ctx.strokeStyle = "#e2e2e2";
  ctx.fillStyle = "#444";
  for (let tick = 0; tick <= 4; tick++) {
    const time = start + tick * (stop - start) / 4;
    const px = x(time);
    ctx.beginPath();
    ctx.moveTo(px, top);
    ctx.lineTo(px, height - bottom);
    ctx.stroke();
    if (showTimeAxis) {
      ctx.textAlign = tick === 0 ? "left" : tick === 4 ? "right" : "center";
      ctx.fillText(time.toFixed(stop - start < 3 ? 2 : 1), px, height - 6);
    }
  }
  if (showTimeAxis) {
    ctx.strokeStyle = "#777";
    ctx.beginPath();
    ctx.moveTo(x(start), height - bottom);
    ctx.lineTo(x(stop), height - bottom);
    ctx.stroke();
  }
  if (first === last) {
    track.readout.textContent = track.note || "No observations in view.";
  } else {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = first; i < last; i++) {
      const value = track.samples[i][1];
      lo = Math.min(lo, value);
      hi = Math.max(hi, value);
    }
    const pad = hi === lo ? Math.max(Math.abs(lo) * 0.05, 0.01) : (hi - lo) * 0.1;
    const y = v => height - bottom - (v - lo + pad) / (hi - lo + 2 * pad) * (height - top - bottom);
    ctx.textAlign = "right";
    if (track.unit !== "event") {
      ctx.fillText(hi.toPrecision(4), left - 5, y(hi) + 4);
      if (lo !== hi) ctx.fillText(lo.toPrecision(4), left - 5, y(lo) + 4);
    }
    ctx.strokeStyle = "#222";
    ctx.fillStyle = "#222";
    ctx.beginPath();
    for (let i = first; i < last; i++) {
      const [time, value] = track.samples[i];
      const px = x(time);
      const py = y(value);
      if (track.unit === "event") ctx.fillRect(px - 1, py - 8, 2, 16);
      else if (track.gap === null || last - first === 1) ctx.fillRect(px - 1, py - 1, 2, 2);
      else if (i === first || time - track.samples[i - 1][0] > track.gap) {
        ctx.moveTo(px, py);
        ctx.fillRect(px - 1, py - 1, 2, 2);
      } else ctx.lineTo(px, py);
    }
    ctx.stroke();

    if (cursor === null || cursor < start || cursor >= stop) {
      track.readout.textContent = track.note || `${last - first} observations in view`;
    } else {
      const after = Math.min(last - 1, lowerBound(track.samples, cursor));
      const before = Math.max(first, after - 1);
      const sample = cursor - track.samples[before][0] < track.samples[after][0] - cursor ? before : after;
      const [time, value, label] = track.samples[sample];
      const delta = Math.abs(time - cursor);
      const observation = label ?? `${value.toPrecision(5)} ${track.unit}`;
      track.readout.textContent = `${observation} at ${time.toFixed(3)} s (Δ ${delta.toFixed(3)} s)`;
    }
  }
  if (cursor !== null && start <= cursor && cursor < stop) {
    ctx.strokeStyle = "#777";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x(cursor), top);
    ctx.lineTo(x(cursor), height - bottom);
    ctx.stroke();
  }
}

function scheduleDraw() {
  if (redraw) return;
  redraw = requestAnimationFrame(() => {
    redraw = 0;
    const [start, stop] = bounds();
    rangeLabel.textContent = `${start.toFixed(2)}–${stop.toFixed(2)} s` +
        (cursor !== null && start <= cursor && cursor < stop ? ` · Cursor ${cursor.toFixed(3)} s` : "");
    const visible = tracks.filter(track => track.toggle.checked);
    visible.forEach((track, index) => drawTrack(track, start, stop, index === visible.length - 1));
  });
}

zoom.addEventListener("change", scheduleDraw);
position.addEventListener("input", scheduleDraw);
document.querySelector("#reset").addEventListener("click", () => {
  zoom.value = "full";
  position.value = String(data.clipStart);
  cursor = null;
  scheduleDraw();
});
document.querySelector("#export").addEventListener("click", () => {
  const [start, stop] = bounds();
  const relative = session ? "session_time_s" : "match_time_s";
  const rows = [`participant,match,stream,unit,recorder_time_s,${relative},value`];
  const escape = value => /[",\r\n]/.test(String(value)) ? `"${String(value).replaceAll('"', '""')}"` : value;
  for (const track of tracks) {
    if (!track.toggle.checked) continue;
    const begin = lowerBound(track.samples, start);
    const end = lowerBound(track.samples, stop);
    for (let i = begin; i < end; i++) {
      const [time, value, label] = track.samples[i];
      rows.push([data.participant, data.match, track.label, track.unit, data.origin + time, time, label ?? value].map(escape).join(","));
    }
  }
  const url = URL.createObjectURL(new Blob([rows.join("\n") + "\n"], {type: "text/csv;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = `logplay_${data.participant}_${session ? "session" : "match_" + data.match}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
window.addEventListener("resize", scheduleDraw);
scheduleDraw();
})();
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("release_root", type=Path, help="Downloaded LOGPLAY release directory.")
    parser.add_argument("--participant", type=int, default=1)
    timeline = parser.add_mutually_exclusive_group()
    timeline.add_argument("--match", type=int, choices=range(1, 6), default=1)
    timeline.add_argument("--session", action="store_true", help="Use the annotated experimental session instead of a match.")
    parser.add_argument("--offset", type=float, help="Seconds from match/session start. Defaults to 300 for a match, 0 for the session.")
    parser.add_argument("--duration", type=float, default=120, help="Clip duration in seconds.")
    parser.add_argument("--eeg-channel", choices=EEG_CHANNELS, default="TP9")
    parser.add_argument("--gsi-field", default=DEFAULT_GSI_FIELD, help="Numeric field under payload.data, such as player.kills.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--track", action="append", help="Select a track or group. May be repeated. See --list-streams.")
    selection.add_argument("--all-streams", action="store_true", help="Include all channels and streams available in this recording.")
    parser.add_argument("--list-streams", action="store_true", help="List available tracks and exit.")
    parser.add_argument("--output", type=Path, default=Path("logplay_timeline.html"))
    parser.add_argument("--open", action="store_true", help="Open the generated HTML in the default browser.")
    args = parser.parse_args()
    offset = args.offset if args.offset is not None else (0 if args.session else 300)
    if not (math.isfinite(offset) and math.isfinite(args.duration) and offset >= 0 and args.duration > 0):
        parser.error("Offset must be non-negative and duration must be positive. Both must be finite.")
    if args.output.suffix.lower() != ".html":
        parser.error("The output filename must end in .html.")
    try:
        with open_recording(args.release_root, args.participant) as (open_member, members):
            catalog = stream_catalog(open_member, members, args.participant, args.gsi_field)
            if args.list_streams:
                for track in catalog.values():
                    if track.member in members:
                        print(f"{track.key:<40} {track.label} ({track.unit})")
                return
            origin, limit = (get_session_bounds(open_member) if args.session
                             else get_match_bounds(args.release_root, args.participant, args.match))
            start, stop = origin + offset, origin + offset + args.duration
            if not start < stop <= limit:
                raise ValueError(f"The clip must fit in the selected interval ({limit - origin:.1f} seconds).")
            selected = select_tracks(catalog, args.track, args.eeg_channel, args.all_streams, members)
            tracks = load_tracks(open_member, members, args.participant, selected, args.gsi_field, origin, start, stop)
    except (OSError, ValueError, BadZipFile, KeyError, struct.error) as error:
        parser.exit(1, f"Could not load recording: {error}\n")

    if not any(track["samples"] for track in tracks):
        parser.exit(1, "The selected clip contains no observations from these streams.\n")
    data = {
        "participant": args.participant, "match": None if args.session else args.match, "origin": origin,
        "clipStart": start - origin, "clipStop": stop - origin, "tracks": tracks,
    }
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    destination = args.output.resolve()
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(HTML.replace("__RECORDING_DATA__", payload), encoding="utf-8")
    except OSError as error:
        parser.exit(1, f"Could not save the HTML viewer: {error}\n")
    print(f"Saved {destination}")
    if args.open:
        try:
            opened = webbrowser.open(destination.as_uri())
        except webbrowser.Error:
            opened = False
        if not opened:
            print("Open the saved HTML file in a browser to view the timeline.", file=sys.stderr)


if __name__ == "__main__":
    main()
