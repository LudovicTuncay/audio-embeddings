# YT-Temporal-180M production WebDataset

The production converter creates mono 16 kHz PCM16 WAV samples in approximately
1 GiB WebDataset tar shards. It uses:

- 96 single-threaded FFmpeg workers on the 48-core `compil_h100` node;
- a 100,000-WAV streaming pre-shard shuffle buffer (approximately 29.81 GiB);
- four deterministic, disjoint source-video partitions;
- atomic resume checkpoints every 65,536 source videos;
- a 25% active-window requirement at -50 dBFS;
- complete 10-second chunks only.

The source JSON metadata is not used. Output keys have the form
`<YT-id>_<N>of<M>`.

## Submit each Slurm job separately

Each job requests the complete 48-core `compil_h100` node for at most 10 hours
and processes one deterministic partition. Submit part 0 first:

```bash
cd /path/to/audio-embeddings
mkdir -p logs/slurm
sbatch --job-name=yt180m-wds-p0 slurm_scripts/yt180m_webdataset.slurm 0
```

After it finishes, submit part 1:

```bash
sbatch --job-name=yt180m-wds-p1 slurm_scripts/yt180m_webdataset.slurm 1
```

Then submit parts 2 and 3 in the same way:

```bash
sbatch --job-name=yt180m-wds-p2 slurm_scripts/yt180m_webdataset.slurm 2
sbatch --job-name=yt180m-wds-p3 slurm_scripts/yt180m_webdataset.slurm 3
```

These are independent submissions; the script does not automatically queue or
launch another part. Do not submit multiple parts concurrently on the single
`compil_h100` node.

Logs are written to `logs/slurm/<job-name>-<job-id>.log`. Monitor a submitted
part with:

```bash
squeue -u "$USER" --name=yt180m-wds-p0
tail -f logs/slurm/yt180m-wds-p0-<job-id>.log
```

The production converter uses a single base `tqdm` bar configured for
non-interactive output. It updates at most every 10 seconds and includes total
video progress, current batch, realtime factor, average CPU use, written WAVs,
shuffle-buffer occupancy, read/write rates, and cumulative read/write volume.
Rich live rendering is not used in the batch conversion path.

The default output is:

```text
$SCRATCH/YT-Temporal-180M-webdataset/production-16k-pcm-v1
```

To select another output root at submission time:

```bash
YT180M_OUTPUT="$SCRATCH/my-output" \
    sbatch --export=ALL,YT180M_OUTPUT \
    slurm_scripts/yt180m_webdataset.slurm 0
```

If a job reaches its time limit or otherwise fails, submit only that
part again; completed batches will be skipped:

```bash
sbatch --job-name=yt180m-wds-p<part-index> \
    slurm_scripts/yt180m_webdataset.slurm <part-index>
```

## Run the four parts

For a manual alternative, run the parts sequentially from the repository root
inside the authorized `compil_h100` allocation. All commands must use the same
output root and arguments:

```bash
module load ffmpeg/8.1

YT180M_OUTPUT="$SCRATCH/YT-Temporal-180M-webdataset/production-16k-pcm-v1"

.venv/bin/python -u scripts/create_yt180m_webdataset.py \
    --dataset-root /path/to/datasets/YT-Temporal-180M \
    --output-root "$YT180M_OUTPUT" \
    --num-parts 4 \
    --part-index 0
```

After part 0 completes, run part 1:

```bash
.venv/bin/python -u scripts/create_yt180m_webdataset.py \
    --dataset-root /path/to/datasets/YT-Temporal-180M \
    --output-root "$YT180M_OUTPUT" \
    --num-parts 4 \
    --part-index 1
```

Then run part 2:

```bash
.venv/bin/python -u scripts/create_yt180m_webdataset.py \
    --dataset-root /path/to/datasets/YT-Temporal-180M \
    --output-root "$YT180M_OUTPUT" \
    --num-parts 4 \
    --part-index 2
```

Finally, run part 3:

```bash
.venv/bin/python -u scripts/create_yt180m_webdataset.py \
    --dataset-root /path/to/datasets/YT-Temporal-180M \
    --output-root "$YT180M_OUTPUT" \
    --num-parts 4 \
    --part-index 3
```

Do not run multiple 96-worker parts simultaneously on the same 48-core node.

## Resume behavior

If a process is interrupted, rerun the exact same command. The converter:

1. checks that the immutable dataset configuration still matches;
2. validates every completed batch marker and shard size;
3. skips completed atomic batch directories;
4. removes only the hidden incomplete directory for the interrupted batch;
5. recomputes that batch and continues.

A completed batch is never overwritten. Changing the sample rate, silence
settings, FFmpeg version, partition count, shuffle size, batch size, worker
count, or source manifest is rejected for an existing output root.

Each 65,536-video checkpoint is expected to represent roughly 35 minutes of
conversion and around 600 GiB of output, based on the benchmark averages. The
100,000-WAV buffer is drained at each checkpoint. The observed 28-34 second
drain implies approximately 1-2% checkpoint overhead while limiting work lost
after an interruption.

## Output layout

```text
production-16k-pcm-v1/
├── dataset-config.json
├── source-videos.txt
├── part-00000-of-00004/
│   ├── _SUCCESS.json
│   └── batch-000000/
│       ├── batch.json
│       ├── failures.jsonl
│       └── shard-*.tar
├── part-00001-of-00004/
│   └── ...
├── part-00002-of-00004/
│   └── ...
├── part-00003-of-00004/
│   └── ...
├── shards.txt
└── _SUCCESS.json
```

`source-videos.txt` is built atomically on the first invocation and shared by
all four parts. A batch directory becomes visible only after all its tar files
are closed and its completion marker is written.

After all four parts complete, the final invocation creates:

- `shards.txt`: the absolute path of every completed tar shard;
- `_SUCCESS.json`: total videos, failures, WAVs, audio hours, bytes, and shards.

Before all four part-level `_SUCCESS.json` files exist, the root shard manifest
is deliberately not created.

Failed source videos are recorded in each batch's `failures.jsonl` and
contribute no samples. The converter does not reread all completed tar payloads
after writing because doing so would add a full extra pass over approximately
26 TiB; resumability instead validates the atomic marker and recorded file size.
