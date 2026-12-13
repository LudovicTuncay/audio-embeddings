#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

LOG_DIR="$REPO_ROOT/logs/slurm"
NEVER_DIR="$LOG_DIR/never"
SYNCED_DIR="$LOG_DIR/synced"
SINCE_SPEC=""
CUTOFF_EPOCH=""
DRY_RUN=0
INCLUDE_SYNCED=0

BOLD="" RESET="" DIM="" CYAN="" GREEN="" YELLOW="" RED=""
if [[ -t 1 && -z "${NO_COLOR+x}" && "${TERM:-}" != "dumb" ]]; then
  BOLD=$'\033[1m' RESET=$'\033[0m' DIM=$'\033[2m'
  CYAN=$'\033[36m' GREEN=$'\033[32m' YELLOW=$'\033[33m' RED=$'\033[31m'
fi

section() {
  printf '\n%s── %s %s────────────────────────────────────────%s\n' "$CYAN" "$1" "$DIM" "$RESET"
}

metric() {
  printf '  %-24s %s%s%s\n' "$1" "$BOLD" "$2" "$RESET"
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage:
  uv run scripts/review_slurm_logs.sh [options]
  bash scripts/review_slurm_logs.sh [options]

Options:
  --since <window>  Only review logs modified on or after the cutoff.
                    Accepted values:
                    - relative durations such as 30m, 12h, 7d, 2w
                    - ISO timestamps such as 2026-04-14T00:00:00
  -h, --help        Show this help message.
  --dry-run        Preview logs and sync targets without prompts or changes.
  --include-synced Also review logs previously moved into logs/slurm/synced/.

By default the whole ./logs/slurm/ folder is scanned.
For WSD jobs, all stable and cooldown offline runs are discovered recursively
and synced together after one confirmation.
Every selected W&B run is retried even if it has a local .synced marker.
Use --include-synced to recover logs archived by an older, faulty W&B sync.
Press Enter to defer a run, or q to cancel before any changes are made.
Color is enabled only in terminals; set NO_COLOR to disable it.
EOF
}

strip_ansi() {
  perl -pe 's/\e\[[0-9;]*[A-Za-z]//g; s/\r$//'
}

compute_cutoff_epoch() {
  local since_spec="$1"

  python - "$since_spec" <<'PY'
from datetime import datetime, timedelta, timezone
import re
import sys

spec = sys.argv[1].strip()
match = re.fullmatch(r"(\d+)([mhdw])", spec)
if match:
    value = int(match.group(1))
    unit = match.group(2)
    delta_by_unit = {
        "m": timedelta(minutes=value),
        "h": timedelta(hours=value),
        "d": timedelta(days=value),
        "w": timedelta(weeks=value),
    }
    cutoff = datetime.now(timezone.utc) - delta_by_unit[unit]
    print(cutoff.timestamp())
    raise SystemExit(0)

normalized = spec.replace("Z", "+00:00")
try:
    cutoff = datetime.fromisoformat(normalized)
except ValueError as error:
    raise SystemExit(f"invalid --since value: {spec}") from error

if cutoff.tzinfo is None:
    cutoff = cutoff.replace(tzinfo=timezone.utc)
else:
    cutoff = cutoff.astimezone(timezone.utc)

print(cutoff.timestamp())
PY
}

collect_log_files() {
  local log_dir="$1"
  local cutoff_epoch="$2"

  python - "$log_dir" "$cutoff_epoch" "$INCLUDE_SYNCED" <<'PY'
from pathlib import Path
import sys

log_dir = Path(sys.argv[1])
cutoff_arg = sys.argv[2]
cutoff_epoch = float(cutoff_arg) if cutoff_arg else None

log_files = []
paths = list(log_dir.iterdir())
if sys.argv[3] == "1" and (log_dir / "synced").is_dir():
    paths.extend((log_dir / "synced").iterdir())
for path in paths:
    if not path.is_file() or path.suffix != ".log":
        continue
    if cutoff_epoch is not None and path.stat().st_mtime < cutoff_epoch:
        continue
    log_files.append(path)

for path in sorted(log_files):
    print(path)
PY
}

prompt_sync_decision() {
  local sync_count="${1:-1}"
  local answer=""
  local normalized_answer=""

  while true; do
    printf '  %s[s]%s Sync %s run(s)   %s[n/Enter]%s Later   %s[v]%s Never   %s[q]%s Cancel\n  › ' \
      "$GREEN" "$RESET" "$sync_count" "$DIM" "$RESET" "$YELLOW" "$RESET" "$DIM" "$RESET" >&2
    if ! read -r answer; then
      printf '\n  Input closed; leaving this log for later.\n' >&2
      echo "not_now"
      return 0
    fi
    normalized_answer="$(printf '%s' "$answer" | tr '[:upper:]' '[:lower:]')"
    case "$normalized_answer" in
      s|sync)
        echo "sync"
        return 0
        ;;
      v|never)
        echo "never"
        return 0
        ;;
      ""|n|not\ now|later|l)
        echo "not_now"
        return 0
        ;;
      q|quit)
        echo "quit"
        return 0
        ;;
      *)
        echo "Please answer with sync, never, or not now." >&2
        ;;
    esac
  done
}

parse_sync_target() {
  # Parse arguments as data; never execute a command copied from a log.
  python - "$1" <<'PY'
import shlex
import sys

command = sys.argv[1].split("wandb sync ", 1)[1].strip()
try:
    args = shlex.split(command)
except ValueError:
    raise SystemExit(1)
value_options = {"--id", "--project", "-p", "--entity", "-e", "--job-type", "--job_type"}
paths = []
skip_value = False
for arg in args:
    if skip_value:
        skip_value = False
    elif arg in value_options:
        skip_value = True
    elif not arg.startswith("-"):
        paths.append(arg)
if len(paths) != 1 or skip_value:
    raise SystemExit(1)
print(paths[0])
PY
}

archive_log() {
  local log_file="$1" destination_dir="$2" destination=""
  destination="$destination_dir/$(basename "$log_file")"
  [[ "$log_file" != "$destination" ]] || return 0
  if [[ -e "$destination" ]]; then
    printf '  ERROR: Archive already exists: %s; keeping the original log.\n' "$destination" >&2
    return 1
  fi
  mkdir -p "$destination_dir"
  mv "$log_file" "$destination"
}

wsd_root_from_sync_target() {
  local sync_target="$1"

  case "$sync_target" in
    */wsd_stable/*)
      printf '%s\n' "${sync_target%%/wsd_stable/*}"
      ;;
    */wsd_targets/*)
      printf '%s\n' "${sync_target%%/wsd_targets/*}"
      ;;
    *)
      return 1
      ;;
  esac
}

collect_sync_targets() {
  local sync_scope="$1"

  if [[ -d "$sync_scope/wsd_stable" || -d "$sync_scope/wsd_targets" ]]; then
    find "$sync_scope" -type d -name 'offline-run-*' -prune -print | sort
  else
    printf '%s\n' "$sync_scope"
  fi
}

copy_hydra_snapshot() {
  local source_dir="$1"
  local destination_dir="$2"
  local source_file=""
  local destination_file=""

  [[ -d "$source_dir" ]] || return 1
  mkdir -p "$destination_dir"
  for source_file in "$source_dir"/*; do
    [[ -f "$source_file" ]] || continue
    destination_file="$destination_dir/$(basename "$source_file")"
    if [[ ! -e "$destination_file" ]] || ! cmp -s "$source_file" "$destination_file"; then
      cp "$source_file" "$destination_file"
    fi
  done
}

prepare_wsd_sync_target() {
  local offline_run="$1"
  local wsd_root="$2"
  local wandb_dir=""
  local stage_dir=""
  local stage_hydra_dir=""

  wandb_dir="$(dirname "$offline_run")"
  stage_dir="$(dirname "$wandb_dir")"
  stage_hydra_dir="$stage_dir/.hydra"

  # New runs already contain a stage-specific snapshot. For older completed
  # runs, duplicate the root snapshot so config.yaml is still uploaded.
  if [[ ! -f "$stage_hydra_dir/config.yaml" ]]; then
    copy_hydra_snapshot "$wsd_root/.hydra" "$stage_hydra_dir" || true
  fi

  if [[ -f "$stage_hydra_dir/config.yaml" ]]; then
    copy_hydra_snapshot "$stage_hydra_dir" "$offline_run/files/.hydra"
  else
    echo "ERROR: No Hydra config found for WSD sub-run ${offline_run}; refusing to sync it." >&2
    return 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --since)
      [[ $# -ge 2 ]] || die "Missing value for --since"
      SINCE_SPEC="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --include-synced)
      INCLUDE_SYNCED=1
      shift
      ;;
    *)
      die "Unknown argument: $1"
      ;;
  esac
done

if [[ ! -d "$LOG_DIR" ]]; then
  die "Expected log directory at ./logs/slurm/"
fi

cd "$REPO_ROOT"

if [[ -n "$SINCE_SPEC" ]]; then
  if ! CUTOFF_EPOCH="$(compute_cutoff_epoch "$SINCE_SPEC" 2>/dev/null)"; then
    die "Invalid --since value: $SINCE_SPEC"
  fi
fi

declare -a log_files=()
# Collect before reading so a scanner error is not hidden by process substitution.
log_listing="$(collect_log_files "$LOG_DIR" "$CUTOFF_EPOCH")" || die "Could not scan $LOG_DIR"
while IFS= read -r log_file; do
  [[ -n "$log_file" ]] || continue
  log_files+=("$log_file")
done <<< "$log_listing"

section "SLURM RUN REVIEW"
printf '  %s%s%s\n' "$DIM" "$LOG_DIR" "$RESET"
printf '  %s logs · window: %s\n' "${#log_files[@]}" "${SINCE_SPEC:-all time}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '  Preview only — no uploads or file moves.\n'
fi

if [[ ${#log_files[@]} -eq 0 ]]; then
  if [[ -n "$SINCE_SPEC" ]]; then
    echo "No .log files to review in ./logs/slurm/ for --since ${SINCE_SPEC}."
  else
    echo "No .log files to review in ./logs/slurm/."
  fi
  exit 0
fi

declare -a never_logs=()
declare -a sync_logs=()
declare -a sync_scopes=()
declare -a sync_wsd_roots=()

reviewed_count=0
failed_count=0
syncable_count=0
queued_count=0
moved_to_never_count=0
synced_count=0
synced_wandb_count=0
sync_failed_count=0
unknown_count=0

for log_file in "${log_files[@]}"; do
  reviewed_count=$((reviewed_count + 1))

  relative_path="${log_file#$REPO_ROOT/}"
  run_name="$(basename "${log_file%.log}")"
  tail_output="$(tail -n 10 "$log_file" | strip_ansi)"

  sync_line="$(strip_ansi < "$log_file" | grep -F "wandb sync " | tail -n 1 || true)"
  syncable=0
  failed=0

  if [[ -n "$sync_line" ]]; then
    syncable=1
    syncable_count=$((syncable_count + 1))
  fi

  if grep -Eq 'srun: error:|Traceback \(most recent call last\):|Error executing job with overrides|CANCELLED.*DUE TO' "$log_file"; then
    failed=1
  fi

  if [[ "$failed" -eq 1 ]]; then
    failed_count=$((failed_count + 1))
  fi

  printf '\n  %s[%s/%s] %s%s\n' "$BOLD" "$reviewed_count" "${#log_files[@]}" "$run_name" "$RESET"
  printf '  %sLog: %s%s\n' "$DIM" "$relative_path" "$RESET"
  if [[ "$failed" -eq 1 ]]; then
    printf '  %sFAILED — inspect the log; available run data can still be synced.%s\n' "$RED" "$RESET"
    printf '%s\n' "$tail_output" | tail -n 4 | sed 's/^/    │ /'
  elif [[ "$syncable" -eq 1 ]]; then
    printf '  %sSYNC AVAILABLE%s\n' "$GREEN" "$RESET"
  else
    printf '  %sNO SYNC PATH — possibly still running or stopped before W&B finished.%s\n' "$YELLOW" "$RESET"
    unknown_count=$((unknown_count + 1))
  fi

  if [[ "$syncable" -eq 0 ]]; then
    continue
  fi

  if ! sync_target="$(parse_sync_target "$sync_line")"; then
    printf '  Could not parse the sync command; leaving this log in place.\n' >&2
    continue
  fi
  sync_scope="$sync_target"
  wsd_root="$(wsd_root_from_sync_target "$sync_target" || true)"
  sync_target_count=1
  if [[ -n "$wsd_root" && -d "$wsd_root" ]]; then
    sync_scope="$wsd_root"
    sync_target_count=0
    while IFS= read -r discovered_target; do
      [[ -n "$discovered_target" ]] || continue
      sync_target_count=$((sync_target_count + 1))
    done < <(collect_sync_targets "$sync_scope")
    printf '  WSD stages: %s W&B sub-runs\n' "$sync_target_count"
  fi
  printf '  Target: %s\n' "$sync_scope"
  [[ "$DRY_RUN" -eq 0 ]] || continue
  decision="$(prompt_sync_decision "$sync_target_count")"

  case "$decision" in
    sync)
      sync_logs+=("$log_file")
      sync_scopes+=("$sync_scope")
      sync_wsd_roots+=("$wsd_root")
      queued_count=$((queued_count + 1))
      ;;
    never)
      never_logs+=("$log_file")
      ;;
    not_now)
      :
      ;;
    quit)
      printf '\nReview cancelled; no uploads or file moves were made.\n'
      exit 0
      ;;
  esac
done

if [[ ${#never_logs[@]} -gt 0 ]]; then
  mkdir -p "$NEVER_DIR"
  for log_file in "${never_logs[@]}"; do
    if archive_log "$log_file" "$NEVER_DIR"; then
      moved_to_never_count=$((moved_to_never_count + 1))
    fi
  done
fi

if [[ ${#sync_logs[@]} -gt 0 ]]; then
  mkdir -p "$SYNCED_DIR"
  section "UPLOAD QUEUE"
  for index in "${!sync_logs[@]}"; do
    log_file="${sync_logs[$index]}"
    sync_scope="${sync_scopes[$index]}"
    wsd_root="${sync_wsd_roots[$index]}"
    run_name="$(basename "${log_file%.log}")"
    sync_succeeded=1
    attempted_count=0

    printf '\n  %s[%s/%s] Syncing %s%s\n' "$BOLD" "$((index + 1))" "${#sync_logs[@]}" "$run_name" "$RESET"
    while IFS= read -r sync_target; do
      [[ -n "$sync_target" ]] || continue
      attempted_count=$((attempted_count + 1))
      if [[ ! -d "$sync_target" ]]; then
        printf '  ERROR: Run directory not found: %s\n' "$sync_target" >&2
        sync_succeeded=0
        continue
      fi
      if [[ -z "$(find "$sync_target" -maxdepth 1 -type f -name '*.wandb' -size +0c -print -quit)" ]]; then
        printf '  ERROR: No nonempty .wandb file in %s; keeping the log.\n' "$sync_target" >&2
        sync_succeeded=0
        continue
      fi
      if [[ -n "$wsd_root" ]]; then
        if ! prepare_wsd_sync_target "$sync_target" "$wsd_root"; then
          sync_succeeded=0
          continue
        fi
      fi
      # Older W&B versions could create .synced markers even after a failed upload.
      # stdin belongs to the reviewer, never to nested W&B prompts.
      if uv run wandb sync --include-synced --yes "$sync_target" < /dev/null; then
        synced_wandb_count=$((synced_wandb_count + 1))
      else
        sync_succeeded=0
      fi
    done < <(collect_sync_targets "$sync_scope")

    if [[ "$sync_succeeded" -eq 1 && "$attempted_count" -gt 0 ]] && archive_log "$log_file" "$SYNCED_DIR"; then
      synced_count=$((synced_count + 1))
      printf '  %sSYNCED — log archived.%s\n' "$GREEN" "$RESET"
    else
      echo "Failed to sync ${run_name}. Leaving ${log_file#$REPO_ROOT/} in place."
      sync_failed_count=$((sync_failed_count + 1))
    fi
  done
fi

section "REVIEW COMPLETE"
metric "Reviewed:" "$reviewed_count"
metric "Failed jobs:" "$failed_count"
metric "No sync path:" "$unknown_count"
metric "Syncable:" "$syncable_count"
metric "Queued for sync:" "$queued_count"
metric "Moved to never:" "$moved_to_never_count"
metric "Synced:" "$synced_count"
metric "W&B runs synced:" "$synced_wandb_count"
metric "Sync failures:" "$sync_failed_count"
printf '\n'
if [[ "$sync_failed_count" -gt 0 ]]; then
  exit 1
fi
