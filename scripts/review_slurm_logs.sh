#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

LOG_DIR="$REPO_ROOT/logs/slurm"
NEVER_DIR="$LOG_DIR/never"
SYNCED_DIR="$LOG_DIR/synced"
SINCE_SPEC=""
CUTOFF_EPOCH=""

die() {
  echo "ERROR: $*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage:
  uv run scripts/review_slurm_logs.sh [--since <window>]
  bash scripts/review_slurm_logs.sh [--since <window>]

Options:
  --since <window>  Only review logs modified on or after the cutoff.
                    Accepted values:
                    - relative durations such as 30m, 12h, 7d, 2w
                    - ISO timestamps such as 2026-04-14T00:00:00
  -h, --help        Show this help message.

By default the whole ./logs/slurm/ folder is scanned.
For WSD jobs, all stable and cooldown offline runs are discovered recursively
and synced together after one confirmation.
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

  python - "$log_dir" "$cutoff_epoch" <<'PY'
from pathlib import Path
import sys

log_dir = Path(sys.argv[1])
cutoff_arg = sys.argv[2]
cutoff_epoch = float(cutoff_arg) if cutoff_arg else None

log_files = []
for path in log_dir.iterdir():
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
  local run_name="$1"
  local sync_count="${2:-1}"
  local answer=""
  local normalized_answer=""

  while true; do
    if [[ "$sync_count" -gt 1 ]]; then
      read -r -p "Sync run ${run_name} (${sync_count} W&B sub-runs)? [s]ync/[v]never/[n]ot now: " answer
    else
      read -r -p "Sync run ${run_name}? [s]ync/[v]never/[n]ot now: " answer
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
      n|not\ now|later|l)
        echo "not_now"
        return 0
        ;;
      *)
        echo "Please answer with sync, never, or not now." >&2
        ;;
    esac
  done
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
while IFS= read -r log_file; do
  log_files+=("$log_file")
done < <(collect_log_files "$LOG_DIR" "$CUTOFF_EPOCH")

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

for log_file in "${log_files[@]}"; do
  reviewed_count=$((reviewed_count + 1))

  relative_path="${log_file#$REPO_ROOT/}"
  run_name="$(basename "${log_file%.log}")"
  tail_output="$(tail -n 10 "$log_file" | strip_ansi)"

  sync_line="$(printf '%s\n' "$tail_output" | grep -F "wandb sync " | tail -n 1 || true)"
  syncable=0
  failed=0

  if [[ -n "$sync_line" ]]; then
    syncable=1
    syncable_count=$((syncable_count + 1))
  else
    failed=1
  fi

  if printf '%s\n' "$tail_output" | grep -Fq "srun: error:"; then
    failed=1
  fi

  if [[ "$failed" -eq 1 ]]; then
    failed_count=$((failed_count + 1))
    echo "run ${run_name} failed. Check the logs at ${relative_path}"
  fi

  if [[ "$syncable" -eq 0 ]]; then
    continue
  fi

  sync_target="${sync_line#*wandb sync }"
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
    echo "Detected WSD run ${run_name} with ${sync_target_count} W&B sub-runs."
  fi
  decision="$(prompt_sync_decision "$run_name" "$sync_target_count")"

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
  esac
done

if [[ ${#never_logs[@]} -gt 0 ]]; then
  mkdir -p "$NEVER_DIR"
  for log_file in "${never_logs[@]}"; do
    mv "$log_file" "$NEVER_DIR/"
    moved_to_never_count=$((moved_to_never_count + 1))
  done
fi

if [[ ${#sync_logs[@]} -gt 0 ]]; then
  mkdir -p "$SYNCED_DIR"
  for index in "${!sync_logs[@]}"; do
    log_file="${sync_logs[$index]}"
    sync_scope="${sync_scopes[$index]}"
    wsd_root="${sync_wsd_roots[$index]}"
    run_name="$(basename "${log_file%.log}")"
    sync_succeeded=1

    echo "Syncing ${run_name}..."
    while IFS= read -r sync_target; do
      [[ -n "$sync_target" ]] || continue
      if [[ -n "$wsd_root" ]]; then
        if ! prepare_wsd_sync_target "$sync_target" "$wsd_root"; then
          sync_succeeded=0
          continue
        fi
      fi
      if uv run wandb sync "$sync_target"; then
        synced_wandb_count=$((synced_wandb_count + 1))
      else
        sync_succeeded=0
      fi
    done < <(collect_sync_targets "$sync_scope")

    if [[ "$sync_succeeded" -eq 1 ]]; then
      mv "$log_file" "$SYNCED_DIR/"
      synced_count=$((synced_count + 1))
    else
      echo "Failed to sync ${run_name}. Leaving ${log_file#$REPO_ROOT/} in place."
      sync_failed_count=$((sync_failed_count + 1))
    fi
  done
fi

cat <<EOF
Review complete.
Reviewed: ${reviewed_count}
Failed: ${failed_count}
Syncable: ${syncable_count}
Queued for sync: ${queued_count}
Moved to never: ${moved_to_never_count}
Synced: ${synced_count}
W&B runs synced: ${synced_wandb_count}
Sync failures: ${sync_failed_count}
EOF
