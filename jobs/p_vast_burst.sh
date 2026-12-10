# u/claude/vast_burst: Reusable Vast.ai cloud-burst runner on permanent xandros `vast` Windmill/broker/Grafana slot
set -uo pipefail
machine_json="${1:-/home/roger/src/looper/vast/machines/rtx5090_4x.json}"
job_script="${2:-/home/roger/src/looper/vast/jobs/qwen35_9b_bf16_6suites.sh}"
pull_dir="${3:-/srv/lab/results/vast/q35_9b_bf16_gates_p45}"
offer_id="${4:-0}"
attach_instance_id="${5:-0}"
max_hours="${6:-32}"
destroy_on_exit="${7:-true}"
dry_run="${8:-true}"

. ~/lab-jobs/lib/labjob.sh
labjob_begin "$machine_json" "$job_script" "$pull_dir" "$offer_id" "$attach_instance_id" "$max_hours" "$destroy_on_exit" "$dry_run"
d=$(labjob_dir)
labjob_code "looper" "$HOME/src/looper"
labjob_file machine_json "$machine_json"
labjob_file job_script "$job_script"

args=(
  --machine-json "$machine_json"
  --job-script "$job_script"
  --pull-dir "$pull_dir"
  --offer-id "$offer_id"
  --attach-instance-id "$attach_instance_id"
  --max-hours "$max_hours"
  --meta-out "$d/vast_meta.json"
)
[ "$destroy_on_exit" = "true" ] && args+=(--destroy-on-exit) || args+=(--no-destroy-on-exit)
[ "$dry_run" = "true" ] && args+=(--dry-run)

# Acquire the broker's `vast` task slot on xandros CPU so card status & Grafana's `vast/cloud` slot track this burst live
labjob_run card run --task vast --max-wait 60m -- python3 "$HOME/src/looper/vast/vast_burst.py" "${args[@]}" > "$d/vast.log" 2>&1
rc=$?
labjob_note summary "exit=$rc; $(tail -n 10 "$d/vast.log" | tr '\n' '; ' | cut -c1-1600)"
labjob_end
exit "$rc"
