# Reusable Windmill Vast.ai Cloud-Burst Template

Zero-friction, zero-dependency (pure Python 3 stdlib) cloud bursting from Windmill (`u/claude/p_vast_burst`) onto Vast.ai on-demand GPU nodes, with:
- **`dry_run=true` default** (validates inputs and queries live matching offers + cost ceiling without renting anything)
- **Periodic `rsync` every 5 minutes** of `/workspace/results/` back to local storage (plus auto-resume on restart!)
- **Guaranteed `try / finally` + `SIGTERM`/`SIGINT` cleanup**: final result pull + automatic `DELETE /api/v0/instances/{id}/` so cancelled or failed jobs never leak billing
- **Hard `max_hours` billing ceiling**

---

## One-Time Setup

1. **Register the dedicated no-password SSH public key on Vast.ai** (`Account → SSH Keys`):
   - Private/public keypair lives at `~/.ssh/id_ed25519_vast` (synced on both `14600KF + RTX 4070 Ti` and `1920X + R9700`).
2. **Save your Vast.ai API key** (never inside the repository!):
   ```bash
   mkdir -p ~/.config/vast && chmod 700 ~/.config/vast
   printf '%s\n' 'YOUR_VAST_API_KEY' > ~/.config/vast/api_key
   chmod 600 ~/.config/vast/api_key
   ```
   *(Place on the `1920X + R9700` host where `u/claude/p_vast_burst` runs.)*

---

## Layout

```text
vast/
├── vast_burst.py                     # Pure-stdlib Vast API v0 orchestrator (rent/sync/run/destroy)
├── machines/
│   └── rtx5090_4x.json               # Machine spec: 4x RTX 5090 (on-demand, verified, CUDA >= 12.8)
└── jobs/
    └── qwen35_9b_bf16_6suites.sh     # Remote job: build CUDA runtime, pull BF16 from HF, run 6 suites across all GPUs
```

Windmill entrypoint: `u/claude/p_vast_burst` ([p_vast_burst.sh](../jobs/p_vast_burst.sh)).

---

## Running a Burst Job

### 1. Dry Run First (Recommended — Zero Billing)
Run `u/claude/p_vast_burst` in Windmill with `dry_run=true` (the default):
- Checks local `machine_json`, `job_script`, `upload_paths`, and SSH key.
- Queries live matching Vast offers and prints hourly cost + `max_hours` ceiling.

### 2. Live Launch
Set `dry_run=false` (and optionally `offer_id=63283181` to pin a specific offer from Vast UI, or `attach_instance_id=<id>` if you already rented one manually).

### 3. Reusing for Future Projects (e.g., Olmicro-2.7B Bicameral v3 Training)
1. Drop a new machine spec JSON in `vast/machines/` (or reuse `rtx5090_4x.json`).
2. Drop a new remote script in `vast/jobs/` reading inputs from `$IN_DIR` and writing outputs to `$RESULTS_DIR`.
3. Trigger `u/claude/p_vast_burst` with the new paths — no Windmill changes needed!
