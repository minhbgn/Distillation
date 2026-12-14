# Joint 002 ntfy monitor

The [monitor](watch_postquant.py) follows the joint controller on Linux under the same login. It can start before or during a run once the video gate exists. Keep the watcher in its own tmux session. It allocates no GPUs and never signals, restarts or modifies evaluation processes. It reads worker status and log tails locally and uses the existing completion validator. Its state is separate from the matrix, under `outputs/postquant_joint_002/health_monitor/`.

Subscribe to `fyp-process-health` in ntfy on `https://ntfy.sh`. Treat the topic as public unless access is restricted. The watcher sends the exact success body `finished work with no errors` once all 48 completions verify. An incomplete exit generates one high-priority alert with the completion count, relevant worker and GPU, exit code or signal when recorded, and a filtered error excerpt when available. The excerpt keeps traceback filenames and line numbers, exception types and recognized error phrases. Raw logs, prompts, predictions, absolute paths and credentials stay on the server. If the controller fails before starting a worker, the terminal may be the only source of details. An optional `--controller-log PATH` reads a dedicated existing controller log for the same invocation.

## Git synchronization and restart

The script and tests belong to the parent repository. The monitor imports the pinned GRACE completion validator. The monitor does not enter the experiment's source hashes.

### 1. Review and publish locally

From the local Distillation root, review only the three monitor files for this handoff. Keep unrelated changes unstaged. With commit and synchronization approval, run the commands below. Review each preview before applying. Stop on divergence, conflicts, partial sync or unexpected changes to the GRACE or LLMC revisions.

```bash
git status -sb
git submodule status
git add -- scripts/watch_postquant.py scripts/test_watch_postquant.py scripts/README_watch_postquant.md
git diff --cached --check
git diff --cached
```

```bash
git commit --only -m "Monitor joint evaluation exits and silent resumes with ntfy" -- \
  scripts/watch_postquant.py scripts/test_watch_postquant.py scripts/README_watch_postquant.md
bash scripts/sync_push.sh
```

```bash
bash scripts/sync_push.sh --apply
```

### 2. Pause before pulling on the GPU server

Let the current budget end naturally or press **Ctrl-C once** in the evaluation controller terminal. Wait for shutdown, including worker and GPU reservation cleanup. A controlled stop during dispatch exits with code 130. Avoid SIGKILL. A forced stop can leave worker processes holding the output lock. Do not pull while any dependent jobs are running.

```bash
cd /raid/bgnminh/Distillation
nvidia-smi
git status -sb
git submodule status
bash scripts/sync_pull.sh
```

For a monitor-only change both child revisions should stay fixed. The original joint 002 gate used GRACE `9f3650a`. After reviewing the preview, apply the parent update and verify the existing run in the same GRACE environment.

```bash
bash scripts/sync_pull.sh --apply
git submodule status
git -C reproduction/GRACE status -sb
(cd reproduction/GRACE && python evaluation/runners/run_postquant_images.py check --with-video)
```

If the protocol or gate check fails, preserve the output and investigate before resuming. No new gate or output directory is needed for the monitor.

### 3. Start the monitor and resume

From the server's Distillation root in the GRACE environment, start the watcher in a separate tmux session.

```bash
cd /raid/bgnminh/Distillation
tmux new-session -d -s fyp-process-health -c "$PWD" \
  "$(command -v python)" -B -u "$PWD/scripts/watch_postquant.py"
tmux capture-pane -pt fyp-process-health
```

Use the original output and the remaining approved wall budget for this invocation. Replace the example GPU indices with the available idle devices. The controller verifies completed cells, restores saved questions, and can repeat the in-flight question and its profiles on each interrupted worker.

```bash
cd /raid/bgnminh/Distillation/reproduction/GRACE
python evaluation/runners/run_postquant_images.py run --with-video \
  --gpus 0,1,2,4 --budget-hours "${REMAINING_HOURS:?Set remaining approved hours}"
```

From another server shell, check the watcher and queue after five seconds.

```bash
tmux capture-pane -pt fyp-process-health
cd /raid/bgnminh/Distillation/reproduction/GRACE
python evaluation/runners/run_postquant_images.py status --with-video
```

Look for `Following controller` and its PID. A waiting message means the watcher has yet to observe a matching run. For a custom joint output, pass the same absolute `--output PATH` to both programs. To stop only the watcher use `tmux kill-session -t fyp-process-health`.

### Attaching without a pull

If the parent already contains the script, start the watcher at any point during the run. The earlier SCP destination `~/watch_postquant_joint_002.py` is outside the Distillation checkout and does not change Git state. A standalone copy can run from either the Distillation or GRACE working directory. Avoid copying a file directly over a tracked path or to a path Git will add on the next pull. Local changes or an untracked file there can block the update.

### Notification policy

- A five-second poll checks the joint run command, checkout, output directory, PID and Linux process start time. Worker changes, ordinary progress, warnings, successful individual cells and startup produce no messages.
- When the controller disappears, the monitor waits 120 seconds. A replacement controller for that output suppresses the pending alert even if its GPU count changes. Set `--grace-seconds 300` for a longer restart window or `--grace-seconds 0` for immediate checking.
- A budget stop or Ctrl-C that outlasts the window produces an incomplete-run alert. The watcher stays available for later resumes. It exits after verified success. The controller's own exit code is generally unavailable to an attached observer. Full verification can take time to reread hashes.
- `--dry-run` prints locally with independent state. An optional `NTFY_TOKEN` is read from the watcher's environment. Network errors retry while the controller is absent. Confirmed notifications are persisted. An ambiguous network timeout could still result in duplicate delivery.
- A live but stalled job produces no notification. A controller that starts and exits between polls can be missed. The monitor cannot send while the host is down. Restart the watcher after a reboot to check a previously observed controller.

Local verification uses `python3 -B -m unittest discover -s scripts -p test_watch_postquant.py -v` from the Distillation root. Tests use synthetic records, local CPU processes and mocked ntfy requests.
