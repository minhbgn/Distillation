# Experiment Log

**Purpose:** Chronological record of every experiment run. Each entry captures hypothesis, config, result, and next step.
**Naming:** EXP-001, EXP-002, etc. Reference these IDs in meeting notes and thesis drafts.

---

## Template

Copy this for each new experiment:

```
## EXP-XXX: [short description]
- **Date:** YYYY-MM-DD
- **Config:** configs/expXXX.yaml (or inline if simple)
- **Hypothesis:** What you expect to happen and why
- **Setup:** Model pair, batch size, GPUs, ZeRO stage, any memory-saving techniques
- **How to run:** Which file to execute, which config file/data file to wire up
- **Result:** What actually happened (metrics, OOM, training time, etc.)
- **Analysis:** Why this happened, what it means
- **Next:** What to try based on this result
```

---

## Experiments

(No experiments yet — first entry will be the GRACE smoke test in Week 2-3.)
