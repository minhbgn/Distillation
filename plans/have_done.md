# FYP Progress Log

**Purpose:** Brief weekly index pointing to detailed records. This is the map, not the journal.
**Last updated:** 2026-08-21

---

## Phase 1: Literature Review & Baseline Selection (Weeks 1-2) — COMPLETE

### Week 1 (Aug 14-17): Project Kickoff & Literature Survey

- Created full 45-week project plan → [1_initialization_plan.md](1_initialization_plan.md)
- Defined methodology: survey → select ONE baseline → reproduce → extend
- Established hardware: 4xA100 (40GB), 1xV100 (32GB). Target: 7-8B teacher → 0.5-2B student
- Skimmed KD surveys, evaluated 4 Tier 1 + skimmed 4 Tier 2 candidates → [reading_log.md](../literature_review/reading_log.md)
- Completed comparison table → [todo_plan.md Section G](todo_plan.md#g-comparison-table)
- Hardware-constrained search for 4xA100-compatible papers → [hardware_constrained_candidates.md](../literature_review/hardware_constrained_candidates.md)

**Key decisions:**
| Decision | Date | Rationale |
|----------|------|-----------|
| LLaVA-MoD eliminated | Aug 17 | Requires 16 GPUs, OOM on 4 GPUs per Issues page |
| LLaVA-KD deprioritized | Aug 17 | Training code references local paths not in repo; 13 open issues |

### Week 2 (Aug 18-20): Baseline Selection

- GRACE selected as baseline after PhD candidate discussion → [meeting notes](../meetings/2026-08-20.md)
- Created reproduction plan → [2_reproduction_plan.md](2_reproduction_plan.md)

---

## Phase 2: GRACE Analysis & Reproduction (Weeks 2+) — IN PROGRESS

### Week 2 (Aug 21-27): GRACE Deep Analysis & Setup

Current tasks tracked in → [todo_plan.md Section 2.1-2.4](todo_plan.md#-current-focus-week-2-aug-21-27)

- [ ] GRACE paper deep analysis (both KD and QAT paths) → notes in [deep_reads/grace.md](../literature_review/deep_reads/grace.md)
- [ ] Codebase understanding — map code to paper equations
- [ ] Environment setup & smoke test on 4xA100
- [ ] Gap analysis & takeaways

---

## File Index

| File | Purpose |
|------|---------|
| **Plans** ||
| [1_initialization_plan.md](1_initialization_plan.md) | Full 45-week project plan, phases, hour budgets |
| [2_reproduction_plan.md](2_reproduction_plan.md) | GRACE technical analysis + step-by-step reproduction guide |
| [todo_plan.md](todo_plan.md) | Active task list + comparison table |
| [have_done.md](have_done.md) | This file — weekly progress index |
| **Literature** ||
| [reading_log.md](../literature_review/reading_log.md) | Master list of all papers read/skimmed |
| [candidate_papers.md](../literature_review/candidate_papers.md) | Initial Tier 1-4 paper survey |
| [hardware_constrained_candidates.md](../literature_review/hardware_constrained_candidates.md) | 4xA100 feasibility search |
| [deep_reads/grace.md](../literature_review/deep_reads/grace.md) | Detailed GRACE paper notes |
| **Meetings** ||
| [2026-08-20.md](../meetings/2026-08-20.md) | PhD candidate discussion — GRACE selection |
| **Experiments** ||
| [experiments/log.md](../experiments/log.md) | Chronological experiment journal (empty, starts Week 2-3) |
