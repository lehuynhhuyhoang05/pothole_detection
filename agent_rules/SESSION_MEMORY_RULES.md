# Session Memory Rules

This file defines how an AI Agent should keep continuity across work sessions.

## 1. Memory File

Use this file as live project memory:

```text
agent_rules/SESSION_STATE.md
```

The agent must read it at the beginning of every session and update it at the end of every session.

## 2. What To Record

Record only information useful for continuing work:

- Current phase.
- Completed tasks.
- In-progress tasks.
- Blockers.
- Changed files.
- Important commands that worked.
- Important commands that failed.
- Dataset location and format.
- Current config choices.
- Metric results already produced.
- Next exact actions.

Do not record vague motivational notes.

## 3. Update Timing

Update `SESSION_STATE.md`:

- after creating project scaffold,
- after dataset conversion works,
- after each major module is implemented,
- after each experiment/sweep is run,
- before ending a session,
- after any user instruction changes the project direction.

## 4. Required Session Closeout Format

At the end of a session, write:

```markdown
## Last Updated
YYYY-MM-DD HH:mm local time

## Current Phase
...

## Completed
- ...

## In Progress
- ...

## Blockers
- ...

## Changed Files
- ...

## Commands Verified
```text
...
```

## Latest Results
- ...

## Next Actions
1. ...
2. ...
3. ...
```

## 5. Session Startup Checklist

At the start of a new session:

1. Read `pothole_detection_spec_1.md`.
2. Read `agent_rules/SESSION_STATE.md`.
3. Read `agent_rules/IMPLEMENTATION_PLAN.md`.
4. Check current repo files with `rg --files`.
5. Continue from `Next Actions`, unless the user gives a newer priority.

## 6. Conflict Rule

Priority order:

1. Latest explicit user instruction.
2. `pothole_detection_spec_1.md`.
3. `agent_rules/AI_AGENT_RULES.md`.
4. `agent_rules/IMPLEMENTATION_PLAN.md`.
5. `agent_rules/SESSION_STATE.md`.

If a conflict changes scope, update the memory file with the decision.

