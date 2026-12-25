# 🚀 Agent Kit - Start Here

This repository carries an Agent Kit for Claude Code in `.claude/`. It was converted from an Antigravity Kit; `README.md` lists what changed, what was dropped and what to watch out for.

---

## How it works

- `CLAUDE.md` is loaded by Claude Code at the start of every session. It tells Claude to classify your request, pick a specialist agent from `agents/`, announce it, and ask clarifying questions before larger tasks.
- `agents/` holds 15 specialist agents (orchestrator, project-planner, frontend-specialist, backend-specialist, security-auditor, debugger, test-engineer, ...). Run `/agents` to list them, or ask for one by name.
- `skills/` holds domain knowledge that agents load on demand.
- `commands/` holds the slash commands below.
- `core/`, `.shared/` and `scripts/` hold the personality, shared standards and validation scripts that the rules refer to.

### Example

```
You: Create a login page

Claude: 🤖 Applying knowledge of @frontend-specialist...

Before I start, a few questions:
1. OAuth or email and password?
2. Do you need 2FA?
3. Is dark mode required?
```

---

## Slash commands

| Command | Use it to |
| --- | --- |
| `/brainstorm` | Explore ideas and options before coding |
| `/create` | Start a new project or feature (App Builder) |
| `/debug` | Investigate and fix a problem step by step |
| `/deploy` | Run production deployment and safety checks |
| `/enhance` | Update or extend an existing app |
| `/orchestrate` | Coordinate several agents on a complex task |
| `/plan` | Plan and break a task down with `project-planner` |
| `/preview` | Start or stop a local preview server |
| `/status` | Show project status and agent progress |
| `/test` | Generate and run tests |
| `/ui-ux-pro-max` | Design UI/UX with the design-system search |

---

## Check that it works

1. Run `/memory`: `.claude/CLAUDE.md` should be in the list of loaded files.
2. Run `/agents`: the kit's agents should be listed as project agents.
3. Ask for something small, for example "Create a button component". Claude should name the agent it uses and ask a few questions first.

If Claude ignores the rules, ask it to "read `.claude/CLAUDE.md` and follow it".

---

## Good to know

- The Socratic Gate makes Claude ask questions before acting. If that is too much for a repository, edit that section of `CLAUDE.md`.
- Several skill scripts are demo stubs that print fixed results. Do not trust their output; the list is in `README.md`.
- Where the repository has its own `CLAUDE.md`, its project-specific instructions take precedence over these generic rules.
