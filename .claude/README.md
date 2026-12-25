# .claude: Agent Kit for Claude Code

This folder is a Claude Code setup converted from an **Antigravity Kit** (the `.agent/` layout used by Google Antigravity). Claude Code picks it up when it is started inside this repository. A short tour is in `START_HERE.md`.

| Path | Content | How Claude Code uses it |
| --- | --- | --- |
| `CLAUDE.md` | Global rules (was `rules/GEMINI.md`) | Project instructions, loaded at the start of each session |
| `agents/` | 15 specialist agents | Project subagents (list them with `/agents`) |
| `skills/` | 29 skills: 19 top-level folders, plus 10 sub-skills inside `game-development/` | Project skills (the top-level folders) |
| `commands/` | 11 slash commands (were `workflows/`) | Custom commands such as `/brainstorm`, `/create`, `/orchestrate` |
| `core/` | Personality and archetypes | Read on demand |
| `.shared/` | Shared standards, blueprints, UI/UX data and search scripts | Read on demand by the rules |
| `scripts/` | Master validation scripts (`checklist.py`, `verify_all.py`, ...) | Run on demand |

## What the conversion changed

- `rules/GEMINI.md` became `CLAUDE.md`. The front matter `trigger: always_on` was removed (Claude Code always loads this file), the title and the "Gemini Mode Mapping" heading were renamed, and `@[skills/...]` mentions became plain skill names (in `CLAUDE.md` a bare `@path` is an import). Design-rule paths that pointed to `.agent/frontend-specialist.md` now point to `.claude/agents/frontend-specialist.md` (same for mobile). A short "Agent Behavior: BALANCED" section from the original `GEMINI.md` was added at the end, and a header block was added: scope (the repository's own `CLAUDE.md` wins on conflicts), "skip what is missing", and a warning about demo scripts.
- `workflows/` became `commands/`. The text is unchanged apart from the renames below.
- Every `.agent` path became `.claude` (scripts, commands, skills, docs).
- Product names "Antigravity" became "Agent Kit" (titles, script banners, the OpenAPI template title).
- Files were normalised to UTF-8 with LF line endings and a final newline. `__pycache__` and `.pyc` files were not copied.
- `ARCHITECTURE.md`: the directory tree now matches this folder, and a note says that the original counts (20 agents, 36 skills) do not match what the package contains.
- `START_HERE.md` was rewritten. The original mentioned "550+ skills", a `SKILLS.md` file and a Gemini guide, none of which exist.

## Not carried over

- `GEMINI.md` (the short one) set the identity "Antigravity", a primary focus on Finance and Fintech, and generic capability text. The identity does not apply to Claude, and the finance focus would skew work in unrelated repositories. Its BALANCED behaviour rule was kept. If you want a domain focus, add it to `CLAUDE.md`.
- `scripts/sync_to_global.py` and `scripts/translate_workflows.py` were tools for Antigravity's global folder (`~/.antigravity`). They used a hard-coded Windows path, and one of them removes folders under `~/.antigravity`.

## Demo scripts that do not analyse anything

These print fixed text (scores, "OK", open ports, "no vulnerabilities") and never look at the project. Do not treat their output as a result.

- `skills/ai-engineer/scripts/ai_evaluator` (`.py`, `.js`)
- `skills/api-documenter/scripts/openapi_validator` (`.py`, `.js`)
- `skills/cloud-architect-master/scripts/aws_audit.js`
- `skills/database-migration/scripts/migration_dry_run` (`.py`, `.js`)
- `skills/deployment-engineer/scripts/ci_pipeline_generator` (`.py`, `.js`): says it created `deploy.yml` but writes nothing
- `skills/full-stack-scaffold/scripts/scaffold_app` (`.py`, `.js`): says it created a project but creates nothing
- `skills/incident-responder/scripts/health_check` (`.py`, `.js`)
- `skills/modern-web-architect/scripts/tech_stack_validator.js`
- `skills/penetration-tester-master/scripts/port_scanner` (`.py`, `.js`)
- `skills/performance-engineer/scripts/lighthouse_check` (`.py`, `.js`)
- `skills/production-code-audit/scripts/expert_audit` (`.py`, `.js`)
- `skills/security-auditor/scripts/security_scan` (`.py`, `.js`)
- `skills/seo-expert-kit/scripts/content_audit` (`.py`, `.js`)

Scripts that do real work: `skills/geo-fundamentals/scripts/geo_checker.py`, `skills/i18n-localization/scripts/i18n_checker.py`, `skills/mobile-design/scripts/mobile_audit.py`, the three scripts in `.shared/ui-ux-pro-max/scripts/`, `scripts/auto_preview.py` and `scripts/session_manager.py`. `skills/cro-expert-kit/scripts/conversion_calc.js` is a small calculator with a fixed assumption of $1 per click.

## Known gaps in the original kit (kept as they were)

- `checklist.py` and `verify_all.py` call scripts that are not in the package: `vulnerability-scanner/security_scan`, `dependency_analyzer`, `lint_runner`, `type_coverage`, `schema_validator`, `test_runner`, `ux_audit`, `accessibility_checker`, `seo_checker`, `bundle_analyzer`, `lighthouse_audit`, `playwright_runner`. A missing script is skipped and counted as passed, so a green result says little.
- Many agents list `skills:` that are not in the package (for example `clean-code`, `systematic-debugging`, `frontend-design`). Claude Code ignores a missing skill; the rules were written to skip it too.
- `agents/cloud-architect.md` declares `name: devops-engineer`; Claude Code identifies an agent by its `name`.
- `skills/api-documenter/resources/openapi_template.yaml` is a Markdown page with a YAML code block, not a YAML file.
- Some CSV files in `.shared/ui-ux-pro-max/data/` contain malformed rows (`landing.csv` has an unbalanced quote).

## Things to know

- The rules ask Claude to announce the agent it applies and to pass a "Socratic Gate" (clarifying questions, at least three for a new feature) before using tools. That is the original kit's behaviour. Edit the Socratic Gate section of `CLAUDE.md` if you want fewer questions.
- The command names `/status`, `/plan` and `/debug` may collide with commands built into Claude Code. If the built-in one wins, rename the file in `commands/` (for example `kit-plan.md`).
- `scripts/auto_preview.py` writes `.claude/preview.pid` and `.claude/preview.log` when used. Ignore them in git if you use `/preview`.
- The package carries no license or credits. If it comes from a third-party project, check that project's license before publishing it in a public repository.
- `.gitattributes` marks `.claude/**` as `linguist-vendored`, so these files do not change GitHub's language statistics.
