# AGENTS.md - OpenCode Best Practices

## Code Quality Standards

- Write clean, maintainable code with proper documentation
- Follow existing code style and conventions
- Use meaningful variable and function names
- Keep functions small and focused (single responsibility)

## Development Workflow

### Before Writing Code
- Understand the existing codebase structure
- Check for similar patterns in the codebase
- Plan the approach before implementing

### TDD Protocol (Medium+ Complexity Tasks)

**Iron Law:** No production code without a failing test first.

1. **RED** — Write ONE failing test that describes desired behavior
2. **GREEN** — Write minimal code to pass the test
3. **REFACTOR** — Clean up while tests stay green
4. **REPEAT** — Next behavior, next test

**Skip TDD for:** Typos, comments, config changes, pure formatting.

### Debugging Protocol (BEFORE Proposing Any Fix)

**Iron Law:** No fix without confirmed root cause.

1. **Investigate** — Gather evidence: error messages, stack traces, logs
2. **Analyze** — Find root cause, trace execution path
3. **Verify** — Confirm theory before fixing
4. **Fix** — Minimal change addressing root cause

**Red Flags:** Guessing without understanding, fixing symptoms not causes.

## Git Operations

- Stage changes before committing
- Compose commit messages that explain "why" not "what"
- Push only after explicit user approval
- Use clear branch names: `feature/...`, `fix/...`, `refactor/...`

## Context Management

- Use skills when appropriate (see available skills below)
- Create focused, self-contained skills
- Avoid cross-skill references (skills are symlinked individually)

## Available Skills

| Skill | Purpose | Trigger |
|-------|---------|---------|
| github-ops | GitHub operations via gh CLI | GitHub tasks |
| context7-docs | Library docs via Context7 MCP | Research libraries |
| skill-creator | AI-assisted skill creation | Creating skills |
| mcporter | Direct MCP access | Advanced MCP |
| security-auditor | Pre-deployment security audit | Deploy, releases |
| planning-doc | Planning document management | Project planning |

## Configuration

This workspace uses centralized config from `opencode-config/` repository.
Skills are symlinked from the config repo - changes sync instantly.
