---
name: secrets-management
description: Handles credentials safely in HELIOSEARCH. Use when adding or reading a config value that is a key, token, password or connection URI; when touching `.env`, `.env.example`, Settings, logging, CI secrets, Docker or Kaggle notebooks; when a scanner (gitleaks, test_no_secrets_in_repo) fails; or when a secret may have leaked and must be rotated.
---

# Secrets Management (HELIOSEARCH)

Adapted from `wshobson/agents` `plugins/cicd-automation/skills/secrets-management` (MIT, commit `c96b5f6`). The
upstream Vault, AWS Secrets Manager, Kubernetes and GitLab material is removed: the project has no secret store
(ADR-001, one maintainer, managed cloud services). What remains is the upstream best-practice list, the GitHub
Secrets usage and the manual rotation procedure, rewritten around the project's own rules. `AGENTS.md`, spec 2.4 (N1)
and spec 10 win over this skill.

## Where secrets may live

| Place | What | Notes |
|---|---|---|
| Local `.env` | All `HELIO_*` values for development | Untracked; created from `.env.example`. Never read aloud, printed or copied into chat |
| GitHub Actions repository secrets | Values CI needs (`HELIO_ZILLIZ_URI/TOKEN`, `HELIO_MONGO_URI`, ...) | Added by the project owner |
| Kaggle Secrets | Values a pipeline notebook needs | Never in notebook cells or outputs |
| Container runtime env | Passed at run time (`env_file`) | Never baked into the image; `.dockerignore` is an allowlist |

Nowhere else: not in code, committed files, test fixtures, logs, HTTP responses, prompts sent to an LLM, artifacts,
commit messages or PR text.

## Adding a secret config value

1. Add a field to the app's `Settings` (`infrastructure/config.py`, pydantic-settings, prefix `HELIO_`). Prefer
   `SecretStr` so `repr` and logs never show it; call `.get_secret_value()` only where the adapter client is built.
2. No default value. A missing required secret must fail at startup, not fall back to a hard-coded one.
3. Add the variable to `.env.example` with an **empty** value and a one-line comment. A test checks every variable
   the code reads is listed there.
4. Make sure the field name matches the redaction pattern in `infrastructure/logging.py` (password, secret, token,
   api_key, authorization, cookie, dsn, uri). If it does not, extend the pattern and its test.
5. Secrets stay in `infrastructure` and `bootstrap`. Domain, application and presentation never receive them.

## Logging and errors

- Never log a URL with credentials or a query string; `uvicorn.access`, `httpx` and `httpcore` stay at WARNING.
- SDK exception messages can contain URIs or tokens: log the error type (`error_type`) and a safe summary, then
  convert to `GatewayError`. Do not forward raw SDK messages into responses or `warnings`.
- Never log request headers wholesale.

## Least privilege

- The serving path (API) uses a **read-only** database user on Zilliz and MongoDB Atlas; the loader uses a separate
  write user (P0.10). Check with `uv run --env-file .env python scripts/checks/db_permissions.py`.
- One key per purpose and environment; do not reuse a CI key locally.

## CI (GitHub Actions)

```yaml
# Pin actions by full commit SHA (never @v4), keep the token read-only.
permissions:
  contents: read
steps:
  - uses: actions/checkout@<full-sha>  # vX.Y.Z
    with:
      persist-credentials: false
  - name: Check DB permissions
    env:                                   # secrets reach scripts only through env
      HELIO_MONGO_URI: ${{ secrets.HELIO_MONGO_URI }}
    run: uv run python scripts/checks/db_permissions.py   # skips cleanly when unset; never echoes values
```

- Never interpolate `${{ secrets.* }}` or other `${{ }}` expressions directly inside `run:`.
- No `pull_request_target`; forks get no secrets.
- A job that needs a missing secret must SKIP visibly, not pass silently with fake data.

## Scanning

- `tests/security/test_no_secrets_in_repo.py` scans every tracked file (also binaries) and reports `file:line` plus
  the rule name, never the value.
- gitleaks runs in CI on new commits; `workflow_dispatch` with `full_history=true` scans the whole history.
- The pre-commit hook `gitleaks` scans the staged diff (`--staged --redact`) and needs gitleaks on PATH at the CI
  version (`GITLEAKS_VERSION` in `ci.yml`), taken from the official release with its checksum verified; CI sets
  `SKIP: gitleaks` for pre-commit because its own job scans commits.
- Fake secrets in tests are built at run time (`"x" * 40`) so scanners do not flag them.
- `.gitleaksignore` holds only exact fingerprints of verified false positives, never a path or rule wildcard.

## When a secret leaks

1. Stop. Do not print, copy or "verify" the value.
2. Tell the project owner which key, where it appeared, and since which commit.
3. The owner rotates it at the provider (Gemini, Zilliz, Elastic, MongoDB, R2) — a `[Chủ dự án]` action — and
   confirms the old key is rejected.
4. Remove it from the working tree and add a scanner test that would have caught it.
5. Rewriting git history or force-pushing is irreversible: prepare the plan (see P0.3) and ask before doing it.
6. Update the local `.env` and CI secrets with the new value (owner).

## Agent behaviour

- Never run `cat .env`, `printenv`, `env`, `docker inspect` or similar that would print values. To check presence,
  test without printing, e.g. `grep -q '^HELIO_MONGO_URI=.' .env && echo set`.
- Never paste a secret into a command line argument; pass it through the environment.
- Never ask the user to paste a key into chat.

## Best practices (from upstream)

1. Never commit secrets to Git
2. Use different secrets per environment
3. Rotate secrets when exposed and when people leave
4. Least-privilege access
5. Secret scanning in CI
6. Mask secrets in logs
7. Prefer short-lived tokens when the provider offers them
8. Document every secret in `.env.example`

## Red flags

- A string literal assigned to a name ending in `_KEY`, `_TOKEN`, `_SECRET`, `_PASSWORD`, `_URI`
- `os.getenv("X", "<real-looking value>")`
- A URL with `user:password@`
- `print(settings)` or logging a whole config object
- A new secret missing from `.env.example`
- An action referenced by tag instead of SHA in a job that has secrets

## Verification

- [ ] `uv run pytest tests/security` passes
- [ ] gitleaks on the branch reports nothing new
- [ ] New variables are in `.env.example` with empty values
- [ ] Startup fails clearly when a required secret is missing
- [ ] Log output of the changed path contains no secret value (check a real run)
