# Enforced rules

Prompt-only guidance is ignored often enough that the same false claim keeps coming back. `enforced_rules` in a repository's `.mira.yaml` is applied by code to each finding after the self-critique and before anything is posted, so a rule that is true stays true.

Write **fact rules only**: statements about a library, a runtime or the repository that you can verify ("this framework already rejects NaN"). Do not encode review preferences ("test code cannot block", "this is deliberate design"); they remove valid findings. The schema does not forbid them, and neither experiment that motivated this feature kept any of them.

## Rule fields

| Field | Meaning |
| --- | --- |
| `id` | Unique, 1 to 80 characters of letters, digits and `_ . : -`. Shown in the summary footer and the audit. |
| `statement` | The fact, on one line. For `check: llm` the model reads this. |
| `source` | Where the fact can be verified. Required. |
| `scope` | Which findings the rule covers (one mapping, or a list of mappings where any may match). |
| `action` | `drop` removes the finding. `cap_suggestion` lowers it to suggestion severity. |
| `check` | `pattern` (default): a scope match fires the action. `llm`: a scope match triggers one short fact-check call. |

Unknown keys make a rule malformed. A malformed rule is logged and skipped; the other rules still apply and config loading never fails.

## Scope

Every field that is present must match; inside a list any entry matches, except `text_all` (all must match) and `text_none` (none may match). Regexes are case-insensitive and unanchored. A scope needs at least one selector.

| Field | Kind | Matches |
| --- | --- | --- |
| `paths` | selector | Path globs. `**` crosses directories, `*` and `?` stay in one segment. |
| `title_any`, `body_any`, `code_any` | selector | Regexes over the title, the body, the code the finding cites. |
| `text_any`, `text_all` | selector | Regexes over the title and body together. |
| `categories`, `source_passes` | selector | Exact category (any case) or pass (`main`, `security`, `secrets`, ...). |
| `exclude_paths`, `text_none` | gate | Narrow a scope, never select. |
| `min_severity` | gate | `nitpick`, `suggestion`, `warning` or `blocker`. |

Keep scopes tight. A rule that merely shares a topic with a valid finding will remove it.

## The `llm` check

For each finding whose scope matches, one call to the review model (or `llm.enforcement_model`, with reasoning off, temperature 0 and a small output cap) sees the finding, its code excerpt, the evidence the reviewer gathered and only the matched rules. It answers `keep`, `drop` or `cap_suggestion` with a rule id and a reason. The answer is clipped to the rule's action, a verdict citing a rule that was not shown is ignored, and an error or unparseable reply keeps the finding.

## Transparency

The walkthrough comment ends with a footer listing each suppressed or capped finding and its rule id. Every firing also writes an audit entry with stage `enforced_rule`, the rule id, the action, the check type and, for `llm` checks, the reason. Suppressed findings do not count toward `filter.max_comments`: with rules configured, the cap is applied after enforcement.

## Example

```yaml
enforced_rules:
  # Deterministic: the scope alone decides.
  - id: generated-client-not-reviewed
    statement: Files under src/generated/ are produced by the code generator and never hand-edited.
    source: The generator's README and the "Generated files" section of CONTRIBUTING.md.
    scope:
      paths: ["src/generated/**"]
    action: drop
    check: pattern

  # Deterministic, narrower: lower the severity instead of removing the finding.
  - id: lockfile-resolves-workspace-ranges
    statement: The package manager resolves a dependency on a sibling workspace by version; a bare version is not a registry fetch.
    source: The lockfile maps the sibling package at that version to its workspace directory.
    scope:
      paths: ["**/package.json"]
      min_severity: warning
      text_all:
        - 'registry'
        - '\bworkspace\b'
    action: cap_suggestion
    check: pattern

  # Fact check by the model: only the matched rule is shown to it.
  - id: framework-escapes-template-output
    statement: The template engine in use escapes interpolated values by default, so plain interpolation is not an injection finding.
    source: Template engine docs, "Autoescaping"; autoescape is enabled in app/templates.py.
    scope:
      - paths: ["app/**/*.html", "app/templates.py"]
        text_all:
          - '\b(xss|injection)\b'
          - 'interpolat|escap'
        text_none:
          - '\|\s*safe\b'
    action: drop
    check: llm
```

Optional model override:

```yaml
llm:
  enforcement_model: provider/small-fast-model
```
