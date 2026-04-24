# Contributing

Thank you for your interest in this project.

This is an active research codebase. Contributions, issues, and feature requests are welcome.

---

## How to Contribute

1. **Fork** the repository
2. **Create a branch**: `git checkout -b feature/your-feature-name`
3. **Make your changes** -- follow the code style in `src/`
4. **Test**: run `python -m pytest tests/` to ensure nothing is broken
5. **Submit a Pull Request** with a clear description of what changed and why

---

## Reporting Issues

If you find a bug or unexpected behaviour when running the self-evaluation
framework on your own telemetry:

- Open a GitHub Issue
- Include your `topology_config.yaml` (with sensitive values redacted)
- Paste the full error output

---

## Code Style

- Follow existing patterns in `src/` -- config-driven, no hardcoded values
- All new physics constants belong in `config.yaml` with a source comment
- All modules in `self_eval/` must work fully offline (no `requests`, no external API calls)
- New features should include at least a smoke test in `tests/`

---

## Research Contributions

If you use this codebase in your own research or extend the physics model,
please cite this repository (see `CITATION.cff`) and open an issue or PR
to share your findings -- particularly any real-world validation results.

---

## Licence

By contributing, you agree that your contributions will be licensed under
the MIT License.
