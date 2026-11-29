# Project guidance

- Research current provider behavior and official documentation before making time-sensitive technical claims.
- Keep this repository focused on the reusable memory service. The later AgentCore-style platform will consume it through the service boundary.
- Do not add technologies just because they are popular. Explain the problem a component solves before proposing it.
- Keep architecture decisions and their reasons in `docs/` as they become final.
- Do not commit secrets. Provide safe environment-variable examples when configuration is introduced.
- Keep public-facing documentation product-focused and suitable for end users and contributors.
- Preserve clear API and data-model boundaries so applications can integrate without depending on internal implementation details.
- Work in clear milestones. When a milestone is complete, review the diff and Git status, make one coherent commit, and push it to the tracked branch.
- Use conventional commit prefixes such as `feat:`, `fix:`, `docs:`, and `chore:`; describe the completed change in the message.
- Keep commits small enough to explain, but group related work that forms one useful checkpoint. Do not commit every exploratory edit.
- Never amend or rebase a commit that has already been pushed, and do not force-push unless the project owner explicitly asks.
- Keep generated files, virtual environments, credentials, and local data out of commits.

## Testing

- Run the suite with `python -m pytest`; install its dependencies with `python -m pip install -e '.[dev]'`.
- Keep API tests isolated with an in-memory database and FastAPI dependency overrides.
- Mock provider SDK calls in unit tests. The default suite must never send user data or incur model charges.
- Add live provider checks only as explicit, opt-in integration tests with synthetic inputs and clear cost/privacy notes.
- Keep model-quality evaluation cases synthetic and versioned. Use deterministic graders where expected outputs are known, and keep live provider evaluation opt-in.
