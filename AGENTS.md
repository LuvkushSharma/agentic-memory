# Project guidance

- Teach and implement incrementally. Explain a concept before introducing code that depends on it.
- Assume the learner has never built an agent or memory service. Use plain language and concrete examples.
- Research current provider behavior and official documentation before making time-sensitive technical claims.
- Keep this repository focused on the reusable memory service. The later AgentCore-style platform will consume it through the service boundary.
- Do not add technologies just because they are popular. Explain the problem a component solves before proposing it.
- Keep architecture decisions and their reasons in `docs/` as they become final.
- Do not commit secrets. Provide safe environment-variable examples when configuration is introduced.
