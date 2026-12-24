# WeathEasy

## Writing pytest tests

Follow the [testing guide](docs/testing.md) when writing or reviewing tests.

- Use one realistic scenario per test. Keep failures and recovery together when
  the behavior depends on their sequence. Parameterize equivalent cases.
- Derive expected values independently. Check dates, coordinates, units, missing
  data and publication state when they affect the result.
- Give each test its own mutable data and storage. Name fixtures explicitly,
  start their functions with a verb and keep them above helpers and tests.
- Keep provider requests offline. Use real serialization when testing storage.
  Remove injected failures before retrying.
- Run focused tests first, then `uv run --all-extras --frozen pytest`. Check
  Ruff, formatting and ty. Report skips and any unverified integrations.
