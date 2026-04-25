# Tests

Run sandbox unit tests:

```bash
pytest tests/test_sandbox.py
```

Run API smoke test (environment service must be running):

```bash
python scripts/smoke_test.py --base-url http://localhost:8000
```
