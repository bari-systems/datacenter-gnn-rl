# Tests

Smoke tests to verify the core pipeline runs without errors.

## Run

```bash
python -m pytest tests/ -v
```

Or directly:

```bash
python tests/test_smoke.py
```

## What is Tested

- `DatacenterEnv` initialises and steps without error
- `GNNModel` forward pass produces correct output shapes
- `GraphConstructor` builds a valid 32-node, 336-edge graph
- `TelemetryEnv` (self-eval) initialises from sample data
- Observation and action spaces are consistent

## Note

These are integration smoke tests, not unit tests. They verify that the
components connect correctly -- not that every internal function is correct.
Full physics validation is in `validate_cop_model.py`.
