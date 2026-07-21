# Logging Convention

This project uses Python's standard `logging` module everywhere. No `print()` calls in
`src/lattice_cht_gnn/`.

## Logger setup

Every module gets its own logger, named after the module:

```python
import logging

logger = logging.getLogger(__name__)
```

Library code never calls `logging.basicConfig()`, adds handlers, or sets levels — that is
the responsibility of the application entry point (a script, notebook, or test) that imports
the library. This avoids duplicate handlers and hijacking a caller's logging config.

## Levels

- **DEBUG** — fine-grained internal detail (intermediate values, per-iteration numbers)
  useful only when actively debugging.
- **INFO** — pipeline milestones: input parameters, generation/processing steps, validation
  or check results, output artifact paths, and the final status of the operation.
- **WARNING** — recoverable issues that don't stop the operation (e.g. a requested dimension
  isn't an exact multiple of a unit size, so the result includes a partial cell).
- **ERROR** — failures that abort the operation. Log the error before raising the exception.

Use lazy `%s`-style formatting (`logger.info("porosity=%.3f", porosity)`), not f-strings, so
argument formatting is skipped when the level is disabled.

## Required log points for a pipeline-stage function

Any function that represents a full pipeline stage (e.g. "generate a lattice geometry",
"build a CFD case", "train one epoch", "run one inverse-design iteration") must log, in order:

1. **Input parameters** at the start of the call (INFO).
2. **Generation/processing steps** as they happen (INFO for major steps, DEBUG for detail).
3. **Validation or check results** (e.g. watertight check, convergence check) (INFO).
4. **Output artifact path(s)** produced (INFO).
5. **Final status** as the last log line of the function: `"SUCCESS"` (INFO) or `"FAILED: <reason>"`
   (ERROR) before raising.

## Example

```python
logger.info("Generating gyroid TPMS: porosity=%.2f, unit_cell_size_mm=%.2f, block_dims_mm=%s",
            porosity, unit_cell_size_mm, block_dims_mm)
...
logger.info("Watertight check: %s", "PASSED" if watertight else "FAILED")
...
logger.info("Wrote STL to %s", output_path)
logger.info("SUCCESS")
```
