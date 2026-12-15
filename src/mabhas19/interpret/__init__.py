"""AI interpretation layer, shadow phase (design approved 2026-12-15).

An AI model only *extracts* what the user wrote (quantity id, city text, climate code, family,
variant, numbers) as spans of the user's own words; a deterministic validator checks every field
against the certified catalogues and the user's text, and today's deterministic reader is the
second opinion. Nothing here produces a value, a row choice, a city's climate or an answer.

Shadow only: no production module imports this package (``tests/unit/test_interpret_*``
checks it), and no provider call is possible without the explicit run guards
(:mod:`mabhas19.interpret.providers`).
"""
