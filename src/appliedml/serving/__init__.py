"""HTTP serving layer.

Flask for the car price regressor, FastAPI for housing and spam. Both apps are
importable without their model artefacts present — they report the gap through
``/health`` instead of failing to import, which is what makes them testable.
"""
