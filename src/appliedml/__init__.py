"""Three applied ML projects taken past the notebook.

Each one is a real public dataset, an honestly evaluated model, and an HTTP endpoint
you can call:

* ``spam``     — SMS spam classification over TF-IDF word and character n-grams
* ``carprice`` — car price regression, served from Flask
* ``housing``  — California housing regression with a Random Forest, served from FastAPI

The shared theme is evaluation rather than modelling. Every one of the three has a
way to score well while being wrong — an imbalanced class split, a 41-row test set,
and a spatially clustered target — and each module measures the thing that would
otherwise hide.
"""

from .common import ModelCard, load_model, save_model

__all__ = ["ModelCard", "load_model", "save_model"]
__version__ = "0.1.0"
