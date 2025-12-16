# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'cx272 C1 Interpolator'
copyright = '2025, Chang Xu / cx272'
author = 'Chang Xu / cx272'
release = '0.1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

import os
import sys

# -- Path setup --------------------------------------------------------------

# Add the backend package to the Python path
sys.path.insert(0, os.path.abspath('../interpolator'))
sys.path.insert(0, os.path.abspath("../interpolator/backend"))
sys.path.insert(0, os.path.abspath(".."))


extensions = [
    "sphinx.ext.autodoc",   # Automatically generate API documentation from docstrings
    "sphinx.ext.autosummary",  # Generate summary tables for modules/classes/functions
    "sphinx.ext.napoleon",  # Supports NumPy/Google-style docstrings
    "sphinx.ext.viewcode",  # Display a “view source” link in the document
]


autodoc_class_signature = "separated"
autodoc_typehints = "description"
autodoc_member_order = "bysource"

autosummary_generate = False # Generate autosummary pages automatically
autodoc_mock_imports = ["torch", "fastapi", "pydantic"]

# --- Speed up docs builds: avoid importing heavy runtime deps in autodoc ---
autodoc_mock_imports = [
    "numpy",
    "scipy",
    "pandas",
    "sklearn",
    "torch",
    "torchvision",
    "fastapi",
    "pydantic",
    "uvicorn",
    "psutil",
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

html_css_files = [
    'custom.css',
]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'alabaster'
html_static_path = ['_static']
