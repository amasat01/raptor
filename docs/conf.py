# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

"""Sphinx configuration for building the raptor documentation."""

import os
import sys

# -- Project information -----------------------------------------------------

project = 'raptor'
copyright = '2026, Alessandro Masat'
author = 'Alessandro Masat'

# The version is the latest git tag (setuptools-scm), never written into the tree.


# -- Version and indexing ------------------------------------------------------
# The version shown is the release this build is for, never a development string (tools/docs_version.py). The sitemap
# and the canonical links come from html_baseurl; sphinx-sitemap adds the lastmod of each page from git history.
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "tools"))
import docs_version  # noqa: E402

release = version = docs_version.release_version(_pathlib.Path(__file__).resolve().parents[1])
html_baseurl = "https://amasat01.github.io/raptor/"
sitemap_url_scheme = "{link}"
try:
    import sphinx_sitemap  # noqa: F401
    _SITEMAP = True
except ImportError:   # docs/requirements.txt installs it; an offline local build goes without
    _SITEMAP = False

# -- General configuration ---------------------------------------------------

# The pages are hand-written prose and the JSON Schema files; there is no generated API reference.
extensions = [
    'myst_nb',
    'sphinx_design',
    'sphinx.ext.mathjax',
    'sphinx_copybutton',
    'raptor_docs.sphinx',
]

# MyST options — colon fences + deflists, plus dollar/amsmath for the little
# math the tutorials carry ($a = -\mu r/|r|^3$). The PTX-heavy essays keep their
# '$' tokens inside fenced code blocks, which MyST never parses as math.
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "amsmath",
]

# Templates and exclusions
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'README.md']

# -----------------------------------------------------------------------------
# HTML output
# -----------------------------------------------------------------------------

html_theme = 'sphinx_book_theme'
html_static_path = ['_static']
html_extra_path = ['_redirects']   # stubs for pages that moved
# The skin (font, raptor-*.css, favicon links) comes from raptor_docs.sphinx; this site only sets its accent and page styles.
html_css_files = ['site-accent.css', 'brand.css']

html_theme_options = {
    "repository_url": "https://github.com/amasat01/raptor",
    # One transparent logo file works on light AND dark pages (RAPTOR brand kit).
    "logo": {
        "image_light": "_static/brand/family_raptor.svg",
        "image_dark": "_static/brand/family_raptor.svg",
        "alt_text": "RAPTOR",
    },
}

# -----------------------------------------------------------------------------
# linkcheck
# -----------------------------------------------------------------------------
linkcheck_ignore = []

html_title = f"raptor — one manifest, any engine ({version})"

if _SITEMAP:
    extensions.append("sphinx_sitemap")


def setup(app):
    app.connect("build-finished", docs_version.sitemap_lastmod)   # each page's lastmod, from git, into sitemap.xml
