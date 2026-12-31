"""Sphinx configuration for scikit-ops' documentation, set up like Appose's.

One site for every package here: opspec, ophelper, oprunner and the ops. The
design record is not part of it; it lives in ../docs/.
"""

project = "scikit-ops"

extensions = ["myst_parser", "sphinx_copybutton"]
myst_enable_extensions = ["colon_fence"]
myst_heading_anchors = 3  # links like page.md#heading

exclude_patterns = ["_build"]
templates_path = ["_templates"]  # layout.html: scikit-ops as the menu's parent

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["wide.css"]  # wider text column
html_title = "scikit-ops"
