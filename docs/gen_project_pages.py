"""Mirror the project files of the repository root as documentation pages."""

import os
import re
from pathlib import Path

import mkdocs_gen_files

SOURCE = "https://github.com/birdnet-team/birdnet-stm32/blob/master/"
PAGES = {
    "CONTRIBUTING.md": "contributing.md",
    "CODE_OF_CONDUCT.md": "code-of-conduct.md",
    "SECURITY.md": "security.md",
    "ACCEPTABLE_USE.md": "acceptable-use.md",
    "CHANGELOG.md": "changelog.md",
}


def page_link(match: re.Match) -> str:
    """Point a link written for the repository root at the page or the source file."""
    target, anchor = match.group(1), match.group(2) or ""
    if target in PAGES:
        target = PAGES[target]
    elif target.startswith("docs/") and target.endswith(".md"):
        target = target.removeprefix("docs/")
    elif os.path.exists(target):
        target = SOURCE + target
    return f"]({target}{anchor})"


for name, page in PAGES.items():
    text = re.sub(r"\]\(([^)#\s]+)(#[^)\s]*)?\)", page_link, Path(name).read_text(encoding="utf-8"))
    with mkdocs_gen_files.open(page, "w") as fd:
        fd.write(text)
    mkdocs_gen_files.set_edit_path(page, name)
