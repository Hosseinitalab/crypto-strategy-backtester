
from pathlib import Path


def load_stylesheet() -> str:
    styles_dir = Path(__file__).parent

    stylesheet_files = [
        "theme.qss",
        "components.qss",
        "navigation.qss",
        "tables.qss",
        "forms.qss",
        "pages.qss",
    ]

    stylesheet_parts = []

    for filename in stylesheet_files:
        stylesheet_path = styles_dir / filename

        with stylesheet_path.open("r", encoding="utf-8") as file:
            stylesheet_parts.append(file.read())

    stylesheet = "\n\n".join(stylesheet_parts)

    arrow_path = (
        styles_dir / "assets" / "dropdown_arrow.svg"
    )

    arrow_path_string = str(
        arrow_path.resolve()
    ).replace("\\", "/")

    stylesheet = stylesheet.replace(
        "url(assets/dropdown_arrow.svg)",
        f"url({arrow_path_string})",
    )

    return stylesheet
