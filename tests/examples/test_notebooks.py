import pytest

from .notebook_utils import list_error_messages, pyright_analyze


@pytest.mark.notebooks
@pytest.mark.parametrize("filepath", ["docs/examples/osd_masker_tutorial.ipynb"])
def test_pyright_notebook(filepath: str, pytestconfig: pytest.Config) -> None:
    if not pytestconfig.getoption("-m"):
        pytest.skip("Run explicitly with -m notebooks")

    results = pyright_analyze(notebook_path_str=filepath)
    assert results["summary"]["errorCount"] == 0, list_error_messages(results)
