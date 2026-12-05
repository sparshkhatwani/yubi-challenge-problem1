import bondengine
from bondengine.__main__ import main


def test_version_is_reported(capsys):
    main()
    assert bondengine.__version__ in capsys.readouterr().out
