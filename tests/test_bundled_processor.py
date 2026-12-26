import json
from pathlib import Path
from pi_boogu_image.lib import assets

def test_processor_layout_is_specific_to_shipped_files(tmp_path, monkeypatch):
    shipped = Path(assets.__file__).parent / "configs/processor"
    assert assets.processor_complete(shipped)
    outside = tmp_path / "external"
    outside.mkdir()
    for path in shipped.iterdir():
        if path.is_file():
            (outside / path.name).write_bytes(b"example")
    assert not assets.processor_complete(outside)
    official = json.loads((assets.EXT / "sources.json").read_text(encoding="utf-8"))
    for item in official["processor_files"]:
        (outside / Path(item).name).write_bytes(b"official")
    assert assets.processor_complete(outside)
    (outside / "tokenizer.json").write_bytes(b"")
    assert not assets.processor_complete(outside)

def test_incomplete_bundled_layout_is_rejected(tmp_path, monkeypatch):
    original = Path(assets.__file__).parent / "configs/processor"
    folder = tmp_path / "configs/processor"
    folder.mkdir(parents=True)
    monkeypatch.setattr(assets, "__file__", str(tmp_path / "assets.py"))
    for item in original.iterdir():
        if item.is_file():
            (folder / item.name).write_bytes(b"sample")
    assert assets.processor_complete(folder)
    (folder / "chat_template.json").write_bytes(b"")
    assert not assets.processor_complete(folder)
    (folder / "chat_template.json").unlink()
    assert not assets.processor_complete(folder)
