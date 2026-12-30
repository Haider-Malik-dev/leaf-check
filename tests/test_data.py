import io
import json
import zipfile

import pytest
from PIL import Image

from leafcheck import data
from leafcheck.data import DataError, open_photo, photos


def test_labels_come_from_folder_names_and_other_files_are_skipped(tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buffer, "PNG")
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("test/bean_rust/1.png", buffer.getvalue())
        archive.writestr("test/readme.txt", "hello")
    assert [p.label for p in photos(path)] == ["bean_rust"]


def test_phone_rotation_is_applied(tmp_path):
    image = Image.new("RGB", (40, 20), "white")
    exif = image.getexif()
    exif[0x0112] = 6
    path = tmp_path / "turned.jpg"
    image.save(path, exif=exif)
    assert open_photo(path).size == (20, 40)


def test_a_file_that_is_not_an_image_is_refused(tmp_path):
    path = tmp_path / "notes.jpg"
    path.write_text("not a photo")
    with pytest.raises(DataError, match="not a readable image"):
        open_photo(path)


@pytest.mark.parametrize("name", ["IMG_0001.HEIC", "IMG_0001.jpg"])
def test_an_iphone_photo_gets_advice(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + bytes(100))
    with pytest.raises(DataError, match="Export it as JPEG"):
        open_photo(path)


def _jpeg_that_claims(width, height, path):
    """A tiny JPEG with another size in its header, to test the limits without the memory."""
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, "JPEG")
    body = bytearray(buffer.getvalue())
    start = body.index(b"\xff\xc0") + 5
    body[start : start + 4] = height.to_bytes(2, "big") + width.to_bytes(2, "big")
    path.write_bytes(body)
    return path


def test_a_photo_from_a_200_megapixel_phone_is_read_at_a_quarter(tmp_path):
    photo = open_photo(_jpeg_that_claims(16320, 12240, tmp_path / "phone.jpg"))
    assert photo.size == (4080, 3060)


def test_more_pixels_than_any_phone_takes_are_refused(tmp_path):
    with pytest.raises(DataError, match="too many pixels"):
        open_photo(_jpeg_that_claims(40000, 30000, tmp_path / "bomb.jpg"))


def test_an_ordinary_photo_keeps_every_pixel(tmp_path):
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (4000, 3000), (200, 30, 30)).save(path)
    assert open_photo(path).size == (4000, 3000)


def test_missing_archive_says_what_to_run(tmp_path):
    with pytest.raises(DataError, match="leafcheck download"):
        list(photos(tmp_path / "none.zip"))


def test_changed_download_is_refused(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_bytes(b"something else")
    monkeypatch.setitem(data.FILES, "test.zip", (source.as_uri(), "0" * 64))
    with pytest.raises(DataError, match="checksum"):
        data.download(tmp_path / "data", "test.zip")
    assert not (tmp_path / "data" / "test.zip").exists()


class Dropped(io.BytesIO):
    """A response whose connection breaks while the body is read."""

    def read(self, *_):
        raise ConnectionResetError("reset")


def test_a_connection_that_drops_halfway_is_tried_again(monkeypatch):
    answers = iter([Dropped(), io.BytesIO(b"whole")])
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda url, timeout: next(answers))
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)
    assert data._get("https://example.com/leaf.jpg") == b"whole"


def test_other_plants_leaves_out_beans_and_huge_files(tmp_path, monkeypatch):
    tree = [
        {"path": "test/Corn rust leaf/a?b.jpg", "size": 10},
        {"path": "test/Soyabean leaf/c.jpg", "size": 10},
        {"path": "test/Peach leaf/d.jpg", "size": 9_000_000},
        {"path": "train/Peach leaf/e.jpg", "size": 10},
    ]
    asked = []

    def fake(url, tries=4):
        asked.append(url)
        return json.dumps({"tree": tree}).encode() if "api.github.com" in url else b"photo"

    monkeypatch.setattr(data, "_get", fake)
    path = data.download_other_plants(tmp_path)
    with zipfile.ZipFile(path) as archive:
        assert archive.namelist() == ["corn_rust_leaf/000.jpg"]
    assert asked[1].endswith("test/Corn%20rust%20leaf/a%3Fb.jpg")
