"""100% offline pytest suite for occupancy.py and align.py opt-in CT guards."""
from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest
import tifffile
import zarr
from PIL import Image
from scipy.ndimage import gaussian_filter, shift as ndi_shift

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import occupancy  # noqa: E402


def _write_identity_transform(path: Path, shift_xyz=(0.0, 0.0, 0.0)) -> Path:
    sx, sy, sz = shift_xyz
    # transform.json stores old = M @ new, so forward (old -> new) adds shift_xyz
    # when matrix translation is -shift_xyz.
    payload = {
        "schema_version": "1.3.0",
        "fixed_volume": "20250101000000-synthetic-old.zarr",
        "transformation_matrix": [
            [1.0, 0.0, 0.0, float(-sx)],
            [0.0, 1.0, 0.0, float(-sy)],
            [0.0, 0.0, 1.0, float(-sz)],
        ],
    }
    tx_dir = path / "20261223000000-to-20250101000000"
    tx_dir.mkdir(parents=True, exist_ok=True)
    tx_file = tx_dir / "transform.json"
    tx_file.write_text(json.dumps(payload))
    return tx_file


def _write_tifxyz(
    folder: Path,
    coords_xyz: np.ndarray,
    *,
    mask_png: np.ndarray | None = None,
    mask_png_mode: str | None = None,
    mask_tif: np.ndarray | None = None,
    meta: dict | None = None,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(folder / f"{axis}.tif", coords_xyz[..., i].astype(np.float32))
    info = {"scale": [1.0, 1.0], "bbox": [[0, 0, 0], [1, 1, 1]]}
    if meta:
        info.update(meta)
    (folder / "meta.json").write_text(json.dumps(info))
    if mask_png is not None:
        im = Image.fromarray(mask_png)
        if mask_png_mode == "1":
            im = im.convert("1")
        im.save(folder / "mask.png")
    if mask_tif is not None:
        tifffile.imwrite(folder / "mask.tif", mask_tif)
    return folder


def _write_zarr_volume(path: Path, data: np.ndarray, chunks=(64, 64, 64), nested_level0: bool = True) -> Path:
    target = path / "0" if nested_level0 else path
    target.mkdir(parents=True, exist_ok=True)
    arr = zarr.open_array(str(target), mode="w", shape=data.shape, chunks=chunks, dtype=data.dtype)
    arr[:] = data
    return path


def _make_textured_volume(shape=(160, 160, 320), seed=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    smooth = gaussian_filter(base, sigma=(1.8, 2.2, 2.2))
    # Rescale into realistic masked uint8 range where empty == 0 and valid papyrus/air > 10.
    smooth = (smooth - smooth.mean()) / (smooth.std() + 1e-6)
    vol = np.clip(128.0 + 38.0 * smooth, 12.0, 250.0).astype(np.uint8)
    return vol


def _write_synthetic_vcd3d(path: Path, data: np.ndarray, chunk: int = 64, shard: int = 128) -> Path:
    from vc_delta3d import Delta3D

    assert data.dtype == np.uint8
    assert shard % chunk == 0
    per = shard // chunk
    level_dir = path / "0"
    shard_dir = level_dir / "c" / "0" / "0"
    shard_dir.mkdir(parents=True, exist_ok=True)
    codec = Delta3D()
    index = np.empty((per, per, per, 2), dtype="<u8")
    index[:] = (2**64 - 1, 0)
    chunks_bytes = bytearray()

    for iz in range(per):
        for iy in range(per):
            for ix in range(per):
                z0, y0, x0 = iz * chunk, iy * chunk, ix * chunk
                sub = data[z0:z0 + chunk, y0:y0 + chunk, x0:x0 + chunk]
                if sub.shape != (chunk, chunk, chunk) or (sub == 0).all():
                    continue
                padded = np.zeros((chunk, chunk, chunk), dtype=np.uint8)
                padded[:sub.shape[0], :sub.shape[1], :sub.shape[2]] = sub
                enc = bytes(codec.encode(np.ascontiguousarray(padded)))
                index[iz, iy, ix] = (len(chunks_bytes), len(enc))
                chunks_bytes.extend(enc)

    # Append shard footer index + dummy 4-byte checksum matching Zarr v3 sharding_indexed layout.
    footer = index.tobytes() + struct.pack("<I", 0)
    (shard_dir / "0").write_bytes(bytes(chunks_bytes) + footer)

    meta = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(data.shape),
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [shard, shard, shard]}},
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [chunk, chunk, chunk],
                    "codecs": [{"name": "vc_delta3d", "configuration": {}}],
                },
            }
        ],
    }
    (level_dir / "zarr.json").write_text(json.dumps(meta))
    return path


def test_default_volume_free_align_unchanged(tmp_path: Path):
    tx = _write_identity_transform(tmp_path, shift_xyz=(5.0, -3.0, 2.0))
    xs = np.linspace(100.0, 140.0, 5)
    ys = np.linspace(80.0, 120.0, 5)
    xx, yy = np.meshgrid(xs, ys)
    coords = np.stack([xx, yy, np.full_like(xx, 90.0)], axis=-1)
    coords[0, 0] = -1.0
    mask_png = np.full((5, 5), 255, dtype=np.uint8)
    mask_tif = np.full((5, 5), 7, dtype=np.uint16)
    src = _write_tifxyz(tmp_path / "seg", coords, mask_png=mask_png, mask_tif=mask_tif)
    out = tmp_path / "out"

    code = (
        "import sys, time; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "import align; "
        f"sys.argv = ['align.py', {str(tx)!r}, {str(src)!r}, {str(out)!r}]; "
        "t0 = time.monotonic(); "
        "align.main(); "
        "dt = time.monotonic() - t0; "
        "assert dt < 2.0, f'align.main took {dt:.2f}s'; "
        "assert 'occupancy' not in sys.modules; "
        "assert 'zarr' not in sys.modules; "
        "assert 'scipy' not in sys.modules; "
        "assert 'PIL' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "24 points moved to" in res.stdout
    assert not (out / "ct_occupancy_report.json").exists()

    moved_x = tifffile.imread(out / "x.tif")
    moved_y = tifffile.imread(out / "y.tif")
    moved_z = tifffile.imread(out / "z.tif")
    assert moved_x[0, 0] == -1.0
    assert np.allclose(moved_x[1:, 1:], coords[1:, 1:, 0] + 5.0)
    assert np.allclose(moved_y[1:, 1:], coords[1:, 1:, 1] - 3.0)
    assert np.allclose(moved_z[1:, 1:], coords[1:, 1:, 2] + 2.0)
    assert np.array_equal(np.array(Image.open(out / "mask.png")), mask_png)
    assert np.array_equal(tifffile.imread(out / "mask.tif"), mask_tif)


def test_cli_flag_validation(tmp_path: Path):
    tx = _write_identity_transform(tmp_path)
    res1 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "align.py"), str(tx), "--point", "10", "10", "10", "--verify-local-ct"],
        capture_output=True,
        text=True,
    )
    assert res1.returncode != 0
    assert "--verify-local-ct requires --mask-empty-ct" in res1.stderr

    res2 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "align.py"), str(tx), "--point", "10", "10", "10", "--source-ct", "x.zarr"],
        capture_output=True,
        text=True,
    )
    assert res2.returncode != 0
    assert "--source-ct is only used with --verify-local-ct" in res2.stderr


def test_empty_papyrus_masking_radius_and_sentinels(tmp_path: Path):
    # Target CT (z, y, x): occupied only for x < 180; empty (0) for x >= 180.
    vol = np.zeros((160, 160, 760), dtype=np.uint8)
    vol[:, :, :180] = 150
    vol_path = _write_zarr_volume(tmp_path / "target.zarr", vol, nested_level0=True)

    # Sheet spans x from 80 to 640 in 40-vox steps (every 2 cells sampled at apart=80).
    xs = np.arange(80.0, 680.0, 40.0)
    ys = np.array([80.0, 100.0])
    xx, yy = np.meshgrid(xs, ys)
    coords = np.stack([xx, yy, np.full_like(xx, 80.0)], axis=-1)

    masked_arr, lost, report = occupancy.check_and_mask_empty_ct(
        coords,
        vol_path,
        apart=80.0,
        cube_size=72,
        radius_vox=200.0,
    )
    # Sites at x=80, 160... check occupancy: x=80 has [44:116] full (1.0); x=160 has [124:196] -> 56/72 = 0.778 < 0.9.
    # So only (80, 80, 80) is occupied; mask iff Euclidean distance to (80, 80, 80) exceeds 200.0 vox
    # (note: (280, 100, 80) is sqrt(200^2 + 20^2) ~= 201.0 vox away and is correctly masked).
    assert report["sites_occupied"] == 1
    assert report["sites_empty"] > 0
    expected_lost = np.linalg.norm(coords - np.array([80.0, 80.0, 80.0]), axis=-1) > 200.0
    assert np.array_equal(lost, expected_lost)
    assert np.all(np.isnan(masked_arr[lost]))
    assert np.all(np.isfinite(masked_arr[~lost]))

    # End-to-end align.py CLI masking writes -1 sentinel and zeroes mask.png + mask.tif.
    tx = _write_identity_transform(tmp_path)
    mask_png = np.full(coords.shape[:2], 255, dtype=np.uint8)
    mask_tif = np.full(coords.shape[:2], 123, dtype=np.uint8)
    src = _write_tifxyz(tmp_path / "seg", coords, mask_png=mask_png, mask_tif=mask_tif)
    out = tmp_path / "out_masked"

    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "align.py"), str(tx), str(src), str(out), "--mask-empty-ct", str(vol_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CT occupancy guard:" in res.stdout
    for axis in "xyz":
        arr = tifffile.imread(out / f"{axis}.tif")
        assert np.all(arr[lost] == -1.0)
        assert np.all(arr[~lost] > 0.0)
    out_png = np.array(Image.open(out / "mask.png"))
    out_tif = tifffile.imread(out / "mask.tif")
    assert np.all(out_png[lost] == 0) and np.all(out_png[~lost] == 255)
    assert np.all(out_tif[lost] == 0) and np.all(out_tif[~lost] == 123)
    saved_report = json.loads((out / "ct_occupancy_report.json").read_text())
    assert saved_report["occupancy"]["cells_masked_empty"] == int(lost.sum())
    meta = json.loads((out / "meta.json").read_text())
    assert meta["bbox"][1][0] <= 280.0


def test_all_empty_and_mask_variants_and_inplace(tmp_path: Path):
    empty_vol = np.zeros((96, 96, 96), dtype=np.uint8)
    vol_path = _write_zarr_volume(tmp_path / "empty.zarr", empty_vol, nested_level0=False)
    xs, ys = np.meshgrid(np.array([40.0, 48.0, 56.0]), np.array([40.0, 48.0]))
    coords = np.stack([xx := xs, ys, np.full_like(xx, 48.0)], axis=-1)

    seg = _write_tifxyz(
        tmp_path / "seg_1bit",
        coords,
        mask_png=np.ones((2, 3), dtype=np.uint8) * 255,
        mask_png_mode="1",
        mask_tif=np.ones((3, 2, 3), dtype=np.uint8) * 9,
    )
    report = occupancy.mask_tifxyz_dir(seg, vol_path)
    assert report["cells_masked_empty"] == 6
    assert report["cells_valid_after"] == 0
    assert "bbox" not in json.loads((seg / "meta.json").read_text())
    assert np.all(tifffile.imread(seg / "x.tif") == -1.0)
    assert np.all(np.array(Image.open(seg / "mask.png")) == 0)
    assert np.all(tifffile.imread(seg / "mask.tif") == 0)

    # Mismatched mask.png shape in-place should warn without raising SameFileError.
    seg_bad = _write_tifxyz(tmp_path / "seg_bad", coords, mask_png=np.full((4, 4), 200, dtype=np.uint8))
    rep_bad = occupancy.mask_tifxyz_dir(seg_bad, vol_path)
    assert any("mask.png shape did not match" in w for w in rep_bad.get("warnings", []))

    # Empty input grid returns cleanly without error.
    empty_coords = np.full((3, 3, 3), -1.0, dtype=np.float32)
    _, lost_empty, rep_empty = occupancy.check_and_mask_empty_ct(empty_coords, vol_path)
    assert not lost_empty.any()
    assert rep_empty["cells_valid_before"] == 0

    # Single-point CLI check reports ct_occupied=False.
    tx = _write_identity_transform(tmp_path)
    res_pt = subprocess.run(
        [sys.executable, str(REPO_ROOT / "align.py"), str(tx), "--point", "48", "48", "48", "--mask-empty-ct", str(vol_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ct_occupied=False" in res_pt.stdout

    # .obj CLI invocation emits note without crashing.
    obj_in = tmp_path / "mesh.obj"
    obj_out = tmp_path / "mesh_out.obj"
    obj_in.write_text("v 48 48 48\nv 50 48 48\nv 48 50 48\nf 1 2 3\n")
    res_obj = subprocess.run(
        [sys.executable, str(REPO_ROOT / "align.py"), str(tx), str(obj_in), str(obj_out), "--mask-empty-ct", str(vol_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ".obj vertices were left unmasked" in res_obj.stdout


def test_local_72_block_shift_verification_on_synthetic_zarr(tmp_path: Path):
    # Construct source & shifted target volumes: target(p + true_shift) == source(p).
    true_shift_zyx = np.array([2.35, -1.70, 0.85], dtype=np.float64)
    true_shift_xyz = true_shift_zyx[::-1]

    src_data = _make_textured_volume(shape=(160, 160, 320), seed=7)
    dst_data = np.clip(ndi_shift(src_data.astype(np.float32), true_shift_zyx, order=3, mode="nearest"), 12.0, 250.0).astype(np.uint8)
    # Carve an empty masked region at high x in target to verify empty-site skipping.
    dst_data[:, :, 210:] = 0

    src_zarr = _write_zarr_volume(tmp_path / "old.zarr", src_data, nested_level0=True)
    dst_zarr = _write_zarr_volume(tmp_path / "new.zarr", dst_data, nested_level0=True)

    xs = np.array([75.0, 155.0, 260.0])
    ys = np.array([80.0])
    xx, yy = np.meshgrid(xs, ys)
    src_xyz = np.stack([xx, yy, np.full_like(xx, 80.0)], axis=-1)

    # Exact predicted target coordinates -> residual should be near 0 (< 0.06 vox).
    dst_exact = src_xyz + true_shift_xyz
    rep_exact = occupancy.verify_local_ct_shifts(src_xyz, dst_exact, src_zarr, dst_zarr, apart=80.0)
    assert rep_exact["sites_occupied"] == 2
    assert rep_exact["sites_empty"] == 1
    assert rep_exact["sites_matched"] == 2
    assert rep_exact["median_corr"] > 0.99
    assert rep_exact["max_residual_vox"] < 0.08

    # Biased predicted target coordinates: off by bias_xyz, so found - pred == -bias_xyz.
    bias_xyz = np.array([0.6, -0.4, 0.25], dtype=np.float64)
    dst_biased = dst_exact + bias_xyz
    rep_biased = occupancy.verify_local_ct_shifts(src_xyz, dst_biased, src_zarr, dst_zarr, apart=80.0)
    assert rep_biased["sites_matched"] == 2
    for row in rep_biased["sites"]:
        assert np.allclose(row["residual_xyz"], -bias_xyz, atol=0.1)
    assert abs(rep_biased["median_residual_vox"] - float(np.linalg.norm(bias_xyz))) < 0.1

    # End-to-end align.py with --mask-empty-ct, --verify-local-ct, and --source-ct.
    tx = _write_identity_transform(tmp_path, shift_xyz=tuple(true_shift_xyz))
    src_seg = _write_tifxyz(tmp_path / "src_seg", src_xyz, mask_png=np.full((1, 3), 255, dtype=np.uint8))
    out_seg = tmp_path / "out_verified"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "align.py"),
            str(tx),
            str(src_seg),
            str(out_seg),
            "--mask-empty-ct",
            str(dst_zarr),
            "--verify-local-ct",
            "--source-ct",
            str(src_zarr),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "local 72^3 check: 2/2 matched" in res.stdout
    combined = json.loads((out_seg / "ct_occupancy_report.json").read_text())
    assert combined["local_ct_check"]["max_residual_vox"] < 0.08


def test_synthetic_vcd3d_shard_reader(tmp_path: Path):
    pytest.importorskip("vc_delta3d")
    vol = np.zeros((128, 128, 128), dtype=np.uint8)
    vol[10:110, 10:110, 10:110] = 180
    vcd_path = _write_synthetic_vcd3d(tmp_path / "packed.vcd3d.zarr", vol, chunk=64, shard=128)
    reader = occupancy.open_volume(vcd_path)
    box = reader.box((20, 20, 20), 72)
    assert box.shape == (72, 72, 72)
    assert np.array_equal(box, vol[20:92, 20:92, 20:92])
    coords = np.array([[56.0, 56.0, 56.0], [500.0, 56.0, 56.0]])
    _, lost, rep = occupancy.check_and_mask_empty_ct(coords, vcd_path, apart=10.0)
    assert not lost[0]
    assert lost[1]
    assert rep["cells_out_of_bounds"] == 1


def test_cells_below_zero_are_outside():
    vol = np.full((200, 200, 200), 120, dtype=np.uint8)
    yy, xx = np.mgrid[0:12, 0:12]
    coords = np.stack([xx * 10.0 + 40, yy * 10.0 + 40, np.full(xx.shape, 60.0)], axis=-1)
    coords[:, :2, 2] = -5.0
    coords[0, 5] = -1.0
    masked, lost, report = occupancy.check_and_mask_empty_ct(coords, vol)
    assert lost[:, :2].all() and not lost[:, 2:].any()
    assert np.isnan(masked[:, :2]).all()
    assert report["cells_valid_before"] == 143 and report["cells_out_of_bounds"] == 24


def test_reader_forgets_old_pieces(tmp_path: Path):
    pytest.importorskip("vc_delta3d")
    data = np.random.default_rng(3).integers(1, 255, (128, 128, 128), dtype=np.uint8)
    path = _write_synthetic_vcd3d(tmp_path / "p.vcd3d.zarr", data, chunk=64, shard=128)
    small, big = occupancy.open_volume(path), occupancy.open_volume(path)
    small.keep = 2
    for corner in ((0, 0, 0), (40, 40, 40), (70, 0, 50), (0, 0, 0)):
        assert np.array_equal(small.box(corner, 50), big.box(corner, 50))
        assert len(small._cache) <= 2
    assert len(big._cache) == 8


def test_only_the_middle_of_a_cube_is_read():
    """what isn't looked at isn't fetched"""
    vol, asked = occupancy.open_volume(np.full((200, 200, 200), 120, dtype=np.uint8)), []
    box = vol.box
    vol.box = lambda corner, size: asked.append((*corner, size)) or box(corner, size)
    coords = np.array([[100.0, 90.0, 80.0]])
    assert not occupancy.check_and_mask_empty_ct(coords, vol)[1].any()
    assert asked == [(68, 78, 88, 24)]


def test_outermost_sheet_stays():
    """the scan is masked 16 voxels behind the sheet, the sheet itself is there"""
    vol = np.zeros((200, 200, 200), dtype=np.uint8)
    vol[:, :, :116] = 120
    yy, xx = np.mgrid[0:12, 0:12]
    coords = np.stack([np.full(xx.shape, 100.0), yy * 10.0 + 40, xx * 10.0 + 40], axis=-1)
    assert not occupancy.check_and_mask_empty_ct(coords, vol)[1].any()
    coords[..., 0] = 140.0
    assert occupancy.check_and_mask_empty_ct(coords, vol)[1].all()


def _write_plain_volume(path: Path, data: np.ndarray, chunk: int = 64) -> None:
    """Zarr v2 without compression, like the plain volumes of the open data bucket"""
    for k in np.ndindex(*(n // chunk for n in data.shape)):
        file = path / "0" / "/".join(map(str, k))
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data[tuple(slice(i * chunk, (i + 1) * chunk) for i in k)].tobytes())
    meta = {"zarr_format": 2, "shape": data.shape, "chunks": [chunk] * 3, "dtype": "|u1", "dimension_separator": "/"}
    meta |= {"compressor": None, "filters": None, "fill_value": 0, "order": "C"}
    (path / "0" / ".zarray").write_text(json.dumps(meta))


def _serve(monkeypatch, folder: Path, spoil=lambda data: data) -> None:
    """http://scan/ gives the files of a folder, and 403 for a file that isn't there, as some servers do.
    spoil changes the answer for a chunk, or gives the status code to refuse it with."""

    def urlopen(req, timeout=None):
        file, span = folder / req.full_url.removeprefix("http://scan/"), req.get_header("Range", "").removeprefix("bytes=")
        data = file.read_bytes() if file.is_file() else 403
        if span.startswith("-"):
            return io.BytesIO(data[int(span):])  # the index at the end of a shard
        if span:
            start, end = map(int, span.split("-"))
            data = data[start:end + 1]
        if file.name.isdigit():
            data = spoil(data)
        if isinstance(data, int):
            raise urllib.error.HTTPError(req.full_url, data, "", {}, None)
        return io.BytesIO(data)

    monkeypatch.setattr(occupancy.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(occupancy.time, "sleep", lambda seconds: None)


@pytest.mark.parametrize(
    "write, spoil",
    [
        pytest.param(_write_plain_volume, lambda data: data[:-1], id="plain, chunk cut short"),
        pytest.param(_write_plain_volume, lambda data: 403, id="plain, chunk refused"),
        pytest.param(_write_synthetic_vcd3d, lambda data: 403, id="packed, chunk refused"),
        pytest.param(_write_synthetic_vcd3d, lambda data: 404, id="packed, chunk gone"),
    ],
)
def test_failed_read_is_not_missing_papyrus(tmp_path: Path, monkeypatch, write, spoil):
    """papyrus everywhere, but a chunk can't be read: the guard has to stop, not to cut"""
    pytest.importorskip("vc_delta3d")
    write(tmp_path / "volume", np.full((128, 128, 128), 120, dtype=np.uint8))
    coords = np.array([[64.0, 64.0, 64.0]])
    _serve(monkeypatch, tmp_path)
    assert not occupancy.check_and_mask_empty_ct(coords, "http://scan/volume")[1].any()
    _serve(monkeypatch, tmp_path, spoil)
    with pytest.raises(OSError):
        occupancy.check_and_mask_empty_ct(coords, "http://scan/volume")


def test_chunk_that_is_not_there_is_empty(tmp_path: Path, monkeypatch):
    """a plain volume leaves its empty chunks out, and the server says 404 for them"""
    _write_plain_volume(tmp_path / "volume", np.full((128, 128, 128), 120, dtype=np.uint8))
    _serve(monkeypatch, tmp_path, lambda data: 404)
    assert occupancy.check_and_mask_empty_ct(np.array([[64.0, 64.0, 64.0]]), "http://scan/volume")[1].all()
