"""Post-transfer CT occupancy masking and local 72^3 block-shift verification.

Adapted from the missing-papyrus guard and local least-squares correlation
cross-check in mh0pe/marks-between-scans (MIT license; Companion Preprint 21:
"Local sub-voxel surface transfer and downstream contrast evaluation across
reconstructed Herculaneum micro-CT volumes").

All volume indexing uses (z, y, x) order while tifxyz coordinates use (x, y, z)
order. Empty/hole sentinels are NaN in memory and -1.0 (float32) in x/y/z.tif,
matching both align.py and VC3D.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, shift as ndi_shift
from scipy.spatial import cKDTree

DEFAULT_BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
DEFAULT_CUBE_SIZE = 72
DEFAULT_APART_VOX = 80.0
DEFAULT_RADIUS_VOX = 200.0
DEFAULT_MIN_VALUE = 1.0
DEFAULT_MIN_OCCUPIED_FRAC = 0.9  # of a whole cube, for the comparison of two scans
DEFAULT_MIN_MIDDLE_FRAC = 0.5  # of the middle third of a cube, for the question whether papyrus is there
DEFAULT_MIN_CORR = 0.85
KEEP_BYTES = 512 * 1024**2  # how much of a scan a reader keeps in memory

_THREAD_LOCAL = threading.local()
_POOLS: dict[int, ThreadPoolExecutor] = {}
_EMPTY_SHARD_OFFSET = 2**64 - 1


def _pool() -> ThreadPoolExecutor:
    return _POOLS.setdefault(os.getpid(), ThreadPoolExecutor(16))


def _normalize_url(path_or_url: str | Path) -> str:
    s = str(path_or_url).rstrip("/")
    if s.startswith("s3://vesuvius-challenge-open-data/"):
        return DEFAULT_BUCKET + s.removeprefix("s3://vesuvius-challenge-open-data/")
    return s


def _is_remote(path_or_url: str) -> bool:
    return path_or_url.startswith(("http://", "https://"))


def _read_bytes(path: str, span: tuple[int, int] | None = None, tries: int = 4, timeout: int = 20, missing=(404,)) -> bytes | None:
    """Read whole file or byte range (start, end inclusive, or (-n, 0) tail) from disk or HTTP(S), None if it isn't there."""
    if not _is_remote(path):
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            if span is not None:
                if span[0] < 0:
                    f.seek(span[0], os.SEEK_END)
                    return f.read(-span[0])
                f.seek(span[0], os.SEEK_SET)
                return f.read(span[1] - span[0] + 1)
            return f.read()

    headers: dict[str, str] = {}
    if span is not None:
        headers["Range"] = f"bytes={span[0]}" if span[0] < 0 else f"bytes={span[0]}-{span[1]}"
    last_err: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(path, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in missing:
                return None
            last_err = e
        except Exception as e:
            last_err = e
        time.sleep(0.4 * (2**i))
    raise OSError(f"could not read {path}: {last_err}")


def _decode_delta3d(data: bytes, chunk_shape: tuple[int, int, int]) -> np.ndarray:
    codec = getattr(_THREAD_LOCAL, "delta3d", None)
    if codec is None:
        from vc_delta3d import Delta3D

        codec = Delta3D()
        _THREAD_LOCAL.delta3d = codec
    return np.frombuffer(bytes(codec.decode(data)), dtype=np.uint8).reshape(chunk_shape)


class _ArrayVolume:
    """Thin box-reader wrapper around an ndarray or zarr.Array in (z, y, x) order."""

    def __init__(self, array: Any, label: str = "<array>"):
        if len(array.shape) != 3:
            raise ValueError(f"expected 3D volume, got shape {array.shape}")
        self.array = array
        self.shape = tuple(int(s) for s in array.shape)
        self.label = label

    def box(self, corner_zyx, size: int | tuple[int, int, int]) -> np.ndarray:
        o = [int(v) for v in corner_zyx]
        n = [int(size)] * 3 if np.isscalar(size) else [int(v) for v in size]
        dtype = getattr(self.array, "dtype", np.uint8)
        out = np.zeros(n, dtype=dtype)
        lo = [max(0, o[i]) for i in range(3)]
        hi = [min(self.shape[i], o[i] + n[i]) for i in range(3)]
        if all(lo[i] < hi[i] for i in range(3)):
            dst = tuple(slice(lo[i] - o[i], hi[i] - o[i]) for i in range(3))
            src = tuple(slice(lo[i], hi[i]) for i in range(3))
            out[dst] = np.asarray(self.array[src])
        return out

    def forget(self) -> None:
        pass


class _ZarrChunkVolume:
    """Chunk-cached reader for Zarr v2 OME-Zarr and Zarr v3 sharded .vcd3d.zarr volumes."""

    def __init__(self, root: str, meta: dict[str, Any], packed: bool, label: str):
        self.root = root.rstrip("/")
        self.packed = packed
        self.label = label
        self.shape = tuple(int(s) for s in meta["shape"])
        self._cache: dict[tuple[int, int, int], np.ndarray | None] = {}
        self._shard_indices: dict[tuple[int, int, int], list[Any]] = {}
        self._lock = threading.Lock()

        if packed:
            shard_cfg = meta["chunk_grid"]["configuration"]["chunk_shape"]
            sharding_codec = next(
                (c for c in meta.get("codecs", []) if c.get("name") == "sharding_indexed"),
                meta["codecs"][0],
            )
            chunk_cfg = sharding_codec["configuration"]["chunk_shape"]
            self.chunk_shape = tuple(int(c) for c in chunk_cfg)
            self.per_shard = tuple(int(s) // int(c) for s, c in zip(shard_cfg, chunk_cfg))
            self.codec = None
            self.sep = "/"
        else:
            if meta.get("dtype") not in ("|u1", "u1", "uint8"):
                raise ValueError(f"unsupported remote zarr v2 dtype: {meta.get('dtype')}")
            self.chunk_shape = tuple(int(c) for c in meta["chunks"])
            self.per_shard = (1, 1, 1)
            self.sep = meta.get("dimension_separator", ".")
            self.codec = None
            if meta.get("compressor"):
                import numcodecs

                self.codec = numcodecs.get_codec(meta["compressor"])
        self.keep = max(64, KEEP_BYTES // int(np.prod(self.chunk_shape)))

    def _shard_index(self, shard_key: tuple[int, int, int]) -> np.ndarray | None:
        with self._lock:
            entry = self._shard_indices.setdefault(shard_key, [threading.Lock(), 0])
        with entry[0]:
            if isinstance(entry[1], int):
                n0, n1, n2 = self.per_shard
                footer_len = n0 * n1 * n2 * 16 + 4
                path = f"{self.root}/c/" + "/".join(map(str, shard_key))
                buf = _read_bytes(path, (-footer_len, 0))
                entry[1] = None if buf is None else np.frombuffer(buf[:-4], "<u8").reshape(n0, n1, n2, 2)
            return entry[1]

    def _fetch_chunk(self, key: tuple[int, int, int]) -> np.ndarray | None:
        if key in self._cache:
            return self._cache[key]
        c = self.chunk_shape
        arr: np.ndarray | None = None
        if all(0 <= key[i] * c[i] < self.shape[i] for i in range(3)):
            if self.packed:
                shard_key = tuple(key[i] // self.per_shard[i] for i in range(3))
                index = self._shard_index(shard_key)
                if index is not None:
                    local_key = tuple(key[i] % self.per_shard[i] for i in range(3))
                    start, size = (int(v) for v in index[local_key])
                    if start != _EMPTY_SHARD_OFFSET:
                        path = f"{self.root}/c/" + "/".join(map(str, shard_key))
                        buf = _read_bytes(path, (start, start + size - 1))
                        if buf is None:
                            raise OSError(f"{path} is gone, but its index lists chunk {key}")
                        arr = _decode_delta3d(buf, c)
            else:
                path = f"{self.root}/" + self.sep.join(map(str, key))
                buf = _read_bytes(path)
                if buf is not None and self.codec is not None:
                    buf = bytes(self.codec.decode(buf))
                expected = c[0] * c[1] * c[2]
                if buf is not None:
                    if len(buf) != expected:
                        raise OSError(f"{path} has {len(buf)} bytes, a chunk of this scan has {expected}")
                    arr = np.frombuffer(buf, dtype=np.uint8).reshape(c)
        with self._lock:
            self._cache[key] = arr
        return arr

    def box(self, corner_zyx, size: int | tuple[int, int, int]) -> np.ndarray:
        o = [int(v) for v in corner_zyx]
        n = [int(size)] * 3 if np.isscalar(size) else [int(v) for v in size]
        c = self.chunk_shape
        out = np.zeros(n, dtype=np.uint8)
        ranges = [range(o[i] // c[i], (o[i] + n[i] - 1) // c[i] + 1) for i in range(3)]
        keys = [(z, y, x) for z in ranges[0] for y in ranges[1] for x in ranges[2]]
        missing = [k for k in dict.fromkeys(keys) if k not in self._cache]
        if missing:
            if len(missing) == 1:
                self._fetch_chunk(missing[0])
            else:
                list(_pool().map(self._fetch_chunk, missing))
        for k in keys:
            a = self._cache.get(k)
            if a is None:
                continue
            lo = [max(o[i], k[i] * c[i]) for i in range(3)]
            hi = [min(o[i] + n[i], (k[i] + 1) * c[i]) for i in range(3)]
            dst = tuple(slice(lo[i] - o[i], hi[i] - o[i]) for i in range(3))
            src = tuple(slice(lo[i] - k[i] * c[i], hi[i] - k[i] * c[i]) for i in range(3))
            out[dst] = a[src]
        with self._lock:
            while len(self._cache) > self.keep:  # the oldest first, a long sheet would fill the memory
                self._cache.pop(next(iter(self._cache)))
        return out

    def forget(self) -> None:
        with self._lock:
            self._cache.clear()


def _is_packed_vcd3d_meta(meta: dict[str, Any]) -> bool:
    for codec in meta.get("codecs", []):
        if codec.get("name") == "sharding_indexed":
            for inner in codec.get("configuration", {}).get("codecs", []):
                if "delta3d" in str(inner.get("name", "")).lower():
                    return True
    return False


def open_volume(source: Any, level: int = 0):
    """Open a local/remote Zarr volume (v2, v3, or .vcd3d.zarr) or wrap an ndarray/zarr.Array."""
    if hasattr(source, "box") and hasattr(source, "shape"):
        return source
    if hasattr(source, "shape") and hasattr(source, "__getitem__") and not isinstance(source, (str, bytes, os.PathLike)):
        return _ArrayVolume(source)

    raw = _normalize_url(source)
    if not _is_remote(raw) and os.path.exists(raw):
        raw = os.path.abspath(raw)

    candidates = [raw, f"{raw}/{level}"]
    for root in candidates:
        z3_buf = _read_bytes(f"{root}/zarr.json", missing=(403, 404))  # some servers say 403 for a file that isn't there
        if z3_buf is not None:
            meta = json.loads(z3_buf)
            if meta.get("node_type") == "group":
                continue
            if root.endswith(".vcd3d.zarr") or root.endswith(f".vcd3d.zarr/{level}") or _is_packed_vcd3d_meta(meta):
                return _ZarrChunkVolume(root, meta, packed=True, label=str(source))
            if not _is_remote(root):
                import zarr

                return _ArrayVolume(zarr.open_array(root, mode="r"), label=str(source))
            import zarr

            return _ArrayVolume(zarr.open_array(root, mode="r"), label=str(source))

        z2_buf = _read_bytes(f"{root}/.zarray", missing=(403, 404))
        if z2_buf is not None:
            if not _is_remote(root):
                import zarr

                return _ArrayVolume(zarr.open_array(root, mode="r"), label=str(source))
            meta = json.loads(z2_buf)
            return _ZarrChunkVolume(root, meta, packed=False, label=str(source))

    raise FileNotFoundError(f"no 3D Zarr array found at {source} (checked level {level})")


def _cell_spacing(coords_xyz: np.ndarray) -> float:
    if coords_xyz.ndim != 3:
        return float("nan")
    dists: list[float] = []
    for axis in (0, 1):
        d = np.linalg.norm(np.diff(coords_xyz, axis=axis), axis=-1)
        finite = d[np.isfinite(d)]
        if finite.size:
            dists.append(float(np.median(finite)))
    return float(np.median(dists)) if dists else float("nan")


def _sample_valid_sites(coords_xyz: np.ndarray, ok: np.ndarray, apart: float) -> tuple[np.ndarray, float]:
    """Return site indices (tuple of index arrays into coords_xyz) spaced roughly `apart` voxels."""
    if coords_xyz.ndim == 3:
        cell = _cell_spacing(coords_xyz)
        if np.isfinite(cell) and cell > 0:
            step = max(1, round(apart / cell))
            apart_eff = max(float(apart), float(cell))
        else:
            step = 1
            apart_eff = float(apart)
        yy, xx = np.where(ok)
        if yy.size == 0:
            return (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)), apart_eff
        stride = coords_xyz.shape[1] // step + 1
        keys = (yy // step).astype(np.int64) * stride + (xx // step).astype(np.int64)
        _, idx = np.unique(keys, return_index=True)
        idx = np.sort(idx)
        return (yy[idx], xx[idx]), apart_eff

    if coords_xyz.ndim == 2:
        pts_idx = np.flatnonzero(ok)
        if pts_idx.size == 0:
            return (np.empty(0, dtype=np.int64),), float(apart)
        if apart <= 0:
            return (pts_idx,), float(apart)
        bins = np.floor(coords_xyz[pts_idx] / apart).astype(np.int64)
        _, idx = np.unique(bins, axis=0, return_index=True)
        idx = np.sort(idx)
        return (pts_idx[idx],), float(apart)

    raise ValueError(f"expected coords_xyz of shape (H, W, 3) or (N, 3), got {coords_xyz.shape}")


def check_and_mask_empty_ct(
    coords_xyz: np.ndarray,
    target_volume: Any,
    *,
    apart: float = DEFAULT_APART_VOX,
    cube_size: int = DEFAULT_CUBE_SIZE,
    radius_vox: float = DEFAULT_RADIUS_VOX,
    min_value: float = DEFAULT_MIN_VALUE,
    min_occupied_frac: float = DEFAULT_MIN_MIDDLE_FRAC,
    min_std: float = 0.0,
    sentinel: float = np.nan,
    level: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Mask transferred coordinates where papyrus is absent on the target CT volume.

    Samples `cube_size^3` boxes roughly every `apart` voxels along the sheet.
    A site counts as occupied when in the middle third of its cube the fraction of
    voxels strictly greater than `min_value` is at least `min_occupied_frac` (and
    `std >= min_std`). The whole cube would be wrong at the outermost sheet, where
    the mask of a scan can end 16 voxels further out (PHerc0814). Valid
    cells outside the volume bounds or farther than `radius_vox` (default 200
    voxels, matching marks-between-scans' 2.5 * apart rule) from the nearest
    occupied site are marked lost and filled with `sentinel` (default NaN).

    Returns (masked_coords_xyz, lost_mask, report).
    """
    pts = np.asarray(coords_xyz, dtype=np.float64).copy()
    if pts.ndim not in (2, 3) or pts.shape[-1] != 3:
        raise ValueError(f"expected coords_xyz of shape (H, W, 3) or (N, 3), got {pts.shape}")

    vol = open_volume(target_volume, level=level)
    shape_zyx = np.asarray(vol.shape, dtype=np.float64)
    ok = np.isfinite(pts).all(axis=-1) & ~(pts == -1).all(axis=-1)  # a hole is NaN or -1 -1 -1, a cell that lands below zero is a cell outside
    lost = np.zeros(ok.shape, dtype=bool)

    if not ok.any():
        report = {
            "target_volume": getattr(vol, "label", str(target_volume)),
            "target_shape_zyx": [int(v) for v in vol.shape],
            "cells_valid_before": 0,
            "cells_masked_empty": 0,
            "cells_valid_after": 0,
            "cells_out_of_bounds": 0,
            "sites_checked": 0,
            "sites_occupied": 0,
            "sites_empty": 0,
            "apart_vox": float(apart),
            "cube_size": int(cube_size),
            "radius_vox": float(radius_vox),
            "min_value": float(min_value),
            "min_occupied_frac": float(min_occupied_frac),
            "min_std": float(min_std),
        }
        return pts, lost, report

    pts_zyx_all = pts[ok][..., ::-1]
    oob_flat = ((pts_zyx_all < 0) | (pts_zyx_all >= shape_zyx)).any(axis=-1)
    oob = np.zeros(ok.shape, dtype=bool)
    oob[ok] = oob_flat

    site_idx, apart_eff = _sample_valid_sites(pts, ok, apart)
    sites_xyz = pts[site_idx]
    half = int(cube_size) // 2
    occupied_xyz: list[np.ndarray] = []

    try:
        for p_xyz in sites_xyz:
            p_zyx = p_xyz[::-1]
            if (p_zyx < 0).any() or (p_zyx >= shape_zyx).any():
                continue
            corner = np.round(p_zyx).astype(np.int64) - half
            cube = vol.box(corner, int(cube_size))
            q = int(cube_size) // 3
            occ_frac = float((cube[q:-q, q:-q, q:-q] > min_value).mean())
            if occ_frac >= min_occupied_frac and (min_std <= 0.0 or float(cube.std()) >= min_std):
                occupied_xyz.append(p_xyz)
    finally:
        vol.forget()

    if occupied_xyz:
        occ_arr = np.asarray(occupied_xyz, dtype=np.float64)
        dists, _ = cKDTree(occ_arr).query(pts[ok])
        lost_flat = oob_flat | (dists > radius_vox)
        lost[ok] = lost_flat
    else:
        lost[ok] = True

    pts[lost] = sentinel
    report = {
        "target_volume": getattr(vol, "label", str(target_volume)),
        "target_shape_zyx": [int(v) for v in vol.shape],
        "cells_valid_before": int(ok.sum()),
        "cells_masked_empty": int(lost.sum()),
        "cells_valid_after": int((ok & ~lost).sum()),
        "cells_out_of_bounds": int(oob.sum()),
        "sites_checked": int(len(sites_xyz)),
        "sites_occupied": int(len(occupied_xyz)),
        "sites_empty": int(len(sites_xyz) - len(occupied_xyz)),
        "apart_vox": float(apart_eff),
        "cube_size": int(cube_size),
        "radius_vox": float(radius_vox),
        "min_value": float(min_value),
        "min_occupied_frac": float(min_occupied_frac),
        "min_std": float(min_std),
    }
    return pts, lost, report


def _copy_if_distinct(src: Path, dst: Path) -> None:
    import shutil

    if src.resolve() != dst.resolve():
        shutil.copy(src, dst)


def mask_extra_file(src: Path, dst: Path, lost_mask: np.ndarray) -> bool:
    """Copy mask.png or mask.tif while zeroing lost cells. Returns True if masked, False if copied raw."""
    if src.name == "mask.png":
        from PIL import Image

        with Image.open(src) as im:
            if (im.height, im.width) != lost_mask.shape:
                _copy_if_distinct(src, dst)
                return False
            arr = np.array(im)
            arr[lost_mask] = 0
            out_im = Image.fromarray(arr)
            if im.mode == "1":
                out_im = out_im.convert("1")
            out_im.save(dst)
        return True

    if src.name == "mask.tif":
        import tifffile

        arr = tifffile.imread(src)
        if arr.shape[:2] == lost_mask.shape:
            arr = arr.copy()
            arr[lost_mask] = 0
            tifffile.imwrite(dst, arr)
            return True
        if arr.ndim == 3 and arr.shape[1:] == lost_mask.shape:
            arr = arr.copy()
            arr[:, lost_mask] = 0
            tifffile.imwrite(dst, arr)
            return True
        _copy_if_distinct(src, dst)
        return False

    _copy_if_distinct(src, dst)
    return False


def mask_tifxyz_dir(
    tifxyz_dir: str | Path,
    target_volume: Any,
    *,
    apart: float = DEFAULT_APART_VOX,
    cube_size: int = DEFAULT_CUBE_SIZE,
    radius_vox: float = DEFAULT_RADIUS_VOX,
    min_value: float = DEFAULT_MIN_VALUE,
    min_occupied_frac: float = DEFAULT_MIN_MIDDLE_FRAC,
    min_std: float = 0.0,
    level: int = 0,
) -> dict[str, Any]:
    """Check CT occupancy for an existing tifxyz folder in place and mask empty cells to -1."""
    import tifffile

    folder = Path(tifxyz_dir)
    coords = np.stack([tifffile.imread(folder / f"{a}.tif") for a in "xyz"], axis=-1).astype(np.float64)
    masked, lost, report = check_and_mask_empty_ct(
        coords,
        target_volume,
        apart=apart,
        cube_size=cube_size,
        radius_vox=radius_vox,
        min_value=min_value,
        min_occupied_frac=min_occupied_frac,
        min_std=min_std,
        sentinel=-1.0,
        level=level,
    )
    out_arr = masked.astype(np.float32)
    for i, a in enumerate("xyz"):
        tifffile.imwrite(folder / f"{a}.tif", out_arr[..., i])

    meta_path = folder / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        valid = np.isfinite(out_arr).all(axis=-1) & (out_arr > 0).all(axis=-1)
        if valid.any():
            meta["bbox"] = [out_arr[valid].min(0).tolist(), out_arr[valid].max(0).tolist()]
        else:
            meta.pop("bbox", None)
        meta_path.write_text(json.dumps(meta, indent=2))

    warnings: list[str] = []
    for name in ("mask.png", "mask.tif"):
        p = folder / name
        if p.exists() and not mask_extra_file(p, p, lost):
            warnings.append(f"{name} shape did not match grid {lost.shape}; left unchanged")
    if warnings:
        report["warnings"] = warnings
    return report


def _zscore(a: np.ndarray) -> np.ndarray:
    m = a - a.mean()
    return m / (m.std() + 1e-9)


def fine_shift_72(
    old_box: np.ndarray,
    new_box: np.ndarray,
    *,
    rounds: int = 6,
    margin: int = 8,
) -> tuple[np.ndarray, float]:
    """Sub-voxel Gauss-Newton least-squares shift between two aligned 3D cubes in (z, y, x).

    Matches shift.fine from mh0pe/marks-between-scans: a returned shift `s` means
    `new_box(x + s) ~= old_box(x)`. Returns `(shift_zyx, correlation)`.
    """
    a = np.asarray(old_box, dtype=np.float32)
    b = np.asarray(new_box, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"expected matching 3D boxes, got {a.shape} and {b.shape}")
    if min(a.shape) <= 2 * margin + 2:
        raise ValueError(f"margin={margin} too large for box shape {a.shape}")
    if a.std() < 1.0 or b.std() < 1.0:
        return np.zeros(3, dtype=np.float64), 0.0

    s = np.zeros(3, dtype=np.float64)
    a_s = gaussian_filter(a, 1.0)
    b_s = gaussian_filter(b, 1.0)
    inside = (slice(margin, -margin),) * 3
    corr = 0.0
    for _ in range(rounds):
        q = ndi_shift(b_s, -s, order=1, mode="nearest")
        a_in = _zscore(a_s[inside])
        q_in = q[inside]
        q_norm = _zscore(q_in)
        denom = float(q_in.std()) + 1e-9
        grads = [g[inside] / denom for g in np.gradient(q)]
        mat = np.array([[(gx * gy).sum() for gy in grads] for gx in grads], dtype=np.float64)
        rhs = np.array([(gx * (a_in - q_norm)).sum() for gx in grads], dtype=np.float64)
        reg = np.eye(3, dtype=np.float64) * (1e-9 + 1e-6 * float(np.trace(mat)))
        delta = np.linalg.solve(mat + reg, rhs)
        s += np.clip(delta, -1.0, 1.0)
        corr = float((a_in * q_norm).mean())
        if float(np.abs(delta).max()) < 1e-3:
            break
    return s, corr


def verify_local_ct_shifts(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
    source_volume: Any,
    target_volume: Any,
    *,
    apart: float = DEFAULT_APART_VOX,
    cube_size: int = DEFAULT_CUBE_SIZE,
    min_value: float = DEFAULT_MIN_VALUE,
    source_min_value: float = 0.0,
    min_occupied_frac: float = DEFAULT_MIN_OCCUPIED_FRAC,
    min_corr: float = DEFAULT_MIN_CORR,
    rounds: int = 6,
    margin: int = 8,
    max_sites: int | None = None,
    level: int = 0,
) -> dict[str, Any]:
    """Cross-check transferred positions with local 72^3 least-squares CT block shifts.

    For each sampled site where both source and target cubes exceed
    `min_occupied_frac`, computes the residual sub-voxel shift `s_zyx` such that
    `target(c_new_box + s) ~= source(c_old)`. A residual norm near 0 confirms
    that the parametric transfer agrees locally with the CT imagery.
    """
    src_pts = np.asarray(source_xyz, dtype=np.float64)
    dst_pts = np.asarray(target_xyz, dtype=np.float64)
    if src_pts.shape != dst_pts.shape or src_pts.ndim not in (2, 3) or src_pts.shape[-1] != 3:
        raise ValueError(f"mismatched source/target coordinate shapes: {src_pts.shape} vs {dst_pts.shape}")

    src_vol = open_volume(source_volume, level=level)
    dst_vol = open_volume(target_volume, level=level)
    ok = (
        np.isfinite(src_pts).all(axis=-1)
        & (src_pts > 0).all(axis=-1)
        & np.isfinite(dst_pts).all(axis=-1)
        & (dst_pts > 0).all(axis=-1)
    )
    site_idx, apart_eff = _sample_valid_sites(dst_pts, ok, apart)
    s_sites = src_pts[site_idx]
    d_sites = dst_pts[site_idx]
    if max_sites is not None and len(s_sites) > max_sites and max_sites > 0:
        pick = np.linspace(0, len(s_sites) - 1, max_sites).round().astype(int)
        s_sites = s_sites[pick]
        d_sites = d_sites[pick]

    half = int(cube_size) // 2
    n_occ = 0
    n_empty = 0
    n_weak = 0
    site_rows: list[dict[str, Any]] = []
    residuals: list[float] = []
    corrs: list[float] = []

    try:
        for p_src_xyz, p_dst_xyz in zip(s_sites, d_sites):
            p_src_zyx = p_src_xyz[::-1]
            p_dst_zyx = p_dst_xyz[::-1]
            o_old = np.round(p_src_zyx).astype(np.int64) - half
            c_old = o_old + cube_size / 2.0
            c_new_pred = p_dst_zyx + (c_old - p_src_zyx)
            o_new = np.round(c_new_pred).astype(np.int64) - half
            c_new_box = o_new + cube_size / 2.0

            a = src_vol.box(o_old, int(cube_size))
            b = dst_vol.box(o_new, int(cube_size))
            if (a > source_min_value).mean() < min_occupied_frac or (b > min_value).mean() < min_occupied_frac:
                n_empty += 1
                continue
            n_occ += 1
            shift_zyx, corr = fine_shift_72(a, b, rounds=rounds, margin=margin)
            found_zyx = c_new_box + shift_zyx
            residual_zyx = found_zyx - c_new_pred
            residual_norm = float(np.linalg.norm(residual_zyx))
            row = {
                "source_xyz": [round(float(v), 2) for v in p_src_xyz],
                "target_xyz": [round(float(v), 2) for v in p_dst_xyz],
                "residual_xyz": [round(float(v), 4) for v in residual_zyx[::-1]],
                "residual_vox": round(residual_norm, 4),
                "corr": round(float(corr), 4),
                "accepted": bool(corr >= min_corr),
            }
            site_rows.append(row)
            if corr >= min_corr:
                residuals.append(residual_norm)
                corrs.append(float(corr))
            else:
                n_weak += 1
    finally:
        src_vol.forget()
        dst_vol.forget()

    return {
        "source_volume": getattr(src_vol, "label", str(source_volume)),
        "target_volume": getattr(dst_vol, "label", str(target_volume)),
        "cube_size": int(cube_size),
        "apart_vox": float(apart_eff),
        "min_corr": float(min_corr),
        "sites_checked": int(len(s_sites)),
        "sites_occupied": int(n_occ),
        "sites_empty": int(n_empty),
        "sites_matched": int(len(residuals)),
        "sites_weak_match": int(n_weak),
        "median_residual_vox": round(float(np.median(residuals)), 4) if residuals else None,
        "p90_residual_vox": round(float(np.percentile(residuals, 90)), 4) if residuals else None,
        "max_residual_vox": round(float(np.max(residuals)), 4) if residuals else None,
        "median_corr": round(float(np.median(corrs)), 4) if corrs else None,
        "sites": site_rows,
    }
