"""Create the v2.1 Windows ZIP from a clean PyInstaller build."""

import argparse
from importlib.metadata import distributions
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZIP_DEFLATED, ZipFile


NOTICE_PREFIXES = ("license", "copying", "notice", "third_party")
PRIVATE_DIRECTORIES = {"gamecapture", "ocr_models", ".git"}
PRIVATE_IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".ico"}
MODEL_EXTENSIONS = {".pt", ".pth", ".onnx", ".safetensors"}
OCR_MODELS = {"craft_mlt_25k.pth", "zh_sim_g2.pth"}


def package_files(bundle: Path, *, with_assets: bool) -> list[Path]:
    executable = bundle / "崩崩小助手.exe"
    internal = bundle / "_internal"
    if not executable.is_file() or not internal.is_dir():
        raise ValueError("Expected a PyInstaller B2Console directory")

    files = [executable, *(path for path in sorted(internal.rglob("*")) if path.is_file())]
    for path in files:
        relative = path.relative_to(bundle)
        components = tuple(part.lower() for part in relative.parts)
        if path.resolve().is_relative_to(bundle) and with_assets:
            if (len(components) >= 4 and components[:2] == ("_internal", "gamecapture")
                    and not {"accounts", "data", "runtime", ".git"}.intersection(components[2:])
                    and path.suffix.lower() in {".png", ".jpg", ".jpeg"}):
                continue
            if (len(components) == 3 and components[:2] == ("_internal", "ocr_models")
                    and components[-1] in OCR_MODELS):
                continue
            if components == ("_internal", "assets", "b2console.ico"):
                continue
        if (
            PRIVATE_DIRECTORIES.intersection(components)
            or (len(components) > 1 and components[1] in {"assets", "data", "runtime"})
            or path.suffix.lower() in PRIVATE_IMAGES | MODEL_EXTENSIONS
            or path.name.lower().startswith("opencv_videoio_ffmpeg")
            or not path.resolve().is_relative_to(bundle)
        ):
            raise ValueError(f"Unexpected release input: {relative}")
    return files


def write_notices(archive: ZipFile, root: PurePosixPath, bundled_names: set[str]) -> None:
    for distribution in sorted(distributions(), key=lambda item: item.metadata["Name"].lower()):
        package = distribution.metadata["Name"]
        for item in distribution.files or ():
            if ".." in item.parts or not item.name.lower().startswith(NOTICE_PREFIXES):
                continue
            path = item.locate()
            if path.is_file():
                archive.write(path, str(root / package / item.as_posix()))

    for filename in ("LICENSE_PYTHON.txt", "LICENSE.txt"):
        python_license = Path(sys.base_prefix) / filename
        if python_license.is_file():
            archive.write(python_license, str(root / "Python" / "LICENSE.txt"))
            break

    # Conda's Python can include additional DLLs outside the Python wheel
    # metadata. Match package manifests to the files PyInstaller collected.
    base = Path(sys.base_prefix)
    for record in sorted((base / "conda-meta").glob("*.json")):
        metadata = json.loads(record.read_text(encoding="utf-8"))
        paths = metadata.get("files", ())
        if not any(
            PurePosixPath(name).name.lower() in bundled_names
            and PurePosixPath(name).suffix.lower() in {".dll", ".pyd"}
            for name in paths
        ):
            continue
        cache = metadata.get("extracted_package_dir") or metadata.get("link", {}).get("source")
        license_root = (Path(cache) if cache else base / "pkgs" / record.stem) / "info" / "licenses"
        for path in sorted(license_root.rglob("*")):
            if path.is_file():
                archive.write(path, str(root / "conda" / record.stem / path.relative_to(license_root).as_posix()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--with-assets", action="store_true", help="Include the prepared reference images and OCR models")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    try:
        files = package_files(bundle, with_assets=args.with_assets)
    except ValueError as exc:
        parser.error(str(exc))

    project = Path(__file__).resolve().parent.parent
    root = PurePosixPath("崩崩小助手-v2.1")
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive, "x", compression=ZIP_DEFLATED, compresslevel=3, strict_timestamps=False) as archive:
        for path in files:
            archive.write(path, str(root / path.relative_to(bundle).as_posix()))
        for name in ("LICENSE", "便携版使用说明.txt"):
            archive.write(project / name, str(root / name))
        write_notices(archive, root / "THIRD-PARTY-NOTICES", {path.name.lower() for path in files})


if __name__ == "__main__":
    main()
