"""Prepare a fixed COCO2017 training subset and the complete validation split."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import sys
import threading
import time
from urllib.parse import urlparse
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
DATA = DATASETS / "coco2017_5k_seed0"
ALLOWED = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com",
           "s3.amazonaws.com"}


def restrict_http():
    """Allow only body-free HTTPS GETs to the public dataset providers, including redirects."""
    import requests
    original = requests.sessions.Session.send

    def guarded_send(self, request, **kwargs):
        parsed = urlparse(request.url)
        if (parsed.scheme != "https" or parsed.hostname not in ALLOWED
                or request.method != "GET" or request.body not in (None, b"", "")):
            raise PermissionError("Dataset downloader blocked an unrelated HTTP request")
        if parsed.hostname == "s3.amazonaws.com" and not parsed.path.startswith("/images.cocodataset.org/"):
            raise PermissionError("Dataset downloader blocked an unrelated S3 bucket")
        return original(self, request, **kwargs)

    requests.sessions.Session.send = guarded_send

    def guard_http_client(event, args):
        if event == "http.client.send":
            connection = args[0]
            target = getattr(connection, "_tunnel_host", None) or connection.host
            if target not in ALLOWED:
                raise PermissionError("Dataset downloader blocked an unrelated HTTP host")
            if bytes(args[1]).startswith((b"POST ", b"PUT ", b"PATCH ", b"DELETE ")):
                raise PermissionError("Dataset downloader permits read-only GET requests")
    sys.addaudithook(guard_http_client)


LOCAL = threading.local()


def session():
    import requests
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    return LOCAL.session


def download(url, target, image=False):
    from PIL import Image
    if target.is_file() and target.stat().st_size > 0:
        if not image:
            return target.stat().st_size
        try:
            with Image.open(target) as im:
                im.verify()
            return target.stat().st_size
        except Exception:
            pass
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    for attempt in range(5):
        try:
            with session().get(url, stream=True, timeout=(20, 90)) as response:
                response.raise_for_status()
                with temporary.open("wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            output.write(chunk)
            if image:
                with Image.open(temporary) as im:
                    im.verify()
            temporary.replace(target)
            return target.stat().st_size
        except Exception:
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--local-only", action="store_true", help="Never download missing files")
    parser.add_argument("--local-images-root", type=Path,
                        help="Existing COCO root, containing images/train2017 or train2017")
    parser.add_argument("--labels-archive", type=Path,
                        default=DATASETS / "coco2017labels-segments.zip")
    args = parser.parse_args()
    restrict_http()
    if args.local_only:
        from offline import configure_local_only
        configure_local_only()
    import yaml

    DATA.mkdir(parents=True, exist_ok=True)
    state_file = DATA / "preparation_status.json"
    started = time.time()

    def state(**fields):
        fields["elapsed_seconds"] = round(time.time() - started, 1)
        fields["updated_at_unix"] = time.time()
        temporary = state_file.with_suffix(".json.part")
        temporary.write_text(json.dumps(fields, indent=2), encoding="utf-8")
        temporary.replace(state_file)
        print(json.dumps(fields), flush=True)

    state(stage="labels", status="running")
    archive = args.labels_archive.resolve()
    if args.local_only and not archive.is_file():
        raise FileNotFoundError(f"Prepare the official label archive locally: {archive}")
    download("https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-segments.zip", archive)
    with zipfile.ZipFile(archive) as zf:
        entries = set(zf.namelist())
        list_entry = next(n for n in entries if PurePosixPath(n).name == "train2017.txt")
        prefix = list_entry[:-len("train2017.txt")]
        all_train = sorted({PurePosixPath(line.strip()).name for line in
                            zf.read(list_entry).decode().splitlines() if line.strip()})
        val_entry = prefix + "val2017.txt"
        all_val = sorted({PurePosixPath(line.strip()).name for line in
                          zf.read(val_entry).decode().splitlines() if line.strip()})
        if len(all_train) != 118287 or len(all_val) != 5000:
            raise ValueError(f"Unexpected COCO split sizes: {len(all_train)}, {len(all_val)}")
        selected = sorted(random.Random(0).sample(all_train, 5000))
        for split, names in (("train2017", selected), ("val2017", all_val)):
            for name in names:
                member = prefix + f"labels/{split}/{Path(name).stem}.txt"
                destination = DATA / "labels" / split / (Path(name).stem + ".txt")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(zf.read(member) if member in entries else b"")
        annotation = next((n for n in entries if n.endswith("annotations/instances_val2017.json")), None)
        if annotation is None:
            raise RuntimeError("Official label archive lacks instances_val2017.json; prepare annotations before training")
        annotation_path = DATA / "annotations" / "instances_val2017.json"
        annotation_path.parent.mkdir(exist_ok=True)
        annotation_path.write_bytes(zf.read(annotation))

    manifest = {
        "seed": 0, "sampling": "random.Random(0).sample(sorted official train image filenames, 5000)",
        "train_population": len(all_train), "train_count": len(selected), "val_count": len(all_val),
        "train_filenames": selected, "val_filenames": all_val,
        "train_list_sha256": hashlib.sha256(("\n".join(selected) + "\n").encode()).hexdigest(),
        "label_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "image_base_url": "https://s3.amazonaws.com/images.cocodataset.org/",
        "labels": "Ultralytics official COCO2017 segmentation labels; baseline supports CopyPaste",
    }
    (DATA / "subset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    jobs = [(split, name) for split, names in (("train2017", selected), ("val2017", all_val)) for name in names]
    if args.local_only:
        import shutil
        for split, names in (("train2017", selected), ("val2017", all_val)):
            image_archive = DATASETS / (split + ".zip")
            with (zipfile.ZipFile(image_archive) if image_archive.is_file() else nullcontext()) as image_zip:
                for name in names:
                    destination = DATA / "images" / split / name
                    if destination.is_file():
                        continue
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    candidates = [] if args.local_images_root is None else [
                        args.local_images_root / "images" / split / name,
                        args.local_images_root / split / name,
                    ]
                    original = next((p for p in candidates if p.is_file()), None)
                    if original:
                        shutil.copyfile(original, destination)
                    elif image_zip:
                        destination.write_bytes(image_zip.read(f"{split}/{name}"))
                    else:
                        raise FileNotFoundError(f"Missing local image: {split}/{name}")
    state(stage="images", status="running", completed=0, total=len(jobs))
    total_bytes = 0
    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download,
                              f"https://s3.amazonaws.com/images.cocodataset.org/{split}/{name}",
                              DATA / "images" / split / name, True): (split, name)
                   for split, name in jobs}
        for future in as_completed(futures):
            total_bytes += future.result()
            completed += 1
            if completed % 100 == 0 or completed == len(jobs):
                state(stage="images", status="running", completed=completed, total=len(jobs),
                      bytes_available=total_bytes)

    for split, names, filename in (("train2017", selected, "train5000_seed0.txt"),
                                   ("val2017", all_val, "val2017.txt")):
        (DATA / filename).write_text("\n".join((DATA / "images" / split / n).as_posix() for n in names)
                                     + "\n", encoding="utf-8")
    template = ROOT / "repos/yolov13/ultralytics/cfg/datasets/coco.yaml"
    config = yaml.safe_load(template.read_text(encoding="utf-8"))
    config.update(path=DATA.as_posix(), train="train5000_seed0.txt", val="val2017.txt")
    config.pop("download", None)
    output = DATA / "coco5k.yaml"
    output.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    state(stage="complete", status="ready", completed=completed, total=len(jobs),
          bytes_available=total_bytes, dataset_yaml=str(output), train_count=5000, val_count=5000,
          train_list_sha256=manifest["train_list_sha256"])


if __name__ == "__main__":
    main()
