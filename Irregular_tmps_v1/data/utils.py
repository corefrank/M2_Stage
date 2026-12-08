import os
import tarfile
import requests
from pathlib import Path
from typing import Union, Optional
from tqdm import tqdm


def safe_extract(tar: tarfile.TarFile, path: Union[str, Path] = ".", members=None) -> None:
    """Secure extraction to prevent path traversal attacks."""
    path = os.path.abspath(path)
    for member in tar.getmembers():
        member_path = os.path.abspath(os.path.join(path, member.name))
        if not member_path.startswith(path):
            raise Exception("Attempted Path Traversal in Tar File")
    tar.extractall(path=path, members=members)


def download_from_url(
    url: str,
    root: Union[str, Path],
    file_name: Optional[Union[str, Path]] = None,
    chunk_size: int = 256 * 1024,  # 256 KB
    extract_tars: bool = True
) -> None:
    """Download a file from a URL and optionally extract it if it's a tar archive."""
    root = Path(root).expanduser()
    file_name = file_name or url.split("/")[-1]
    fpath = root / file_name

    root.mkdir(parents=True, exist_ok=True)

    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        total = int(r.headers.get('Content-Length', 0))
        with open(fpath, "wb") as f, tqdm(
            desc=f"Downloading {file_name}",
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    f.flush()
                    os.fsync(f.fileno())
                    pbar.update(len(chunk))

    if extract_tars and tarfile.is_tarfile(fpath):
        print(f"Extracting {fpath}...")
        with tarfile.open(fpath) as archive:
            safe_extract(archive, path=root)