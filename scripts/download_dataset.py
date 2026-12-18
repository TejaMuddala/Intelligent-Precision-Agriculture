"""Download official archives on request. Requires substantial disk space."""
import argparse
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

BASE = "https://vitro-testing.com/wp-content/uploads/2022/12/"
FILES = ["cropandweed_annotations"] + [f"cropandweed_images{i}of4" for i in range(1,5)]

def extract_stream(stream, root):
    root = root.resolve()
    with tarfile.open(fileobj=stream, mode="r|*") as archive:
        for member in archive:
            target = (root/member.name).resolve()
            if not target.is_relative_to(root) or not (member.isdir() or member.isfile()):
                raise ValueError(f"Unsafe archive member: {member.name}")
            if member.isdir():
                target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(member) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source,dest)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--annotations-only",action="store_true")
    a = parser.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True,exist_ok=True)
    for name in FILES[:1] if a.annotations_only else FILES:
        print("Downloading and extracting",name,flush=True)
        with urlopen(BASE+name+".tar",timeout=120) as response:
            extract_stream(response,root)
    print("Inspect extracted folders. Arrange images/ and labelIds/CropAndWeed/ under the data root.")

if __name__ == "__main__":
    main()

