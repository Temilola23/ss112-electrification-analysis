from pathlib import Path
import urllib.request, urllib.error, zipfile, io, hashlib, argparse

ROOT = Path(__file__).resolve().parent
URL = "https://dataverse.harvard.edu/api/access/dataset/:persistentId/?persistentId=doi:10.7910/DVN/EWW2GX&format=original"
EXPECTED = "2d101f42f7e9705d308b00f21ef2f92e26eddad20ca0ab03c11e4de489dc0dd9"
parser = argparse.ArgumentParser()
parser.add_argument(
    "--archive", type=Path, help="Original Dataverse ZIP downloaded in a browser"
)
args = parser.parse_args()
if args.archive:
    data = args.archive.read_bytes()
else:
    try:
        data = urllib.request.urlopen(
            urllib.request.Request(
                URL, headers={"User-Agent": "SS112-replication/1.0"}
            ),
            timeout=120,
        ).read()
    except urllib.error.HTTPError as e:
        raise SystemExit(
            f"Dataverse returned HTTP {e.code}. Download the original archive from https://doi.org/10.7910/DVN/EWW2GX and rerun: python fetch_data.py --archive /path/to/dataverse_files.zip"
        )
actual = hashlib.sha256(data).hexdigest()
if actual != EXPECTED:
    raise RuntimeError(
        "Archive version differs from the analyzed version; inspect before proceeding: "
        + actual
    )
folder = ROOT / "RESEARCH-WAVE-2/Services/stata-original"
folder.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(data)) as z:
    for name in [
        "dataverse_dataset_MN_2015-12-10.dta",
        "dataverse_dataset_PN_2015-12-12.dta",
    ]:
        (folder / name).write_bytes(z.read(name))
print("Verified original archive", actual)
