"""CPU probe: can MONET's SharePoint folders be listed/downloaded anonymously, and how much disk is there?"""
import shutil
import subprocess
import urllib.parse

import requests

SITE = "https://fbk-my.sharepoint.com/personal/poiesi_fbk_eu"
LINKS = {
    "train": "https://fbk-my.sharepoint.com/:f:/g/personal/poiesi_fbk_eu/Ep7luptKPA1Po6cp4EKLrm4BsgbZGrZjDnynPwvrv3NGOA?e=bcPyYu",
    "val": "https://fbk-my.sharepoint.com/:f:/g/personal/poiesi_fbk_eu/EllAoY1Kp0dGrJMaPEp9sQwBMlf7VUJ3eOooQ_u5W3b4QQ",
    "test": "https://fbk-my.sharepoint.com/:f:/g/personal/poiesi_fbk_eu/EpDYrUNh-QJEpFWU7GE_BGYBDixyG85Q3Fj4AKlwtZHCIw",
}
JSON = {"Accept": "application/json;odata=nometadata"}

for p in ("/kaggle/working", "/tmp"):
    print(p, "free GB", round(shutil.disk_usage(p).free / 1e9, 1))
print(subprocess.run(["df", "-h"], capture_output=True, text=True).stdout)


def ls(s, path, depth=0):
    enc = urllib.parse.quote(path)
    r = s.get(f"{SITE}/_api/web/GetFolderByServerRelativeUrl('{enc}')/Files", headers=JSON, timeout=60)
    print("  " * depth, "files", r.status_code)
    if r.ok:
        for f in r.json()["value"][:20]:
            print("  " * depth, "-", f["Name"], round(int(f["Length"]) / 1e6, 1), "MB", f["ServerRelativeUrl"])
    r = s.get(f"{SITE}/_api/web/GetFolderByServerRelativeUrl('{enc}')/Folders", headers=JSON, timeout=60)
    if r.ok and depth < 2:
        for d in r.json()["value"]:
            print("  " * depth, "+", d["Name"], "items", d["ItemCount"])
            ls(s, d["ServerRelativeUrl"], depth + 1)


for split, link in LINKS.items():
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0"
    r = s.get(link, allow_redirects=True, timeout=60)
    folder = urllib.parse.parse_qs(urllib.parse.urlparse(r.url).query).get("id", [None])[0]
    print(f"\n== {split}: status {r.status_code} cookies {list(s.cookies.keys())} folder {folder}")
    if folder:
        ls(s, folder)
    else:
        print(r.url[:300])
        print(r.text[:800])

for name in ("conservation_drones_test_real.zip",):
    url = f"https://storage.googleapis.com/public-datasets-lila/conservationdrones/v01/{name}"
    h = requests.head(url, timeout=60)
    print("\nBIRDSAI", name, h.status_code, round(int(h.headers.get("content-length", 0)) / 1e9, 2), "GB")
