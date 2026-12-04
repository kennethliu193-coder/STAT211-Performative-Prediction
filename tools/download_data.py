"""Fetch the recorded data file and install it only after SHA-256 verification."""
from pathlib import Path
import hashlib
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'work/heterogeneity/cs-training.csv'
EXPECTED = '1bd46da486a5708c58c7b01a034fae2a13b327f6f7b62ea7ba4fe3b5824b24ac'
URL = 'https://raw.githubusercontent.com/wang-weishuai/GiveMeSomeCredit/main/cs-training.csv'
if TARGET.exists():
    if hashlib.sha256(TARGET.read_bytes()).hexdigest() != EXPECTED:
        raise SystemExit('Existing CSV has a different hash; it has not been overwritten.')
    print('Existing CSV verified.')
else:
    with urllib.request.urlopen(URL, timeout=90) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != EXPECTED:
        raise SystemExit('Downloaded bytes do not match the recorded data. Nothing was installed.')
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(payload)
    print('Downloaded CSV and verified SHA-256.')
