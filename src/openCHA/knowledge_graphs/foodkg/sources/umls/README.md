# UMLS Source Files

Raw UMLS Metathesaurus files are intentionally excluded from this repository.
The reported graph used UMLS 2025AA from
`umls-2025AA-metathesaurus-full.zip`.
They are subject to the UMLS license and may contain vocabularies with
additional restrictions.

Researchers must obtain authorized access and download the files directly
from the United States National Library of Medicine:

- UMLS: https://www.nlm.nih.gov/research/umls/
- Licensing: https://www.nlm.nih.gov/research/umls/new_users/online_learning/OVR_005.html

## Expected local files

```text
sources/umls/MRCONSO.RRF
sources/umls/MRREL.RRF
sources/umls/MRSTY.RRF
```

These files must remain untracked and must not be committed to GitHub.

The reported source files were timestamped 28 April 2025 and had these
SHA-256 hashes:

```text
MRCONSO.RRF  bfb75116adc9f0308025ea90c05b5c356896198d307687b820979e6bf782f058
MRREL.RRF    44d896e9ff8046b38a0ebd15e40615314e12ef37d0d99901bb3976014b1cbfd7
MRSTY.RRF    2712ae33d6450492a0415ea9d3291dc6cee6e0b19b89df7081044515b69f227a
```

Do not store UMLS credentials or account information in this directory.

## Build

After placing authorized files here, run from the `foodkg` directory:

```bash
python scripts/build_foodkg_general.py --root . --no-usda
```

Use `--no-umls` only for the smaller development smoke test; it does not
reconstruct the FoodSafetyKG used in the reported evaluation.

This repository distributes code and documentation only. Users are
responsible for compliance with the UMLS license and restrictions of each
source vocabulary.

