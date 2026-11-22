"""GeoNames gazetteer: reproducible download and conversion to a knowledge graph.

GeoNames (https://www.geonames.org, CC BY 4.0) publishes its gazetteer as
tab-separated dump files at https://download.geonames.org/export/dump/. Those
files are regenerated every day, so by default we download copies archived by
the Internet Archive, pinned by capture time and SHA-256 in
``geonames_snapshots.json`` (the same approach as ``scripts/dbpedia_download.sh``).

The graph mirrors the RDF that GeoNames serves for every feature at
``https://sws.geonames.org/<geonameid>/about.rdf``, restricted to what the dump
files contain, plus one ``geo:asWKT`` point per feature, because GeoRDF2Vec
finds geometries by matching WKT in node labels. See docs/eda/geonames.md.
"""

import base64
import csv
import hashlib
import http.client
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "geonames"
SNAPSHOTS_FILE = Path(__file__).with_name("geonames_snapshots.json")

DUMP_URL = "https://download.geonames.org/export/dump/"
ARCHIVE_URL = "https://web.archive.org/web/{timestamp}id_/{url}"
CDX_URL = "https://web.archive.org/cdx/search/cdx"

DEFAULT_SUBSETS = ("PL",)
FEATURE_CODES_FILE = "featureCodes_en.txt"
HIERARCHY_FILE = "hierarchy.zip"
SHARED_FILES = (FEATURE_CODES_FILE, HIERARCHY_FILE)
SUBSET_PATTERN = re.compile(r"[A-Z]{2}|allCountries|cities(?:500|1000|5000|15000)|no-country")

RETRIES = 5
TIMEOUT = 120
CHUNK = 1 << 20
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}

# Namespaces exactly as used by https://sws.geonames.org/<id>/about.rdf. GeoNames
# mixes http (predicates, gn:Feature) and https (feature class/code values).
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
GN = "http://www.geonames.org/ontology#"
GN_CODES = "https://www.geonames.org/ontology#"
WGS84 = "http://www.w3.org/2003/01/geo/wgs84_pos#"
GEO = "http://www.opengis.net/ont/geosparql#"
FEATURE_IRI = "https://sws.geonames.org/{}/"
PREFIXES = {"rdf": RDF, "gn": GN, "wgs84_pos": WGS84, "geo": GEO}

RDF_TYPE = RDF + "type"
GN_FEATURE = GN + "Feature"
TOPONYM_NAME = GN + "toponymName"
FEATURE_CLASS = GN + "featureClass"
FEATURE_CODE = GN + "featureCode"
COUNTRY_CODE = GN + "countryCode"
POPULATION = GN + "population"
LAT = WGS84 + "lat"
LONG = WGS84 + "long"
ALT = WGS84 + "alt"
AS_WKT = GEO + "asWKT"
PARENT_FEATURE = GN + "parentFeature"
PARENT_COUNTRY = GN + "parentCountry"
ADMIN_LEVELS = (1, 2, 3, 4)
PARENT_ADM = {level: GN + f"parentADM{level}" for level in ADMIN_LEVELS}

PREDICATES = (
    RDF_TYPE, TOPONYM_NAME, FEATURE_CLASS, FEATURE_CODE, COUNTRY_CODE, POPULATION,
    LAT, LONG, ALT, AS_WKT, PARENT_FEATURE, PARENT_COUNTRY, *PARENT_ADM.values(),
)
IRI_PREDICATES = frozenset({RDF_TYPE, FEATURE_CLASS, FEATURE_CODE, PARENT_FEATURE, PARENT_COUNTRY, *PARENT_ADM.values()})

# From the dump's readme.txt.
FEATURE_CLASSES = {
    "A": "country, state, region, ...",
    "H": "stream, lake, ...",
    "L": "parks, area, ...",
    "P": "city, village, ...",
    "R": "road, railroad",
    "S": "spot, building, farm",
    "T": "mountain, hill, rock, ...",
    "U": "undersea",
    "V": "forest, heath, ...",
}
ADMIN_FEATURE_CODES = {f"ADM{level}": level for level in (1, 2, 3, 4, 5)}
# Candidates for gn:parentCountry, most preferred first. PCLIX (a section of a
# country) and PCLH (historical) are deliberately absent.
COUNTRY_FEATURE_CODES = ("PCLI", "PCLD", "PCLF", "PCLS", "PCL", "TERR")


class SnapshotError(RuntimeError):
    """A dump file is missing a pinned snapshot or does not match it."""


class Feature(NamedTuple):
    """One row of a GeoNames dump file (the 'geoname' table in readme.txt)."""

    geonameid: str
    name: str
    asciiname: str
    alternatenames: str
    latitude: str
    longitude: str
    feature_class: str
    feature_code: str
    country_code: str
    cc2: str
    admin1_code: str
    admin2_code: str
    admin3_code: str
    admin4_code: str
    population: str
    elevation: str
    dem: str
    timezone: str
    modification_date: str


# --- download -----------------------------------------------------------------


def subset_file(subset: str) -> str:
    if not SUBSET_PATTERN.fullmatch(subset):
        raise ValueError(
            f"unknown GeoNames subset {subset!r}: use an ISO country code (PL, CZ, ...), "
            "allCountries, cities500, cities1000, cities5000, cities15000 or no-country"
        )
    return f"{subset}.zip"


def required_files(subsets: Iterable[str]) -> list[str]:
    return [*SHARED_FILES, *(subset_file(subset) for subset in subsets)]


def dump_url(name: str) -> str:
    return DUMP_URL + name


def archive_url(name: str, timestamp: str) -> str:
    return ARCHIVE_URL.format(timestamp=timestamp, url=dump_url(name))


def load_snapshots(path: Path = SNAPSHOTS_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["files"]


def save_snapshots(files: dict, path: Path = SNAPSHOTS_FILE) -> None:
    document = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    document["files"] = dict(sorted(files.items()))
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _retrying(action, what: str):
    for attempt in range(1, RETRIES + 1):
        try:
            return action()
        except urllib.error.HTTPError as error:
            if error.code not in TRANSIENT_HTTP_CODES or attempt == RETRIES:
                raise
            reason = f"HTTP {error.code}"
        except (OSError, http.client.HTTPException) as error:
            if attempt == RETRIES:
                raise
            reason = str(error) or type(error).__name__
        delay = 10 * attempt
        print(f"  {what}: {reason}; retrying in {delay}s", file=sys.stderr)
        time.sleep(delay)


def _download(url: str, destination: Path, expected_sha256: str | None = None,
              expected_sha1: str | None = None) -> tuple[str, int]:
    """Stream ``url`` to ``destination``, replacing it only once the bytes verify.

    ``expected_sha1`` is base32-encoded, the format of the Wayback CDX digest.
    Returns the SHA-256 (hex) and size of the downloaded file.
    """
    partial = destination.with_name(destination.name + ".part")

    def attempt():
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT) as response, partial.open("wb") as handle:
                total = int(response.headers.get("Content-Length") or 0) or None
                sha256, sha1, size = hashlib.sha256(), hashlib.sha1(), 0
                with tqdm(total=total, unit="B", unit_scale=True, desc=destination.name,
                          leave=False, disable=None) as bar:
                    while chunk := response.read(CHUNK):
                        handle.write(chunk)
                        sha256.update(chunk)
                        sha1.update(chunk)
                        size += len(chunk)
                        bar.update(len(chunk))
            if total is not None and size != total:
                raise ConnectionError(f"incomplete download ({size} of {total} bytes)")
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        return sha256.hexdigest(), base64.b32encode(sha1.digest()).decode("ascii"), size

    sha256, sha1, size = _retrying(attempt, url)
    try:
        for expected, actual, kind in ((expected_sha256, sha256, "SHA-256"), (expected_sha1, sha1, "SHA-1")):
            if expected is not None and actual != expected:
                raise SnapshotError(
                    f"{kind} mismatch for {url}\n  expected: {expected}\n  actual:   {actual}"
                )
        check_archive(partial, destination.name)
    except SnapshotError:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, destination)
    return sha256, size


def check_archive(path: Path, name: str) -> None:
    """Reject a ``<stem>.zip`` download that is not a zip holding ``<stem>.txt``."""
    if not name.endswith(".zip"):
        return
    member = name.removesuffix(".zip") + ".txt"
    try:
        with zipfile.ZipFile(path) as archive:
            archive.getinfo(member)
    except (zipfile.BadZipFile, KeyError) as error:
        raise SnapshotError(f"{name} is not a GeoNames archive containing {member} ({error})") from error


def generated_on(path: Path) -> str | None:
    """Date GeoNames wrote the dump, taken from the zip member timestamp."""
    if path.suffix != ".zip":
        return None
    with zipfile.ZipFile(path) as archive:
        year, month, day, *_ = archive.getinfo(path.stem + ".txt").date_time
    return date(year, month, day).isoformat()


def latest_capture(name: str) -> tuple[str, str] | None:
    """Newest Wayback Machine capture of a dump file as (timestamp, base32 SHA-1)."""
    query = urllib.parse.urlencode({
        "url": dump_url(name).split("://", 1)[1],
        "output": "json",
        "fl": "timestamp,digest",
        "filter": "statuscode:200",
        "limit": "-1",
    })

    def attempt():
        with urllib.request.urlopen(f"{CDX_URL}?{query}", timeout=TIMEOUT) as response:
            return json.load(response)

    rows = _retrying(attempt, "Wayback CDX query")
    if len(rows) < 2:
        return None
    timestamp, digest = rows[-1]
    return timestamp, digest


def _read_manifest(raw_dir: Path) -> dict:
    path = raw_dir / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _record(raw_dir: Path, name: str, entry: dict) -> None:
    manifest = _read_manifest(raw_dir)
    manifest[name] = entry
    (raw_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def check_pinned(names: Iterable[str], snapshots: dict) -> None:
    """Fail before downloading anything if some file has no pinned snapshot."""
    missing = [name for name in names if name not in snapshots]
    if not missing:
        return
    subsets = " ".join(name.removesuffix(".zip") for name in missing if name not in SHARED_FILES)
    option = f" --subsets {subsets}" if subsets else ""
    raise SnapshotError(
        f"no pinned snapshot for {', '.join(missing)} in "
        f"{SNAPSHOTS_FILE.relative_to(REPO_ROOT).as_posix()}.\n"
        "  Pin the newest Internet Archive capture (then commit the snapshots file):\n"
        f"    uv run python -m lemb_bench.download_geonames --pin{option}\n"
        "  or download today's version from geonames.org (not reproducible by others):\n"
        f"    uv run python -m lemb_bench.download_geonames --source geonames{option}"
    )


def fetch(name: str, raw_dir: Path, source: str = "archive", force: bool = False,
          snapshots: dict | None = None) -> dict:
    """Download one dump file into ``raw_dir`` and record where it came from.

    ``source="archive"`` uses the pinned snapshot and skips files that already
    match it; ``source="geonames"`` always downloads today's version.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / name
    if source == "archive":
        snapshots = load_snapshots() if snapshots is None else snapshots
        check_pinned([name], snapshots)
        pin = snapshots[name]
        url = archive_url(name, pin["wayback_timestamp"])
        if not force and path.exists() and sha256_of(path) == pin["sha256"]:
            print(f"{name}: already downloaded (snapshot {pin['wayback_timestamp']})")
            return _read_manifest(raw_dir).get(name, {"source": source, "url": url, "sha256": pin["sha256"]})
        print(f"{name}: downloading snapshot {pin['wayback_timestamp']} from the Internet Archive")
        sha256, size = _download(url, path, expected_sha256=pin["sha256"])
    elif source == "geonames":
        url = dump_url(name)
        print(f"{name}: downloading today's version from geonames.org (not pinned)")
        sha256, size = _download(url, path)
    else:
        raise ValueError(f"unknown source {source!r}")
    entry = {"source": source, "url": url, "sha256": sha256, "bytes": size,
             "retrieved": date.today().isoformat()}
    _record(raw_dir, name, entry)
    return entry


def pin(names: Iterable[str], raw_dir: Path, snapshots_path: Path = SNAPSHOTS_FILE) -> list[str]:
    """Pin the newest Wayback capture of each unpinned file and download it.

    Returns the newly pinned names; files that already have a pin are left alone.
    """
    snapshots = load_snapshots(snapshots_path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    pinned = []
    for name in names:
        if name in snapshots:
            continue
        capture = latest_capture(name)
        if capture is None:
            raise SnapshotError(
                f"the Internet Archive has no capture of {dump_url(name)}.\n"
                f"  Request one at https://web.archive.org/save/{dump_url(name)} and retry,\n"
                "  or use --source geonames (not reproducible by others)."
            )
        timestamp, sha1 = capture
        url = archive_url(name, timestamp)
        print(f"{name}: pinning snapshot {timestamp}")
        sha256, size = _download(url, raw_dir / name, expected_sha1=sha1)
        snapshots[name] = {"wayback_timestamp": timestamp, "sha256": sha256, "bytes": size}
        save_snapshots(snapshots, snapshots_path)
        _record(raw_dir, name, {"source": "archive", "url": url, "sha256": sha256, "bytes": size,
                                "retrieved": date.today().isoformat()})
        pinned.append(name)
    return pinned


def ensure_downloaded(subsets: Iterable[str], data_dir: Path) -> dict:
    """Download missing files from pinned snapshots and describe every input file.

    Files that are already present are used as they are, even if they do not
    match a pinned snapshot (for example after ``--source geonames``); a
    warning is printed because such results are not reproducible by others.
    """
    raw_dir = data_dir / "raw"
    snapshots = load_snapshots()
    names = required_files(subsets)
    check_pinned([name for name in names if not (raw_dir / name).exists()], snapshots)
    provenance = {}
    for name in names:
        path = raw_dir / name
        if not path.exists():
            fetch(name, raw_dir, snapshots=snapshots)
        sha256 = sha256_of(path)
        pin = snapshots.get(name)
        if pin is not None and pin["sha256"] == sha256:
            info = {"snapshot": pin["wayback_timestamp"], "url": archive_url(name, pin["wayback_timestamp"])}
        else:
            recorded = _read_manifest(raw_dir).get(name, {})
            info = {"snapshot": None, "url": recorded.get("url"), "retrieved": recorded.get("retrieved")}
            print(f"warning: {path} is not a pinned snapshot; others cannot reproduce results "
                  "built from it (see docs/eda/geonames.md)", file=sys.stderr)
        provenance[name] = {"sha256": sha256, "generated": generated_on(path), **info}
    return provenance


# --- reading ------------------------------------------------------------------


def iter_features(path: Path) -> Iterator[Feature]:
    """Stream the rows of a dump archive such as PL.zip without extracting it."""
    member = path.stem + ".txt"
    with zipfile.ZipFile(path) as archive, archive.open(member) as raw:
        lines = io.TextIOWrapper(raw, encoding="utf-8", newline="")
        reader = csv.reader(lines, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            if len(row) != len(Feature._fields):
                raise ValueError(
                    f"{path.name}:{reader.line_num}: expected {len(Feature._fields)} columns, found {len(row)}"
                )
            yield Feature(*row)


def load_features(subsets: Iterable[str], raw_dir: Path) -> list[Feature]:
    """Read the given subsets; a feature listed in several of them is kept once."""
    features, seen = [], set()
    for subset in subsets:
        for feature in iter_features(raw_dir / subset_file(subset)):
            if feature.geonameid not in seen:
                seen.add(feature.geonameid)
                features.append(feature)
    return features


def read_feature_codes(path: Path) -> dict[str, tuple[str, str]]:
    """Map 'P.PPL' -> (name, description) from featureCodes_en.txt."""
    codes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and "." in parts[0]:
            codes[parts[0]] = (parts[1].strip(), parts[2].strip() if len(parts) > 2 else "")
    return codes


def read_hierarchy_parents(path: Path, ids: set[str]) -> dict[str, tuple[str, ...]]:
    """Map each child in ``ids`` to its parents from the non-ADM edges of hierarchy.zip.

    'ADM' edges restate the admin codes, which we resolve directly. The other
    edges were entered by users (e.g. a city district or a hotel -> its city,
    a country -> the EU) and are what sws.geonames.org publishes as
    gn:parentFeature. Parents may lie outside ``ids``; GeoNamesGraph drops those.
    """
    parents: dict[str, set[str]] = {}
    with zipfile.ZipFile(path) as archive, archive.open("hierarchy.txt") as raw:
        lines = io.TextIOWrapper(raw, encoding="utf-8", newline="")
        for row in csv.reader(lines, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) < 2:
                continue
            parent, child, kind = row[0], row[1], row[2] if len(row) > 2 else ""
            if kind != "ADM" and parent != child and child in ids:
                parents.setdefault(child, set()).add(parent)
    return {child: tuple(sorted(found, key=int)) for child, found in parents.items()}


# --- graph --------------------------------------------------------------------


def feature_iri(geonameid: str) -> str:
    return FEATURE_IRI.format(geonameid)


def expand(name: str) -> str:
    """'gn:population' -> full IRI; full IRIs are returned unchanged."""
    prefix, colon, local = name.partition(":")
    return PREFIXES[prefix] + local if colon and prefix in PREFIXES else name


def compact(iri: str) -> str:
    for prefix, namespace in PREFIXES.items():
        if iri.startswith(namespace):
            return f"{prefix}:{iri[len(namespace):]}"
    return iri


def admin_level(feature: Feature) -> int | None:
    """1-5 for ADM1-ADM5 features, None otherwise (including ADMnH and ADMD)."""
    return ADMIN_FEATURE_CODES.get(feature.feature_code) if feature.feature_class == "A" else None


def admin_key(feature: Feature, level: int) -> tuple[str, ...]:
    codes = (feature.admin1_code, feature.admin2_code, feature.admin3_code, feature.admin4_code)
    return (feature.country_code, *codes[:level])


@dataclass(frozen=True)
class Parents:
    country: str | None = None
    adm: dict[int, str] = field(default_factory=dict)
    features: tuple[str, ...] = ()
    # Where gn:parentFeature comes from: 'hierarchy', 'ADM1'..'ADM4', 'country',
    # 'hierarchy-outside' (hierarchy parents exist, none loaded) or None.
    feature_source: str | None = None


class GeoNamesGraph:
    """Resolves GeoNames parents and emits the triples of each feature.

    As described in the dump's readme, the admin parent of a feature is the
    ADMn feature with the same country code and admin1..adminN codes. As on
    sws.geonames.org, gn:parentFeature is the hierarchy.zip parent(s) when
    there are any, else the deepest admin parent, else the country. Parents
    are only resolved within the loaded features, so no edge leaves the graph.
    """

    def __init__(self, features: list[Feature], hierarchy_parents: dict[str, tuple[str, ...]] | None = None):
        self.features = features
        self.ids = {feature.geonameid for feature in features}
        self.hierarchy_parents = hierarchy_parents or {}
        self.admins: dict[tuple[str, ...], str] = {}
        self.duplicate_admin_keys = 0
        rank = {code: index for index, code in enumerate(COUNTRY_FEATURE_CODES)}
        countries: dict[str, tuple[int, int]] = {}
        for feature in features:
            if feature.feature_class != "A":
                continue
            if feature.feature_code in rank and feature.country_code:
                candidate = (rank[feature.feature_code], int(feature.geonameid))
                if candidate < countries.get(feature.country_code, (len(rank), 0)):
                    countries[feature.country_code] = candidate
            level = admin_level(feature)
            if level not in ADMIN_LEVELS:
                continue
            key = admin_key(feature, level)
            if not key[-1]:
                continue
            if key in self.admins:
                self.duplicate_admin_keys += 1
                if int(feature.geonameid) >= int(self.admins[key]):
                    continue
            self.admins[key] = feature.geonameid
        self.countries = {code: str(geonameid) for code, (_, geonameid) in countries.items()}

    def parents(self, feature: Feature) -> Parents:
        own_level = admin_level(feature)
        adm = {}
        for level in ADMIN_LEVELS:
            # An ADMn feature is not its own parent, nor a child of lower levels.
            if own_level is not None and level >= own_level:
                break
            key = admin_key(feature, level)
            parent = self.admins.get(key) if key[-1] else None
            if parent is not None and parent != feature.geonameid:
                adm[level] = parent
        country = self.countries.get(feature.country_code)
        if country == feature.geonameid:
            country = None
        if feature.geonameid in self.hierarchy_parents:
            # Falling back to the admin parent here would state a parent that
            # GeoNames does not publish, so outside parents leave no edge.
            loaded = tuple(p for p in self.hierarchy_parents[feature.geonameid] if p in self.ids)
            return Parents(country, adm, loaded, "hierarchy" if loaded else "hierarchy-outside")
        if adm:
            deepest = max(adm)
            return Parents(country, adm, (adm[deepest],), f"ADM{deepest}")
        if country is not None:
            return Parents(country, adm, (country,), "country")
        return Parents(None, adm)

    def feature_triples(self, feature: Feature, parents: Parents) -> Iterator[tuple[str, str, str]]:
        subject = feature_iri(feature.geonameid)
        yield subject, RDF_TYPE, GN_FEATURE
        if feature.name:
            yield subject, TOPONYM_NAME, feature.name
        if feature.feature_class:
            yield subject, FEATURE_CLASS, GN_CODES + feature.feature_class
            if feature.feature_code:
                yield subject, FEATURE_CODE, f"{GN_CODES}{feature.feature_class}.{feature.feature_code}"
        if feature.country_code:
            yield subject, COUNTRY_CODE, feature.country_code
        # GeoNames uses 0 for an unknown population and omits it from its RDF.
        if feature.population not in ("", "0"):
            yield subject, POPULATION, feature.population
        if feature.latitude and feature.longitude:
            yield subject, LAT, feature.latitude
            yield subject, LONG, feature.longitude
            yield subject, AS_WKT, f"POINT ({feature.longitude} {feature.latitude})"
        if feature.elevation:
            yield subject, ALT, feature.elevation
        for parent in parents.features:
            yield subject, PARENT_FEATURE, feature_iri(parent)
        if parents.country is not None:
            yield subject, PARENT_COUNTRY, feature_iri(parents.country)
        for level, parent in sorted(parents.adm.items()):
            yield subject, PARENT_ADM[level], feature_iri(parent)

    def iter_rows(self) -> Iterator[tuple[Feature, Parents]]:
        for feature in self.features:
            yield feature, self.parents(feature)


def build_graph(subsets: Iterable[str], raw_dir: Path) -> GeoNamesGraph:
    features = load_features(subsets, raw_dir)
    ids = {feature.geonameid for feature in features}
    return GeoNamesGraph(features, read_hierarchy_parents(raw_dir / HIERARCHY_FILE, ids))
