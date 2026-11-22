"""Small synthetic inputs shared by the tool demos."""

from pathlib import Path

from lemb_bench.unified import GEOMETRY_PREDICATE, DatasetWriter, point_wkt

EX = "http://example.org/"

# Six cities in two regions far apart; each city is linked to its region and
# the regions to a continent. The task asks for the region of a city.
CITIES = {
    "Warsaw": (21.01, 52.23, "east"), "Lodz": (19.46, 51.76, "east"), "Lublin": (22.57, 51.25, "east"),
    "Lisbon": (-9.14, 38.72, "west"), "Porto": (-8.61, 41.15, "west"), "Faro": (-7.93, 37.02, "west"),
}


def tiny_triples() -> list[tuple[str, str, str]]:
    triples = []
    for city, (lon, lat, region) in CITIES.items():
        triples += [
            (EX + city, EX + "locatedIn", EX + region),
            (EX + city, EX + "type", EX + "City"),
            (EX + city, GEOMETRY_PREDICATE, point_wkt(lon, lat)),
        ]
    triples += [(EX + "east", EX + "partOf", EX + "Europe"), (EX + "west", EX + "partOf", EX + "Europe")]
    return triples


def write_dataset(root: Path, triples, tasks=()) -> Path:
    """Write a prepared dataset; tasks are (name, type, [(entity, label, split)])."""
    with DatasetWriter(root, root.name) as writer:
        for triple in triples:
            writer.triple(*triple)
        for subject, predicate, obj in triples:
            if predicate == GEOMETRY_PREDICATE:
                writer.geometry(subject, obj)
        for name, kind, rows in tasks:
            writer.task(name, kind, rows, name)
        writer.write_manifest(sources={"tests": "helpers.py"}, decisions=["synthetic"])
    return root


def write_tiny_dataset(root: Path) -> Path:
    splits = ["train", "train", "test", "train", "train", "test"]
    rows = [(EX + city, region, split) for (city, (_, _, region)), split in zip(CITIES.items(), splits)]
    return write_dataset(root, tiny_triples(), [("region", "classification", rows)])
