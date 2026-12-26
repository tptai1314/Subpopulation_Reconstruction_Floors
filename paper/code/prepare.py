"""Encode local public benchmark files into separate reference and training inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np
from PIL import Image


def fraction(key):
    raw = hashlib.sha256(key.encode("utf-8")).digest()[:8]
    return int.from_bytes(raw, "big") / 2**64


def image_features(image):
    image = image.convert("L").resize((8, 8), Image.Resampling.BOX)
    return (np.asarray(image, dtype=float).reshape(-1) / 255).tolist()


def partition(key):
    position = fraction(key)
    return "reference" if position < 0.1 else "validation" if position < 0.2 else "training"


def celeba(root, keep):
    identities = dict(line.split() for line in (root / "identity_CelebA.txt").read_text().splitlines())
    with (root / "list_attr_celeba.txt").open() as rows:
        next(rows)
        names = next(rows).split()
        group_col = names.index("Smiling")
        label_col = names.index("Eyeglasses")
        for line in rows:
            name, *values = line.split()
            if fraction("cap:" + name) >= keep:
                continue
            split = partition("celeba:identity:" + identities[name])
            with Image.open(root / "img_align_celeba" / name) as image:
                features = image_features(image)
            yield split, "smiling" if values[group_col] == "1" else "unsmiling", int(values[label_col] == "1"), features


def cifar(root, keep, cat_keep):
    files = [root / f"data_batch_{i}.bin" for i in range(1, 6)] + [root / "test_batch.bin"]
    for path in files:
        with path.open("rb") as records:
            index = 0
            while raw := records.read(3073):
                if len(raw) != 3073 or raw[0] > 9:
                    raise ValueError("Invalid CIFAR-10 binary batch")
                key = f"cifar:{path.name}:{index}"
                index += 1
                label = raw[0]
                if fraction("cap:" + key) >= keep or (label == 3 and fraction("cat:" + key) >= cat_keep):
                    continue
                rgb = np.frombuffer(raw, dtype=np.uint8, offset=1).reshape(3, 32, 32).transpose(1, 2, 0)
                split = "training"
                if path.name == "test_batch.bin":
                    split = "reference" if fraction("holdout:" + key) < 0.5 else "validation"
                yield split, "cat" if label == 3 else "other", label, image_features(Image.fromarray(rgb))


def acs(path, axis, keep):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["ST"].strip().zfill(2) != "06":
                raise ValueError("Expected California person records")
            key = row["SERIALNO"].strip() + ":" + row["SPORDER"].strip()
            if fraction("cap:acs:" + key) >= keep or int(row["AGEP"]) < 16:
                continue
            # Public code-range scales, independent of the other records.
            age, school = int(row["AGEP"]), int(row["SCHL"])
            hours = int(row["WKHP"]) if row["WKHP"].strip() else 0
            if not (16 <= age <= 99 and 1 <= school <= 24 and 0 <= hours <= 99):
                raise ValueError("Unexpected ACS code for age, schooling or hours")
            features = [(age - 16) / 83, (school - 1) / 23, hours / 99]
            group = ("race_" + str(int(row["RAC1P"]))) if axis == "acs_race" else ("sex_" + str(int(row["SEX"])))
            label = int(int(row["ESR"]) in (1, 2, 4, 5))
            yield partition("acs:household:" + row["SERIALNO"].strip()), group, label, features


def synthetic():
    for split, seed in [("training", 2521), ("reference", 8101), ("validation", 43523)]:
        generator = random.Random(seed)
        for _ in range(1000):
            minority = generator.random() < 0.1
            x = int(generator.random() < (0.01 if minority else 0.5))
            y = int(generator.random() < (0.8 if x else 0.2))
            yield split, "minority" if minority else "majority", y, [x]


def copy_external(source, writer, columns, valid_groups):
    with source.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["group", *columns]:
            raise ValueError("External reference header must be group,x0,... in the same feature space")
        count = 0
        for row in rows:
            coords = [float(row[name]) for name in columns]
            if row["group"] not in valid_groups or not all(0 <= value <= 1 for value in coords):
                raise ValueError("External reference has an invalid group or coordinate")
            writer.writerow([row["group"], *coords])
            count += 1
        return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["celeba", "cifar", "acs_race", "acs_sex", "synthetic"])
    parser.add_argument("output", type=Path, help="New directory for local experiment inputs")
    parser.add_argument("--input", type=Path, help="Dataset directory, or person CSV for ACS")
    parser.add_argument("--keep", type=float, default=1.0, help="Fixed hash fraction of source records to retain")
    parser.add_argument("--cat-keep", type=float, default=1.0, help="Additional fixed fraction of CIFAR cat records")
    parser.add_argument("--external-public-reference", type=Path)
    parser.add_argument("--reference-provenance", help="Describe external sampling, independence and coordinate encoding")
    parser.add_argument("--external-iid", action="store_true", help="Declare that the documented external public sampling design supports IID inference")
    args = parser.parse_args()
    if not (0 < args.keep <= 1 and 0 < args.cat_keep <= 1):
        parser.error("keep probabilities must lie in (0, 1]")
    if bool(args.external_public_reference) != bool((args.reference_provenance or "").strip()):
        parser.error("external public reference and its provenance must be supplied together")
    if args.external_iid and not args.external_public_reference:
        parser.error("--external-iid applies only to a documented external public reference")
    if args.dataset != "synthetic" and args.input is None:
        parser.error("--input must point to the local dataset")
    if args.dataset != "cifar" and args.cat_keep != 1:
        parser.error("--cat-keep applies to CIFAR only")
    if args.dataset == "synthetic" and args.keep != 1:
        parser.error("--keep applies to benchmark files only")
    if args.output.exists():
        parser.error("output directory already exists")
    if args.dataset == "celeba":
        records, size, classes, groups = celeba(args.input, args.keep), 64, 2, ["smiling", "unsmiling"]
    elif args.dataset == "cifar":
        records, size, classes, groups = cifar(args.input, args.keep, args.cat_keep), 64, 10, ["cat", "other"]
    elif args.dataset.startswith("acs_"):
        groups = [f"race_{i}" for i in range(1, 10)] if args.dataset == "acs_race" else ["sex_1", "sex_2"]
        records, size, classes = acs(args.input, args.dataset, args.keep), 3, 2
    else:
        records, size, classes, groups = synthetic(), 1, 2, ["minority", "majority"]
    columns = [f"x{i}" for i in range(size)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as scratch:
        stage = Path(scratch) / "prepared"
        stage.mkdir()
        with ((stage / "train.csv").open("w", newline="") as train,
              (stage / "reference.csv").open("w", newline="") as reference,
              (stage / "validation.csv").open("w", newline="") as validation):
            train_writer, ref_writer = csv.writer(train), csv.writer(reference)
            val_writer = csv.writer(validation)
            train_writer.writerow(["group", "y", *columns])
            val_writer.writerow(["group", "y", *columns])
            ref_writer.writerow(["group", *columns])
            ref_n, train_n, val_n = 0, 0, 0
            for split, group, label, values in records:
                if group not in groups or not 0 <= label < classes:
                    raise ValueError("Source group or class is outside the prescribed codebook")
                if split == "reference":
                    if args.external_public_reference is None:
                        ref_writer.writerow([group, *values])
                        ref_n += 1
                elif split == "validation":
                    val_writer.writerow([group, label, *values])
                    val_n += 1
                else:
                    train_writer.writerow([group, label, *values])
                    train_n += 1
            if args.external_public_reference:
                ref_n = copy_external(args.external_public_reference, ref_writer, columns, groups)
            if min(ref_n, train_n, val_n) == 0:
                raise ValueError("A partition has no rows after filtering")
        source = ("external_declared" if args.external_public_reference else
                  "known_synthetic_draws" if args.dataset == "synthetic" else "finite_benchmark_split")
        manifest = dict(dataset=args.dataset, features=columns, classes=classes, groups=groups,
                        keep=args.keep, cat_keep=args.cat_keep, reference_source=source,
                        reference_provenance=args.reference_provenance, external_iid=args.external_iid, public_reference_rows=ref_n,
                        public_validation_rows=val_n)
        (stage / "schema.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
