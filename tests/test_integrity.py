"""Verify frozen trained model file hashes."""

import hashlib
import pandas as pd


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def test_model_files(project_root):

    from demo.inference import MODEL_FILES

    assert len(MODEL_FILES) == 7

    for relative in MODEL_FILES.values():

        path = project_root / relative

        assert path.is_file()

        assert path.stat().st_size > 0


def test_frozen_prediction_audit(project_root):

    path = (

        project_root /

        "results/standalone_validation/"

        "frozen_prediction_equivalence.csv"
    )

    audit = pd.read_csv(path)

    assert len(audit) == 7

    assert audit["test_recordings"].sum() == 28518

    assert audit["matching_predictions"].sum() == 28518

    assert audit["mismatched_predictions"].sum() == 0

    assert (audit["status"] == "PASS").all()


def test_model_checksums(project_root):

    import json

    from demo.inference import MODEL_FILES

    manifest_path = (

        project_root /

        "config/model_checksums.json"
    )

    manifest = json.loads(

        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    assert set(manifest) == set(
        MODEL_FILES.values()
    )

    for relative, record in manifest.items():

        path = project_root / relative

        assert path.stat().st_size == record["size_bytes"]

        assert sha256_file(path) == record["sha256"]
