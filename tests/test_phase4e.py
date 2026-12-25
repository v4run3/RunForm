import pytest

from runform.ml.phase4e import FEATURES, export_split, split_verified


def test_split_csv_rejects_duplicate_evidence_and_preserves_features(tmp_path):
    features, mapping, out = [tmp_path / name for name in ("features.csv", "mapping.csv", "out.csv")]
    features.write_text("sha256,participant_id,partition,contact_frame\na,,unassigned,1\na,,unassigned,2\nb,,unassigned,3\nc,,unassigned,4\n")
    header = "sha256,participant_id,partition,verified,evidence\n"
    source = "a,P1,train,true,fixture\nb,P2,validation,true,fixture\nc,P3,test,true,fixture\n"
    mapping.write_text(header + source + "a,P4,test,true,fixture\n")
    with pytest.raises(ValueError, match="exactly once"):
        export_split(features, mapping, out)
    assert not out.exists()
    mapping.write_text(header + source)
    export_split(features, mapping, out)
    assert out.read_text().count("P1,train") == 2
    assert features.read_text().count("unassigned") == 4
    with pytest.raises(FileExistsError):
        export_split(features, mapping, out)


def test_split_requires_documented_people_and_blocks_cross_video_leakage():
    rows = [{"sha256": key} for key in "aabcd"]
    mapping = {key: dict(participant_id=person, partition=part, verified=True, evidence="test fixture")
               for key, person, part in zip("abcd", "1123", ("train", "train", "validation", "test"))}
    out = split_verified(rows, mapping)
    assert [r["partition"] for r in out] == ["train"]*3 + ["validation", "test"]
    assert "participant_id" not in FEATURES and "partition" not in FEATURES
    for invalid in (dict(partition="test"), dict(evidence=""), dict(verified=False), dict(participant_id="")):
        with pytest.raises(ValueError):
            split_verified(rows, {**mapping, "b": {**mapping["b"], **invalid}})
    with pytest.raises(ValueError):
        split_verified(rows, {})


def test_unmapped_and_empty_test_partition_block_export():
    rows = [{"sha256": k} for k in "abc"]
    mapping = {k: dict(participant_id=k, partition="train", verified=True, evidence="fixture") for k in "ab"}
    with pytest.raises(ValueError):
        split_verified(rows, mapping)
    with pytest.raises(ValueError):
        split_verified(rows[:2], mapping)
