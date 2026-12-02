"""계약(contracts/)과 예시(fixtures/)가 서로 맞는지, 그리고 의미 규칙을 지키는지 검사한다.

다른 모듈도 `validate_*` 함수를 가져다 자기 출력 검사에 쓸 수 있다.
"""
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"
FIXTURES = ROOT / "fixtures"


def _schema(name):
    return json.loads((CONTRACTS / name).read_text(encoding="utf-8"))


_REGISTRY = Registry().with_resources(
    (p.name, Resource.from_contents(json.loads(p.read_text(encoding="utf-8"))))
    for p in CONTRACTS.glob("*.schema.json")
)


def _validator(name):
    return Draft202012Validator(_schema(name), registry=_REGISTRY)


def level_for(score):
    if score is None:
        return "unknown"
    if score >= 80:
        return "high"
    if score >= 60:
        return "elevated"
    if score >= 30:
        return "uncertain"
    return "low"


def validate_analysis_result(r: dict):
    _validator("analysis_result.schema.json").validate(r)
    segs = r["segments"]
    assert [s["id"] for s in segs] == [f"s{i}" for i in range(len(segs))], "구간 ID는 s0부터 순서대로"
    prev_end = 0.0
    for s in segs:
        assert abs(s["start_s"] - prev_end) < 1e-6, f"{s['id']}: 구간이 끊기거나 겹침"
        assert s["start_s"] < s["end_s"] <= r["duration_s"] + 1e-6
        prev_end = s["end_s"]
        assert s["level"] == level_for(s["score"]), f"{s['id']}: level이 score와 불일치"
        assert (s["score"] is None) == (s["raw_score"] is None)
        if s["score"] is not None:
            assert s["score"] == int(s["raw_score"] + 0.5), f"{s['id']}: score는 raw_score half-up 반올림"
    assert abs(prev_end - r["duration_s"]) < 1e-6, "마지막 구간 끝 = duration_s"
    if any(s["score"] is None for s in segs):
        assert r["status"] == "partial", "null 구간이 있으면 status=partial"
    # high_ranges = 이어진 high 구간의 병합
    expected, cur = [], None
    for s in segs:
        if s["score"] is not None and s["score"] >= r["threshold"]:
            if cur and abs(cur["end_s"] - s["start_s"]) < 1e-6:
                cur["end_s"] = s["end_s"]
            else:
                cur = {"start_s": s["start_s"], "end_s": s["end_s"]}
                expected.append(cur)
        else:
            cur = None
    assert r["high_ranges"] == expected, "high_ranges가 threshold 이상 구간의 병합과 불일치"


def validate_evidence(e: dict):
    _validator("evidence.schema.json").validate(e)


def validate_source(s: dict):
    _validator("source.schema.json").validate(s)


def validate_manifest_entry(m: dict):
    _validator("manifest.schema.json").validate(m)
    srcs = sorted(m["sources"], key=lambda x: x["start_s"])
    assert abs(srcs[0]["start_s"]) < 1e-6, "첫 조각은 0초에서 시작"
    for a, b in zip(srcs, srcs[1:]):
        assert abs(a["end_s"] - b["start_s"]) < 1e-6, "조각 사이에 빈틈/겹침"
    assert abs(srcs[-1]["end_s"] - m["duration_s"]) < 1e-6, "마지막 조각 끝 = duration_s"
    for x in srcs:
        assert x["start_s"] < x["end_s"]
        assert x["label"] == (1 if x["id"].startswith("ai_") else 0), "label과 source_id 접두어 불일치"


def _jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.mark.parametrize("line", _jsonl(FIXTURES / "sources_sample.jsonl"))
def test_sources_fixture(line):
    validate_source(line)


@pytest.mark.parametrize("line", _jsonl(FIXTURES / "manifest_sample.jsonl"))
def test_manifest_fixture(line):
    validate_manifest_entry(line)


def test_analysis_result_fixture():
    validate_analysis_result(json.loads((FIXTURES / "analysis_result_sample.json").read_text(encoding="utf-8")))


@pytest.mark.parametrize("name", ["evidence_s3_ready.json", "evidence_s4_unavailable.json"])
def test_evidence_fixture(name):
    validate_evidence(json.loads((FIXTURES / name).read_text(encoding="utf-8")))


@pytest.mark.parametrize("name", ["job_status_running.json", "job_status_failed.json"])
def test_job_status_fixture(name):
    _validator("job_status.schema.json").validate(json.loads((FIXTURES / name).read_text(encoding="utf-8")))


def test_error_fixture():
    _validator("error.schema.json").validate(json.loads((FIXTURES / "error_unsupported.json").read_text(encoding="utf-8")))


@pytest.mark.parametrize("score,level", [(0, "low"), (29, "low"), (30, "uncertain"), (59, "uncertain"),
                                         (60, "elevated"), (79, "elevated"), (80, "high"), (100, "high"),
                                         (None, "unknown")])
def test_level_boundaries(score, level):
    assert level_for(score) == level


def test_level_uses_rounded_score():
    # raw 79.5 → score 80 → high (fixture s4)
    r = json.loads((FIXTURES / "analysis_result_sample.json").read_text(encoding="utf-8"))
    s4 = r["segments"][4]
    assert s4["raw_score"] == 79.5 and s4["score"] == 80 and s4["level"] == "high"
