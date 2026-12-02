"""발표 녹화 전 점검: 떠 있는 서버에 데모 영상을 올려 끝까지 도는지 확인한다.

    uv run python -m backend.demo_check                         # 기본 데모 영상
    uv run python -m backend.demo_check 경로.mp4 --url http://127.0.0.1:8000

확인: 업로드 → 완료 → 결과·근거가 계약을 지키는지 → 근거 이미지·영상 Range 응답 → 처리 시간. 실패하면 종료코드 1.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx

from data.common import DATA
from tests.test_contracts import validate_analysis_result, validate_evidence


def main():
    ap = argparse.ArgumentParser()
    demos = sorted((DATA / "demo").glob("*.mp4"))
    ap.add_argument("video", nargs="?", default=str(demos[-1]) if demos else None)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--keep", action="store_true", help="점검 후 작업을 지우지 않는다")
    args = ap.parse_args()
    if not args.video:
        sys.exit("데모 영상이 없습니다. 경로를 인자로 주세요.")
    api = f"{args.url}/api/v1"
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  ✓ " if cond else "  ✗ ") + msg)
        ok &= bool(cond)

    with httpx.Client(timeout=60) as c:
        h = c.get(f"{api}/health").json()
        print(f"서버: 예측기 {h['predictor']}, 대기열 {h['queue']}")
        check(h["predictor"] == "real", "실제 모델로 떠 있음 (스텁이면 scripts/start_web.ps1 -Real)")
        t0 = time.time()
        with open(args.video, "rb") as f:
            r = c.post(f"{api}/jobs", files={"file": (Path(args.video).name, f, "video/mp4")})
        check(r.status_code == 202, f"업로드 202 ({r.status_code})")
        job = r.json()["job_id"]
        while True:
            st = c.get(f"{api}/jobs/{job}").json()
            if st["status"] in ("completed", "partial", "failed"):
                break
            time.sleep(0.5)
        check(st["result_ready"], f"분석 완료 ({st['status']}, {time.time() - t0:.1f}초)")
        if not st["result_ready"]:
            print("  오류:", st["error"])
            sys.exit(1)
        res = c.get(f"{api}/jobs/{job}/result").json()
        try:
            validate_analysis_result(res)
            check(True, f"결과 계약 통과 (구간 {len(res['segments'])}개, 80점 이상 {len(res['high_ranges'])}곳, 모델 {res['model_version']})")
        except Exception as e:  # noqa: BLE001
            check(False, f"결과 계약 위반: {e}")
        ready = [s for s in res["segments"] if s["evidence_status"] == "ready"]
        check(len(ready) > 0, f"근거가 있는 구간 {len(ready)}개")
        for s in ready[:3]:
            ev = c.get(f"{api}/jobs/{job}/segments/{s['id']}/evidence").json()
            validate_evidence(ev)
            imgs = [a for fr in ev["frames"] for a in (fr["image_asset_id"], fr["heatmap_asset_id"]) if a]
            codes = [c.get(f"{api}/jobs/{job}/assets/{a}").status_code for a in imgs]
            check(all(x == 200 for x in codes), f"{s['id']} 근거 이미지 {len(imgs)}장 응답 200")
        rr = c.get(f"{api}/jobs/{job}/video", headers={"Range": "bytes=0-1023"})
        check(rr.status_code == 206 and len(rr.content) == 1024, "영상 Range 응답 206")
        if args.keep:
            print(f"작업 유지: http://127.0.0.1:5173/?job={job}")
        else:
            check(c.delete(f"{api}/jobs/{job}").status_code == 204, "점검용 작업 삭제")
    print("데모 점검 통과" if ok else "데모 점검 실패")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
