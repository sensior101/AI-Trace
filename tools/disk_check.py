"""C: 여유 공간과 AITRACE_DATA 사용량을 출력한다. 여유 < 15GB 이면 종료코드 1."""
import os
import shutil
import sys
from pathlib import Path

DATA = Path(os.environ.get("AITRACE_DATA", r"C:\서현\프로젝트\ai-trace-data"))
MIN_FREE_GB = 15.0


def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def main():
    free = shutil.disk_usage(DATA.anchor or "C:\\").free / 1e9
    print(f"C: 여유 {free:.1f} GB")
    if DATA.exists():
        for sub in sorted(p for p in DATA.iterdir() if p.is_dir()):
            print(f"  {sub.name:<12} {dir_size(sub) / 1e9:6.2f} GB")
    if free < MIN_FREE_GB:
        print(f"경고: 여유 공간 {MIN_FREE_GB} GB 미만 — 새 데이터 생성을 멈출 것")
        sys.exit(1)


if __name__ == "__main__":
    main()
