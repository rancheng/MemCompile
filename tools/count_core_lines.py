"""Count human-readable runtime source, including templates, SQL and blanks."""
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "src/memcompile"
total = 0
for path in sorted(root.rglob("*")):
    if path.is_file() and "__pycache__" not in path.parts:
        with path.open(encoding="utf-8") as source:
            total += sum(1 for _ in source)
print(f"{total} core lines (limit 2000)")
raise SystemExit(int(total > 2000))
