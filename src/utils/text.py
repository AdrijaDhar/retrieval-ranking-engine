import re

def normalize(t: str) -> str:
    t = t or ""
    t = t.lower().strip()
    t = re.sub(r"\s+", " ", t)
    return t
