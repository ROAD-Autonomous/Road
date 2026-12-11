"""R9: text I/O that survives Windows PowerShell 5.1 (Korean Windows: console / pipe code page 949).
- JSON is written ASCII-escaped (ensure_ascii=True: Korean becomes \\uXXXX), so it reads back identically under any
  code page or editor; files are opened with encoding='utf-8' explicitly (never the locale default cp949).
- utf8_stdio(): stdout/stderr re-encoded to UTF-8 (errors='replace' so a print can never crash a CARLA run). A real
  console shows it correctly (Python writes the console in UTF-16); when the output is piped/redirected, PowerShell 5.1
  decodes with [Console]::OutputEncoding, so docs/CARLA_RUN.md sets that to UTF-8 at the top of every block."""
import json, sys

def utf8_stdio():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass

def dump_json(obj, path, indent=1, **kw):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=True, indent=indent, **kw)
    return path

def dumps(obj, **kw):
    return json.dumps(obj, ensure_ascii=True, **kw)

def write_text(path, text, mode="w"):
    with open(path, mode, encoding="utf-8") as f:
        f.write(text)
    return path
