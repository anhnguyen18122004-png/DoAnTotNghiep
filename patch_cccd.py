t = open("cleaning.py", encoding="utf-8").read()
anchor = "    skip_numeric = set()\n"
new = '''    for c in df.columns:
        if re.search(r"(^|_)(cccd|so_cccd|can_cuoc)($|_)", c):
            df[c] = df[c].map(lambda v: v.zfill(12) if isinstance(v, str) and v.isdigit() and 10 <= len(v) < 12 else v)

'''
assert anchor in t and "so_cccd" not in t
open("cleaning.py", "w", encoding="utf-8", newline="\n").write(t.replace(anchor, new + anchor, 1))
print("ok")