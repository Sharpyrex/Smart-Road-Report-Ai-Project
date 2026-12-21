"""Uji pembaca GPS foto. Pemakaian:
  python tes_gps.py folder_foto
  python tes_gps.py foto1.jpg foto2.jpg
Menampilkan tabel GPS tiap foto dan jarak antar foto (laporan <= MERGE_RADIUS_M digabung)."""
import sys, os, itertools
from pathlib import Path
from geo import read_exif_gps, haversine_m

RADIUS = float(os.environ.get("MERGE_RADIUS_M", 30))
EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic"}

files = []
for a in sys.argv[1:] or ["."]:
    p = Path(a)
    files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXT) if p.is_dir() else [p]
if not files:
    sys.exit("Tidak ada foto ditemukan.")

rows = [(f, read_exif_gps(f)) for f in files]
print(f"\n{'Foto':<32}{'Latitude':>12}{'Longitude':>13}  Hasil")
print("-" * 70)
for f, g in rows:
    if g: print(f"{f.name[:31]:<32}{g[0]:>12.6f}{g[1]:>13.6f}  GPS terbaca (exif)")
    else: print(f"{f.name[:31]:<32}{'-':>12}{'-':>13}  TIDAK ADA GPS -> minta titik peta")

ok = [(f, g) for f, g in rows if g]
print(f"\nAda GPS: {len(ok)}/{len(rows)} foto")
if len(ok) > 1:
    print(f"\nJarak antar foto (digabung jika <= {RADIUS:.0f} m):")
    for (f1, g1), (f2, g2) in itertools.combinations(ok, 2):
        d = haversine_m(*g1, *g2)
        print(f"  {f1.name[:22]:<22} <-> {f2.name[:22]:<22} {d:>9.1f} m  {'DIGABUNG' if d <= RADIUS else 'isu baru'}")
