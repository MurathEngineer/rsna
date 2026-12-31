"""Kaggle gönderim listesinden puan kartını (scores.svg, README.md, scores.json) üretir.

  python update_scores.py --csv submissions.csv --out DIR
CSV, `kaggle competitions submissions <yarışma> -v` çıktısıdır. Yalnız standart kütüphane kullanır.
"""
import argparse, csv, html, io, json, re
from datetime import datetime, timedelta, timezone
from pathlib import Path

COMP = "rsna-knee-abnormality-detection"
URL = f"https://www.kaggle.com/competitions/{COMP}"
DEADLINE = datetime(2026, 10, 22, 23, 59, 59)  # UTC
TOP, REFRESH = 6, timedelta(days=7)
FONT = "font-family=\"-apple-system,'Segoe UI',Helvetica,Arial,sans-serif\""


def parse(text):
    """Keep only scored submissions; skip any warning lines printed before the CSV header."""
    lines = text.splitlines()
    head = next((i for i, l in enumerate(lines) if "publicScore" in l and "privateScore" in l), None)
    if head is None:
        raise SystemExit("Kaggle çıktısında puan tablosu yok; kart değiştirilmedi.")
    rows = []
    for r in csv.DictReader(io.StringIO("\n".join(lines[head:]))):
        try:
            pub, prv = float(r["publicScore"]), float(r["privateScore"])
            when = datetime.fromisoformat(r["date"].strip().replace("Z", "").replace("T", " ")[:19])
        except (TypeError, ValueError, KeyError, AttributeError):
            continue  # pending or failed submission
        name = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f|<>`\[\]]", " ", r.get("description") or "")).strip()
        rows.append({"name": name or "(açıklamasız)", "date": when.strftime("%Y-%m-%d"),
                     "public": f"{pub:.3f}", "private": f"{prv:.3f}", "late": when > DEADLINE})
    if not rows:
        raise SystemExit("Puanlanmış gönderim yok; kart değiştirilmedi.")
    return sorted(rows, key=lambda r: (r["private"], r["public"]), reverse=True)


def tr(d):
    return ".".join(reversed(d.split("-")))


def note(rows):
    if not rows[0]["late"]:
        return "Yarışma süresi içinde yapılmış gönderim."
    return "Geç gönderim: yarışma 22 Ekim 2026'da kapandı, puan resmî sıralamaya sayılmaz."


def svg(rows, total, checked):
    b, top, e = rows[0], rows[:TOP], html.escape
    cut = lambda s, n: s if len(s) <= n else s[: n - 1] + "…"
    h = 196 + 30 * len(top) + 62
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{h}" viewBox="0 0 760 {h}" role="img" {FONT}>',
         f'<title>Kaggle RSNA diz MR: en iyi gizli puan {b["private"]}, açık puan {b["public"]}</title>',
         "<style>.bg{fill:#fff;stroke:#d0d7de}.t{fill:#1f2328}.m{fill:#59636e}.a{fill:#0969da}.l{stroke:#d0d7de}.hl{fill:#ddf4ff}"
         "@media(prefers-color-scheme:dark){.bg{fill:#0d1117;stroke:#3d444d}.t{fill:#f0f6fc}.m{fill:#9198a1}.a{fill:#4493f8}.l{stroke:#3d444d}.hl{fill:#132339}}"
         ".n{font-variant-numeric:tabular-nums}</style>",
         f'<rect class="bg" x=".5" y=".5" width="759" height="{h-1}" rx="10"/>',
         '<text class="m" x="28" y="38" font-size="14">Kaggle · RSNA 2026 diz MR yarışması · ölçü: macro ROC-AUC</text>',
         f'<text class="a n" x="28" y="100" font-size="54" font-weight="700">{b["private"]}</text>',
         '<text class="m" x="28" y="124" font-size="14">en iyi gizli puan (private)</text>',
         f'<text class="t n" x="250" y="100" font-size="34" font-weight="600">{b["public"]}</text>',
         '<text class="m" x="250" y="124" font-size="14">aynı gönderimin açık puanı (public)</text>',
         f'<text class="t" x="28" y="154" font-size="15" font-weight="600">{e(cut(b["name"], 60))} · {tr(b["date"])}</text>',
         '<line class="l" x1="28" x2="732" y1="170" y2="170"/>',
         '<text class="m" x="36" y="192" font-size="13">Sürüm</text><text class="m" x="500" y="192" font-size="13" text-anchor="end">Tarih</text>'
         '<text class="m" x="612" y="192" font-size="13" text-anchor="end">Açık</text><text class="m" x="724" y="192" font-size="13" text-anchor="end">Gizli</text>']
    for i, r in enumerate(top):
        y, w = 218 + 30 * i, 'font-weight="600"' if not i else ""
        if not i:
            o.append(f'<rect class="hl" x="28" y="{y-19}" width="704" height="28" rx="5"/>')
        o.append(f'<text class="t" x="36" y="{y}" font-size="14" {w}>{e(cut(r["name"], 44))}</text>'
                 f'<text class="m n" x="500" y="{y}" font-size="14" text-anchor="end">{tr(r["date"])}</text>'
                 f'<text class="t n" x="612" y="{y}" font-size="14" text-anchor="end" {w}>{r["public"]}</text>'
                 f'<text class="t n" x="724" y="{y}" font-size="14" text-anchor="end" {w}>{r["private"]}</text>')
    o += [f'<text class="m" x="28" y="{h-34}" font-size="12.5">{e(note(rows))}</text>',
          f'<text class="m" x="28" y="{h-15}" font-size="12.5">Puanlanmış {total} gönderimden en iyi {len(top)} tanesi · son kontrol {tr(checked)}</text></svg>']
    return "\n".join(o) + "\n"


def markdown(rows, total, checked):
    esc = lambda s: re.sub(r"([\\*_~@#])", r"\\\1", s)
    body = "\n".join(f"| {esc(r['name'])} | {tr(r['date'])} | {r['public']} | {r['private']} | {'evet' if r['late'] else 'hayır'} |" for r in rows)
    return (f"# Kaggle puanları\n\n[RSNA 2026 diz MR yarışması]({URL}), ölçü macro ROC-AUC. {note(rows)}\n\n"
            f"Puanlanmış {total} gönderim, gizli puana göre sıralı. Son kontrol: {tr(checked)}. Bu dal otomatik yazılır, elle düzenlemeyin.\n\n"
            f"| Sürüm | Tarih (UTC) | Açık puan | Gizli puan | Geç gönderim |\n|---|---|---|---|---|\n{body}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows, out = parse(Path(a.csv).read_text(encoding="utf-8")), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    now, f, old = datetime.now(timezone.utc).date(), out / "scores.json", {}
    if f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
    # Yeni puan yoksa haftada bir yalnız kontrol tarihi yenilenir (GitHub hareketsiz depoda zamanlanmış işi kapatır).
    if old.get("submissions") == rows and now - datetime.fromisoformat(old["checked"]).date() < REFRESH:
        print("Değişiklik yok.")
        return
    c = now.isoformat()
    f.write_text(json.dumps({"checked": c, "submissions": rows}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "scores.svg").write_text(svg(rows, len(rows), c), encoding="utf-8")
    (out / "README.md").write_text(markdown(rows, len(rows), c), encoding="utf-8")
    print(f"En iyi: {rows[0]['name']} gizli {rows[0]['private']} açık {rows[0]['public']}")


if __name__ == "__main__":
    main()
