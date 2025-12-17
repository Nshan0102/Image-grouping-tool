from __future__ import annotations

import html
import os
from typing import Dict, List

from .io_utils import ensure_dir, save_thumbnail


def build_report(
    results: List[Dict],
    person_map: Dict[int, str],
    output_dir: str,
) -> None:
    report_path = os.path.join(output_dir, "report.html")
    thumb_dir = os.path.join(output_dir, "thumbs")
    ensure_dir(thumb_dir)

    per_person: Dict[str, List[Dict]] = {pid: [] for pid in person_map.values()}
    for img in results:
        for face in img["faces"]:
            label = face.get("cluster", -1)
            if label < 0 or not face.get("main_target", False):
                continue
            pid = person_map.get(label)
            if not pid:
                continue
            per_person.setdefault(pid, []).append(
                {
                    "path": img["path"],
                    "name": os.path.basename(img["path"]),
                }
            )

    sections: List[str] = []
    for pid, entries in sorted(per_person.items()):
        cards: List[str] = []
        for item in entries:
            thumb_name = f"{pid}_{item['name']}.jpg"
            thumb_path = os.path.join(thumb_dir, thumb_name)
            if not os.path.exists(thumb_path):
                save_thumbnail(item["path"], thumb_path, size=360)
            rel_thumb = os.path.relpath(thumb_path, output_dir)
            rel_img = os.path.relpath(item["path"], output_dir)
            cards.append(
                f"""
                <div class="card">
                  <a href="{html.escape(rel_img)}">
                    <img src="{html.escape(rel_thumb)}" loading="lazy" />
                  </a>
                  <div class="caption">{html.escape(item['name'])}</div>
                </div>
                """
            )
        if not cards:
            cards.append('<div class="empty">No main-target images passed.</div>')
        sections.append(
            f"""
            <section>
              <h2>{pid}</h2>
              <div class="grid">
                {''.join(cards)}
              </div>
            </section>
            """
        )

    html_doc = f"""
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8" />
      <title>Face Clustering Report</title>
      <style>
        body {{ font-family: Arial, sans-serif; background:#fafafa; color:#222; margin: 20px; }}
        h1 {{ margin-bottom: 0.2em; }}
        section {{ margin-bottom: 2em; padding: 1em; background: #fff; border:1px solid #ddd; border-radius:8px; }}
        .grid {{ display: flex; flex-wrap: wrap; gap: 10px; }}
        .card {{ width: 180px; border:1px solid #ccc; border-radius:6px; overflow:hidden; background:#fdfdfd; }}
        .card img {{ width: 100%; display:block; }}
        .caption {{ padding: 6px; font-size: 12px; word-break: break-all; }}
        .empty {{ color:#777; font-size: 12px; }}
      </style>
    </head>
    <body>
      <h1>Face Clustering Report</h1>
      <p>Only main-target, high-visibility faces are shown per person.</p>
      {''.join(sections)}
    </body>
    </html>
    """
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html_doc)

