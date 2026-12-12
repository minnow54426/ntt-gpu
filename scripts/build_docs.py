#!/usr/bin/env python3
"""Build the project notebook as a portable, link-checked static HTML site."""

import argparse
from collections import OrderedDict
from datetime import date
from html import escape, unescape
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import quote, unquote, urljoin, urlsplit

try:
    import markdown
    from markdown.extensions import Extension
    from markdown.preprocessors import Preprocessor
except ImportError as error:
    raise SystemExit(
        "Install documentation dependencies: python -m pip install -r docs/requirements.txt"
    ) from error


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "build" / "docs-site"
BEGINNER_OUTPUT = ROOT / "build" / "docs-beginner"
JOURNAL_SECTIONS = (
    "Outcome", "Reasoning", "Changes", "Verification", "Open questions", "Next step"
)
PAGE_GROUPS = OrderedDict([
    ("Start here", "Build the project and choose a reading path."),
    ("Fundamentals", "Learn the transform, then follow it onto GPU threads."),
    ("CUDA runtime", "Understand arithmetic, buffers and resident operations."),
    ("OpenFHE", "Match polynomial formats, basis conversion and key switching."),
    ("Results", "Read measured results together with their scope and limits."),
    ("Research", "Compare implementation ideas and hardware choices."),
    ("Procedures", "Follow repeatable steps for optimization and GPU sessions."),
    ("Plans", "Check the current milestone and prepare the next deliverable."),
    ("Daily journal", "Browse dated work records; use the roadmap for current status."),
    ("Contribute", "Edit, verify and publish the notebook."),
])

VISUAL_GUIDES = {
    "butterfly": ("Watch a butterfly share its work", "butterfly-explained.html", "Eight coefficients become eight evaluations, one stage at a time."),
    "memory": ("Find a thread's two values", "ntt-65536-work-distribution.html", "Switch between columns and rows in the full 65,536-value array."),
    "towers": ("See what a prime tower contains", "cuda-buffer-dataflow.html", "Reduce the same coefficients under different primes and derive the byte count."),
    "transfers": ("Follow the CPU–GPU copies", "resident-operation-chain.html", "Step through multiplication and compare the bytes that cross the boundary."),
}


def visual_lesson(kind):
    title, _, description = VISUAL_GUIDES[kind]
    controls = {
        "butterfly": '<label>Stage<select data-field="step"><option value="0">Input coefficients</option><option value="1">Stage 1 · distance 4</option><option value="2">Stage 2 · distance 2</option><option value="3">Stage 3 · distance 1</option></select></label><label>Pair<select data-field="pair">' + ''.join(f'<option value="{i}">Pair {i + 1}</option>' for i in range(4)) + '</select></label>',
        "memory": '<label>Forward stage<select data-field="step">' + ''.join(f'<option value="{i}">Stage {i + 1} · {"column" if i < 8 else "row"} · d={32768 // 2**i}</option>' for i in range(16)) + '</select></label><label>Block (0–255)<input data-field="block" type="number" min="0" max="255" step="1" value="0"></label><label>Thread (0–255)<input data-field="thread" type="number" min="0" max="255" step="1" value="0"></label>',
        "towers": '<label>Representation<select data-field="format"><option value="coefficient">Coefficients</option><option value="evaluation">NTT evaluations</option></select></label><label>Prime towers<select data-field="count"><option value="1">1 prime</option><option value="2">2 primes</option><option value="3" selected>3 primes</option></select></label><label>Array position<select data-field="slot">' + ''.join(f'<option value="{i}">Position {i}</option>' for i in range(4)) + '</select></label>',
        "transfers": '<label>Call pattern<select data-field="mode"><option value="resident">Keep intermediates on GPU</option><option value="separate">Separate host-vector calls</option></select></label><label>Step<select data-field="step">' + ''.join(f'<option value="{i}">{label}</option>' for i, label in enumerate(['CPU inputs', 'Upload inputs', 'Forward transforms', 'Pointwise product', 'Inverse transform', 'CPU result'])) + '</select></label>',
    }[kind]
    initial = {
        "butterfly": ('N=8, q=17, ψ=3: a small exact example of the default group-twiddle schedule. The project uses N=65,536. Positions stay fixed while their values change.', 'Start with coefficients [1, 2, 3, 4, 5, 6, 7, 8]. Each stage handles four disjoint pairs. Advance to Stage 1, then choose a pair to see its modular multiplication and two outputs.', ['8 coefficients', '3 butterfly stages', '8 evaluations']),
        "memory": ('One tower is shown as 256 rows × 256 columns. Dots and highlights represent array positions, not coefficient magnitudes. This is the forward schedule.', 'Stage 1, block 0, thread 0 pairs positions 0 and 32,768. The column block owns 256 values. Threads 0–127 compute pairs; threads 128–255 still load, store and reach barriers.', ['65,536 positions', 'Column or row block', '2 inputs per pair']),
        "towers": ('The same polynomial is represented under several primes. The visible N=4 example uses 1 − 2x + 20x² + 100x³. Full-size storage below uses N=65,536.', 'Three towers store the residues modulo 17, 41 and 73. At N=65,536, 3 × 65,536 × 8 = 1,572,864 bytes = 1.5 MiB per polynomial. Parameters and temporary arrays are additional.', ['Same coefficients', 'A remainder per prime', '3 × N × 8 bytes']),
        "transfers": ('This is byte accounting for two inputs and one output at N=65,536 with three prime towers. It does not simulate execution time, bandwidth or allocation behavior.', 'One polynomial occupies 1.5 MiB. Keeping intermediate arrays on the GPU copies 3 polynomial payloads (4.5 MiB); separate forward, pointwise and inverse host-vector calls copy 9 (13.5 MiB).', ['CPU memory', 'GPU operations', 'CPU result']),
    }[kind]
    intro, explanation, labels = initial
    diagram = '<svg data-visual-svg viewBox="0 0 720 350" role="img" aria-label="' + escape(title, quote=True) + '"><path d="M130 170 H590" stroke="#6b593f" stroke-width="2"/>' + ''.join(f'<rect x="{30 + i * 240}" y="125" width="180" height="90" rx="6" fill="#e3d4b3" stroke="#1f5d3e"/><text x="{120 + i * 240}" y="178" text-anchor="middle" fill="#2b1d10" font-size="16">{escape(label)}</text>' for i, label in enumerate(labels)) + '</svg>'
    step_buttons = ""
    if kind != "towers":
        step_buttons = (
            '<div class="visual-step-buttons">'
            '<button type="button" data-previous>Previous step</button>'
            '<button type="button" data-next>Next step</button></div>'
        )
    return f'''<section class="site-visual site-article" id="visual-{kind}" data-visual="{kind}" aria-labelledby="visual-{kind}-title">
<p class="visual-eyebrow">Explore the idea</p><h2 id="visual-{kind}-title">{title}</h2><p>{description} {intro}</p>
<div class="visual-controls" data-visual-controls hidden>{controls}{step_buttons}</div>
<figure class="visual-figure"><div class="visual-viewport" tabindex="0" role="region" aria-label="Scrollable teaching diagram">{diagram}</div><p class="visual-scroll-hint">Scroll sideways inside the frame to read the whole diagram.</p><figcaption data-visual-caption>The diagram is a teaching model. Read the exact explanation below.</figcaption></figure>
<div class="visual-view-controls" data-visual-controls hidden><button type="button" data-reset>Reset example</button></div>
<p class="visual-renderer-status" data-renderer-status role="status">Enable JavaScript to explore the steps. The initial diagram and explanation remain readable without it.</p>
<div class="visual-explanation" data-visual-explanation aria-live="polite" aria-atomic="true"><p>{explanation}</p></div>
<details class="visual-details"><summary>Read the values as text</summary><div data-visual-values><p>{explanation}</p></div></details>
<p class="visual-prompt" data-visual-prompt>Try changing one control, then explain what changed before moving on.</p>
</section>'''


class MathPreserver(Preprocessor):
    """Stash math before Markdown consumes its backslashes or underscores."""

    def run(self, lines):
        text = "\n".join(lines)
        # Inline code and fenced-code placeholders must stay literal.
        pattern = r"`+[^`\n]*`+|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]"

        if self.md.dollar_math:
            # Opt in per article. Rental surveys use dollar signs for prices.
            pattern += r"|(?<![\\$])\$(?![\s$])[^$\n]+?(?<!\s)\$(?!\$)"

        def preserve(match):
            value = match.group()
            if value.startswith("$"):
                value = r"\(" + value[1:-1] + r"\)"
            if value.startswith("`"):
                return value
            return self.md.htmlStash.store(
                '<span class="site-math">' + escape(value) + "</span>"
            )

        return re.sub(pattern, preserve, text).split("\n")


class MathExtension(Extension):
    def extendMarkdown(self, md):
        md.preprocessors.register(MathPreserver(md), "preserve_math", 24)


def gpu_cpu_comparison():
    data = json.loads((ROOT / "docs/gpu-cpu-comparison.json").read_text())
    rows = data["rows"]
    if not rows or len({row["operation"] for row in rows}) != len(rows):
        raise ValueError("GPU/CPU comparison needs unique operations")
    for row in rows:
        for field in ("cpu_ms", "gpu_public_ms", "gpu_resident_ms"):
            if not math.isfinite(row[field]) or row[field] <= 0:
                raise ValueError("GPU/CPU comparison timings must be positive and finite")
    ratios = [row["cpu_ms"] / row["gpu_public_ms"] for row in rows]
    scale = math.ceil(max(1, *ratios))
    bars, table_rows = [], []
    for row, ratio in zip(rows, ratios):
        label = escape(row["operation"])
        direction = "faster" if ratio >= 1 else "slower"
        bars.append(f'<li><span>{label}</span><span class="speedup-track" aria-hidden="true">'
                    f'<span class="speedup-bar {direction}" style="width:{100 * ratio / scale:.3f}%"></span>'
                    f'</span><strong>{ratio:.2f}×</strong></li>')
        table_rows.append(f'<tr><th scope="row">{label}</th><td>{row["cpu_ms"]:.3f}</td>'
                          f'<td>{row["gpu_public_ms"]:.3f}</td><td>{ratio:.2f}×</td></tr>')
    measured_date = date.fromisoformat(data["date"])
    return f'''<div class="speedup-comparison">
<p><strong><time datetime="{data['date']}">{measured_date.strftime('%B %d, %Y')}</time> · {escape(data['gpu'])} versus {escape(data['cpu'])}.</strong>
One workload: {data['n']:,} coefficients, {data['towers']} prime towers, {data['prime_bits']}-bit primes.
Times are medians in milliseconds.</p>
<figure class="speedup-chart" aria-labelledby="gpu-cpu-chart-caption" style="--equal-position:{100 / scale:.3f}%">
<ul class="speedup-bars">{''.join(bars)}</ul>
<figcaption id="gpu-cpu-chart-caption">Speedup = CPU time ÷ GPU public-call time.
Above 1× favors the GPU; below 1× favors the CPU. Bars use a linear 0–{scale}× scale;
the vertical mark is 1×, where the times are equal.</figcaption></figure>
<div class="site-table-scroll" role="region" aria-label="GPU versus CPU measured latencies" tabindex="0">
<table><thead><tr><th scope="col">Operation</th><th scope="col">M1 CPU ms</th>
<th scope="col">GPU public-call ms</th><th scope="col">CPU / GPU</th></tr></thead>
<tbody>{''.join(table_rows)}</tbody></table></div>
<p class="comparison-scroll-hint">Scroll the table sideways to read every column.</p>
<p>{escape(data['cpu_scope'])} {escape(data['gpu_scope'])}
These are different machines and implementations, not a same-host GPU upgrade or
a comparison with the fastest possible parallel CPU code.</p>
<p>Source: <a href="{escape(data['source'], quote=True)}">November 14 full-matrix report</a> ·
<a href="gpu-cpu-comparison.json">Comparison data</a> ·
<a href="../src/openfhe_bench.cpp">CPU benchmark code</a>.
Ratios are approximate because the published medians are rounded.</p></div>'''


def render_markdown(text, *, dollar_math=False):
    if "<!-- GPU_CPU_COMPARISON -->" in text:
        text = text.replace("<!-- GPU_CPU_COMPARISON -->", gpu_cpu_comparison())
    converter = markdown.Markdown(
        extensions=["meta", "tables", "fenced_code", "toc", "sane_lists", "md_in_html", MathExtension()],
        extension_configs={"toc": {"permalink": "¶", "toc_depth": "2-3"}},
        output_format="html",
    )
    converter.dollar_math = dollar_math
    rendered = converter.convert(text)
    rendered = re.sub(
        r"<li>\[([ xX])\] ",
        lambda match: '<li class="site-task"><input type="checkbox" disabled'
        + (" checked" if match[1].lower() == "x" else "")
        + ' aria-label="Task status"> ',
        rendered,
    )
    metadata = {key: " ".join(value) for key, value in converter.Meta.items()}
    return rendered, converter.toc, metadata


def git_revision():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def read_catalog():
    catalog = json.loads((ROOT / "docs/site.json").read_text())
    pages = catalog["pages"]
    for page in pages:
        for field in ("source", "url", "title", "group", "summary"):
            if not page.get(field):
                raise ValueError(f"Catalog entry missing {field}: {page}")
        takeaways = page.get("takeaways")
        if not isinstance(takeaways, list) or not 1 <= len(takeaways) <= 3 or not all(
            isinstance(point, str) and point.strip() for point in takeaways
        ):
            raise ValueError(f"Expected one to three takeaways: {page['source']}")
        source = (ROOT / page["source"]).resolve()
        if not source.is_relative_to(ROOT) or not source.is_file():
            raise ValueError(f"Invalid source: {page['source']}")
        route = Path(page["url"])
        if route.is_absolute() or ".." in route.parts or route.suffix != ".html":
            raise ValueError(f"Invalid HTML route: {route}")
        if page["url"] in ("index.html", "journal.html") or route.parts[0] in (
            "journal", "assets", "vendor"
        ):
            raise ValueError(f"Reserved generated route: {route}")
    sources = [page["source"] for page in pages]
    routes = [page["url"] for page in pages]
    if len(set(sources)) != len(sources) or len(set(routes)) != len(routes):
        raise ValueError("Duplicate source or URL in the catalog")
    titles = {page["url"]: page["title"] for page in pages}
    for page in pages:
        if page.get("next_page") not in titles:
            raise ValueError(f"Unknown next page: {page['source']}")
        page["next_title"] = titles[page["next_page"]]
        if page["group"] not in PAGE_GROUPS:
            raise ValueError(f"Unknown page group: {page['source']}")
        if not page.get("prerequisite"):
            raise ValueError(f"Missing reading prerequisite: {page['source']}")
        for visual_field in ("visual_demo", "visual_guide"):
            if page.get(visual_field) and page[visual_field] not in VISUAL_GUIDES:
                raise ValueError(f"Unknown visual guide: {page['source']}")
        before = page.get("before_page")
        if before and (before not in titles or before == page["url"]):
            raise ValueError(f"Unknown or self-referencing prerequisite: {page['source']}")
        page["before_title"] = titles.get(before, "")
    discovered = {
        str(path.relative_to(ROOT))
        for pattern in ("*.md", "*.html")
        for path in (ROOT / "docs").rglob(pattern)
        if path.relative_to(ROOT / "docs").parts[0]
        not in ("journal", "vendor", "site-assets")
    } | {"README.md"}
    if discovered != set(sources):
        raise ValueError(f"Uncataloged/missing documents: {discovered ^ set(sources)}")
    return catalog


def read_journal():
    entries = []
    for source in sorted((ROOT / "docs/journal").glob("*.md"), reverse=True):
        if source.name.startswith("_"):
            continue
        body, toc, metadata = render_markdown(source.read_text())
        for field in ("title", "date", "summary", "phase", "status"):
            if not metadata.get(field):
                raise ValueError(f"{source.name}: missing {field}")
        entry_date = date.fromisoformat(metadata["date"])
        if source.stem != entry_date.isoformat():
            raise ValueError(f"{source.name}: filename and date disagree")
        if metadata["status"] not in ("draft", "published"):
            raise ValueError(f"{source.name}: status must be draft or published")
        if metadata["status"] == "draft":
            continue
        headings = set(re.findall(r"^## (.+)$", source.read_text(), re.MULTILINE))
        if not set(JOURNAL_SECTIONS).issubset(headings):
            raise ValueError(f"{source.name}: missing required journal sections")
        entries.append({
            **metadata,
            "source": str(source.relative_to(ROOT)),
            "url": f"journal/{source.stem}.html",
            "group": "Daily journal",
            "body": body,
            "toc": toc,
        })
    return entries


def relative_url(current, target):
    return Path(os.path.relpath(target, Path(current).parent)).as_posix()


def rewrite_url(value, source, current, source_routes, repository, revision):
    parsed = urlsplit(unescape(value))
    if parsed.scheme or parsed.netloc or not parsed.path:
        return value
    target = ((ROOT / source).parent / unquote(parsed.path)).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError(f"Link leaves repository: {source}: {value}")
    source_path = target.relative_to(ROOT).as_posix()
    if source_path in source_routes:
        result = relative_url(current, source_routes[source_path])
    elif target.is_file():
        result = f"{repository}/blob/{revision}/{quote(source_path)}"
    else:
        raise ValueError(f"Missing link target in {source}: {value}")
    if parsed.query:
        result += "?" + parsed.query
    if parsed.fragment:
        result += "#" + parsed.fragment
    return escape(result, quote=True)


def rewrite_links(body, source, current, source_routes, repository, revision):
    # Markdown-generated attributes are double quoted; script text is not touched.
    return re.sub(
        r'(?P<prefix>\bhref=")(?P<url>[^"]*)(?P<end>")',
        lambda match: match["prefix"] + rewrite_url(
            match["url"], source, current, source_routes, repository, revision
        ) + match["end"],
        body,
    )


def navigation(pages, current, beginner=False):
    groups = OrderedDict((group, []) for group in PAGE_GROUPS)
    groups["Start here"].append(("index.html", "Overview"))
    if not beginner:
        groups["Daily journal"].append(("journal.html", "All entries"))
    for page in pages:
        groups.setdefault(page["group"], []).append((page["url"], page["title"]))
    output = []
    for group, links in groups.items():
        if not links:
            continue
        output.append(f'<div class="site-nav-group"><p>{escape(group)}</p>')
        for url, title in links:
            active = current == url or (url == "journal.html" and current.startswith("journal/"))
            output.append(
                f'<a href="{relative_url(current, url)}"'
                + (' aria-current="page"' if active else "")
                + f'>{escape(title)}</a>'
            )
        output.append("</div>")
    return "".join(output)


class SectionOutline(HTMLParser):
    """Read real headings without treating JavaScript strings as HTML."""

    def __init__(self, content):
        super().__init__(convert_charrefs=True)
        self.offsets = [0]
        for line in content.splitlines(keepends=True):
            self.offsets.append(self.offsets[-1] + len(line))
        self.ids = set()
        self.headings = []
        self.heading = None
        self.feed(content)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        if tag == "h2":
            line, column = self.getpos()
            self.heading = {"id": attrs.get("id"), "text": [],
                            "offset": self.offsets[line - 1] + column + 3}

    def handle_data(self, data):
        if self.heading is not None:
            self.heading["text"].append(data)

    def handle_endtag(self, tag):
        if tag == "h2" and self.heading is not None:
            self.headings.append(self.heading)
            self.heading = None


def section_outline(content):
    outline = SectionOutline(content)
    links, insertions = [], []
    for heading in outline.headings:
        label = " ".join("".join(heading["text"]).replace("¶", "").split())
        if not label:
            continue
        anchor = heading["id"]
        if not anchor:
            base = re.sub(r"[^\w-]+", "-", label.lower()).strip("-") or "section"
            anchor, suffix = base, 2
            while anchor in outline.ids:
                anchor = f"{base}-{suffix}"
                suffix += 1
            outline.ids.add(anchor)
            insertions.append((heading["offset"], f' id="{escape(anchor, quote=True)}"'))
        links.append(f'<li><a href="#{quote(anchor)}">{escape(label)}</a></li>')
    for offset, value in reversed(insertions):
        content = content[:offset] + value + content[offset:]
    return content, '<ol>' + "".join(links) + '</ol>' if links else ""


def shell(page, content, pages, revision, repository, toc="", legacy_head="", public_base_url="", *, beginner=False):
    content, toc = ((content, "") if beginner and not page.get("section_nav")
                    else section_outline(content))
    current = page["url"]
    prefix = relative_url(current, "assets/").rstrip("/")
    home = relative_url(current, "index.html")
    source = page.get("source")
    source_label = "Detailed notes" if beginner else "View source"
    source_link = (
        f'<a href="{repository}/blob/{revision}/{quote(source)}">{source_label}</a>'
        if source else f'<a href="{repository}">Repository</a>'
    )
    site_name = "Beginner guide" if beginner else "Engineering notebook"
    search_hint = "Try “butterfly” or “tower”…" if beginner else "Try “twiddle”, “Hybrid”, or “2026-11-07”…"
    search_scope = "Search this guide." if beginner else "Search articles, plans, and daily entries."
    source_note = "" if beginner else " · See journal for changes in this build"
    math_head = "" if legacy_head or beginner else f"""
<link rel="stylesheet" href="{relative_url(current, 'vendor/katex/katex.min.css')}">
<script defer src="{relative_url(current, 'vendor/katex/katex.min.js')}"></script>
<script defer src="{relative_url(current, 'vendor/katex/contrib/auto-render.min.js')}"></script>
<script defer src="{relative_url(current, 'math-rendering.js')}"></script>"""
    title = escape(page["title"])
    description = escape(page["summary"], quote=True)
    visual_head = f'<script type="module" src="{prefix}/visual-lessons.mjs?v={revision}"></script>' if page.get("visual_demo") else ""
    article_toc = (
        '<aside class="site-on-this-page" id="site-section-nav" aria-label="On this page">'
        '<div class="site-contents-heading"><p>On this page</p>'
        '<button type="button" class="site-contents-close" aria-label="Close sections">×</button></div>'
        f'<nav class="site-section-links" aria-label="Page sections">{toc}</nav></aside>'
        if toc else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="{description}">
<link rel="icon" type="image/svg+xml" href="{prefix}/notebook.svg">
<link rel="canonical" href="{escape(urljoin(public_base_url, current), quote=True)}">
<title>{title} · ntt-gpu</title>
{legacy_head}
{math_head}
<link rel="stylesheet" href="{prefix}/site.css">
<link rel="stylesheet" href="{prefix}/sunlit-paper.css">
<link rel="stylesheet" href="{prefix}/visual-lessons.css?v={revision}">
{visual_head}
<script defer src="{relative_url(current, 'search-index.js')}"></script>
<script defer src="{prefix}/site.js"></script>
</head>
<body class="site-body{' site-beginner' if beginner else ''}" data-search-index="{relative_url(current, 'search-index.json')}">
<a class="site-skip" href="#site-main">Skip to content</a>
<aside class="site-sidebar" id="site-sidebar">
  <a class="site-brand" href="{home}"><span class="site-mark" aria-hidden="true">N<span>×</span></span>
    <span>ntt-gpu<small>{site_name}</small></span></a>
  <div class="site-nav-label">Documentation <span>Index</span></div>
  <nav class="site-navigation" aria-label="Documentation">{navigation(pages, current, beginner)}</nav>
  <div class="site-sidebar-bottom"><span class="site-status-dot"></span> Building in the open
    <a href="{repository}">GitHub repository</a></div>
</aside>
<div class="site-workspace">
  <header class="site-topbar">
    <button class="site-menu-button" type="button" aria-controls="site-sidebar" aria-expanded="false">☰ <span>Menu</span></button>
    <div class="site-breadcrumb"><a href="{home}">Notebook</a><span>/</span>{escape(page["group"])}</div>
{'    <button class="site-contents-button" type="button" aria-controls="site-section-nav" aria-expanded="false">Sections</button>' if toc else ''}
    <button class="site-search-button" type="button" aria-haspopup="dialog"><span>⌕</span> Search documentation <kbd>⌘ K</kbd></button>
  </header>
  <main id="site-main" class="site-main">
    <div class="site-page-meta"><span>{escape(page["group"])}</span>{source_link}</div>
    <div class="site-reading-layout{' site-wide' if not toc else ''}">
      <div class="site-page-content">{content}</div>{article_toc}
    </div>
  </main>
  <footer class="site-footer"><span>ntt-gpu · CKKS / CUDA / OpenFHE · <a href="{home}#visual-guides">Beginner visual guides</a></span>
    <span>Source revision <a href="{repository}/tree/{revision}">{revision[:7]}</a>{source_note}</span></footer>
</div>
<dialog class="site-search-dialog" aria-labelledby="site-search-title">
  <div class="site-search-heading"><h2 id="site-search-title">Search the notebook</h2>
    <button type="button" class="site-search-close" aria-label="Close search">Esc</button></div>
  <label class="site-visually-hidden" for="site-search-input">Search documentation</label>
  <input id="site-search-input" type="search" placeholder="{search_hint}" autocomplete="off">
  <p class="site-search-status" role="status">{search_scope}</p>
  <div class="site-search-results"></div>
</dialog>
</body>
</html>
"""


def checkpoint():
    text = (ROOT / "docs/openfhe-integration-plan.md").read_text()
    result = {}
    for key in ("Working day", "Active phase", "Active task", "Next gate", "Overall state"):
        match = re.search(rf"^\| {key} \| (.*?) \|$", text, re.MULTILINE)
        if not match:
            raise ValueError(f"Integration plan missing tracker field: {key}")
        result[key] = match[1].replace("**", "")
    return result


def entry_cards(entries, current, limit=None):
    cards = []
    for entry in entries[:limit]:
        formatted_date = date.fromisoformat(entry["date"]).strftime("%d %b %Y")
        cards.append(f"""
<a class="site-entry-card" href="{relative_url(current, entry['url'])}">
  <div class="site-entry-meta"><time datetime="{entry['date']}">{formatted_date}</time><span>{escape(entry['phase'])}</span></div>
  <h3>{escape(entry['title'])}</h3><p>{escape(entry['summary'])}</p>
  <span class="site-entry-link">Read the entry</span>
</a>""")
    return "".join(cards)


def page_directory(pages, entries):
    directory_pages = list(pages) + [{
        "url": "journal.html", "title": "All journal entries",
        "group": "Daily journal", "summary": "The complete daily progress timeline.",
    }] + list(entries)
    groups = []
    for group, description in PAGE_GROUPS.items():
        links = []
        for page in directory_pages:
            if page["group"] != group:
                continue
            title = (page["date"] + " · " if page.get("date") else "") + page["title"]
            links.append(
                f'<a class="site-directory-link" href="{escape(page["url"], quote=True)}">'
                f'{escape(title)}</a>'
            )
        groups.append(
            f'<details class="site-directory-group"{" open" if group == "Start here" else ""}>'
            f'<summary>{escape(group)}</summary><p>{escape(description)}</p>'
            + "".join(links) + "</details>"
        )
    return '<div class="site-directory">' + "".join(groups) + "</div>"


def home_content(pages, entries):
    state = checkpoint()
    latest = entries[0]["date"] if entries else "No published entries"
    return f"""
<div class="site-home-hero">
  <div><p class="site-eyebrow"><span class="site-status-dot"></span> An open engineering notebook</p>
    <h1>GPU NTT for CKKS</h1>
    <p class="site-lede">Learn how the NTT helps multiply polynomials, see the GPU test results, and follow the work toward OpenFHE integration.</p>
    <div class="site-hero-actions"><a class="site-primary-link" href="paired-ntt-native-analysis.html">Read the latest GPU analysis</a><a class="site-secondary-link" href="#all-pages">Browse all pages</a></div>
    <div class="site-specs"><span>CKKS · Hybrid</span><span>N = 4,096–65,536</span><span>Target: RTX 4080 SUPER</span></div>
  </div>
  <div class="site-checkpoint"><div class="site-checkpoint-label">Working day <span>{escape(state['Working day'])}</span></div>
    <div class="site-checkpoint-symbol" aria-hidden="true">⌁</div>
    <h2>Current checkpoint</h2><p><strong>{escape(state['Active phase'])}</strong></p>
    <p>{escape(state['Active task']).rstrip('.')}.</p>
    <a href="openfhe-integration-plan.html">Explore the working-day plan</a>
  </div>
</div>
<div class="site-evidence-strip">
  <div><span class="site-evidence-label">Verified</span><strong><span class="site-status-dot"></span> RTX 4080 SUPER baseline passed</strong><p>December 5 · Both schedules passed the native tests and 56 sanitizer runs in total.</p></div>
  <div><span class="site-evidence-label">Still pending</span><strong><span class="site-pending-dot"></span> Hardware counters</strong><p>Nsight Compute access is needed to measure SM activity, L2 sectors and DRAM bytes.</p></div>
  <div><span class="site-evidence-label">Current record</span><strong>{escape(latest)}</strong><p>Latest published journal entry.</p></div>
</div>
<section class="site-article" aria-labelledby="reading-path">
<h2 id="reading-path">New to the project?</h2>
<p>CKKS is an encryption scheme that allows calculations on encrypted data. It represents data using polynomials. OpenFHE is the cryptography library we aim to integrate with. The Number Theoretic Transform (NTT) changes how a polynomial is represented so multiplication becomes easier. This project first aims to run that transform efficiently on a GPU.</p>
<ol>
<li><a href="butterfly-explained.html">Learn the NTT and butterflies</a> with small numerical examples.</li>
<li><a href="gpu-ntt-explained.html">See how the GPU divides the work</a>, then trace one thread in the <a href="ntt-65536-work-distribution.html">65536-point explorer</a>.</li>
<li><a href="paired-ntt-native-analysis.html">Read the measured results</a> or <a href="project.html">build the project</a>.</li>
</ol>
<h2 id="visual-guides">Learn by moving one thing at a time</h2>
<p>Start with a labelled diagram, choose a step and read its exact values. Use the two-dimensional diagram and text values to trace each change. These teaching examples do not run CUDA workloads.</p>
<div class="site-visual-guides">{''.join(f'<a href="{route}#visual-{kind}"><strong>{title}</strong><span>{description}</span></a>' for kind, (title, route, description) in VISUAL_GUIDES.items())}</div>
<h2 id="next-step">What comes next?</h2>
<p>The <a href="rtx-4080-super.html">RTX 4080 SUPER</a> is our primary target. Earlier RTX 4080 runs retain their own measurements.</p>
<p>Use the <a href="next-gpu-rental.html">current GPU session queue</a> for commands and the <a href="openfhe-integration-plan.html#live-tracker">live tracker</a> for acceptance requirements. {escape(state['Overall state'])}</p>
<details><summary>Useful words before you start</summary>
<ul>
<li><strong>Modulo q:</strong> keep the remainder after division by q. For example, 20 modulo 17 is 3.</li>
<li><strong>Coefficient:</strong> a number multiplying a power of x in a polynomial. An evaluation is the value obtained by substituting a point for x.</li>
<li><strong>Tower:</strong> one polynomial represented under one prime. Several towers represent its coefficients under several primes.</li>
<li><strong>Host / device:</strong> the CPU and its memory / the GPU and its memory. An upload copies host data to the device; a download copies it back.</li>
<li><strong>Kernel / stream:</strong> a function executed by GPU threads / an ordered queue of GPU work.</li>
<li><strong>Fixture / oracle:</strong> repeatable test inputs / a separate calculation used to check the answers.</li>
<li><strong>Native check:</strong> a test that actually runs on the target hardware. Compiling CUDA alone does not run a GPU test.</li>
<li><strong>Gate:</strong> a required check before work can be called complete. D labels a working milestone and P labels a phase.</li>
</ul></details>
</section>
<div class="site-section-heading" id="all-pages"><h2>All pages</h2></div>
<p class="site-directory-note">Choose a lesson, reference, plan, or dated journal entry.</p>
{page_directory(pages, entries)}
"""


class PageLinks(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.references = []
        self.ids = set()
        self.text = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if attrs.get(key):
                self.references.append(attrs[key])

    def handle_data(self, data):
        self.text.append(data)


def check_links(output):
    output = output.resolve()
    parsed_pages = {}
    for path in output.rglob("*.html"):
        parser = PageLinks()
        parser.feed(path.read_text())
        parsed_pages[path.resolve()] = parser
    errors = []
    for page, parser in parsed_pages.items():
        for reference in parser.references:
            parsed = urlsplit(reference)
            if parsed.scheme or parsed.netloc:
                continue
            target = (page.parent / unquote(parsed.path)).resolve() if parsed.path else page
            if not target.is_relative_to(output.resolve()) or not target.is_file():
                errors.append(f"{page.relative_to(output)}: missing target {reference}")
            elif parsed.fragment and target in parsed_pages:
                if unquote(parsed.fragment) not in parsed_pages[target].ids:
                    errors.append(f"{page.relative_to(output)}: missing fragment {reference}")
    if errors:
        raise ValueError("\n".join(errors))
    return len(parsed_pages)


def concise_article(page, full_content):
    journal = page["group"] == "Daily journal"
    lesson = page["source"].endswith(".html")
    label = "Dated work record" if journal else "Interactive lesson" if lesson else "Detailed guide"
    if page.get("language"):
        full_content = f'<div lang="{escape(page["language"], quote=True)}">{full_content}</div>'
    title = escape(page["title"])
    points = page.get("takeaways", [page["summary"]])
    brief = (
        f'<p>{escape(points[0])}</p>' if len(points) == 1 else
        '<ul>' + ''.join(f'<li>{escape(point)}</li>' for point in points) + '</ul>'
    )
    if journal:
        next_url = relative_url(page["url"], "openfhe-integration-plan.html")
        next_label = "Current roadmap"
        brief += '<p>This is a dated record of work on its calendar date. Its test counts, design and next steps describe that time; use the current roadmap for today’s status.</p>'
        before = '<p class="site-prerequisite"><strong>Before you start:</strong> No earlier journal entry is required. For current priorities, read the roadmap linked below.</p>'
    else:
        next_url = relative_url(page["url"], page["next_page"])
        next_label = "Next: " + page["next_title"]
        before = '<p class="site-prerequisite"><strong>Before you start:</strong> ' + escape(page["prerequisite"])
        if page.get("before_page"):
            before += ' Read <a href="' + relative_url(page["url"], page["before_page"]) + '">' + escape(page["before_title"]) + '</a> first.'
        before += '</p>'
    demonstration = visual_lesson(page["visual_demo"]) if page.get("visual_demo") else ""
    if page.get("visual_guide") and not demonstration:
        kind = page["visual_guide"]
        guide_title, route, _ = VISUAL_GUIDES[kind]
        before += f'<p class="site-visual-related">Need a picture first? <a href="{relative_url(page["url"], route)}#visual-{kind}">{guide_title}</a>.</p>'
    following = f'<nav class="site-article site-read-next" aria-label="Continue reading"><h2 id="site-continue">Continue reading</h2><a href="{escape(next_url, quote=True)}">{escape(next_label)}</a></nav>'
    return (
        f'<section class="site-article site-brief"><h1>{title}</h1><p class="site-summary">{escape(page["summary"])}</p>'
        f'<h2 id="site-overview">At a glance</h2>{brief}{before}</section>'
        f'{demonstration}<details class="site-full-notes"{"" if journal else " open"}><summary>{label}</summary>{full_content}</details>'
        f'{following}'
    )


def preserve_title_anchor(body):
    """The shared header supplies h1; retain the source title's bookmark."""
    return re.sub(r"<h1\b([^>]*)>[\s\S]*?</h1>",
                  r'<div\1 class="site-title-anchor" aria-hidden="true"></div>', body, count=1)


def beginner_pages(catalog):
    path = json.loads((ROOT / "docs/beginner-path.json").read_text())
    originals = {page["url"]: page for page in catalog["pages"]}
    urls = [page["url"] for page in path]
    if not urls or len(set(urls)) != len(urls) or not set(urls) <= originals.keys():
        raise ValueError("The beginner path needs distinct routes from the notebook catalog")
    return [dict(originals[page["url"]], **page, group="Start here") for page in path]


def beginner_home(pages, repository, revision):
    links = "".join(
        f'<li><a href="{page["url"]}">{escape(page["title"].split(". ", 1)[-1])}</a>'
        f'<p>{escape(page["summary"])}</p></li>' for page in pages
    )
    return f"""
<section class="site-article">
<h1>GPU NTT for CKKS</h1>
<p class="site-summary">Learn how a GPU multiplies polynomials, one small example at a time.</p>
<p>CKKS allows calculations on encrypted data. It uses polynomials, and the number-theoretic
transform helps multiply them. OpenFHE is the library this project aims to accelerate.</p>
<h2 id="visual-guides">Start here</h2>
<ol>{links}</ol>
<p><a href="{repository}/tree/{revision}/docs">Engineering notebook</a> ·
<a href="{repository}/tree/{revision}/docs/journal">Daily progress</a></p>
</section>"""


def install_generated(staged, destination):
    """Install a complete directory on the same filesystem, restoring on failure."""
    if destination.is_symlink():
        raise ValueError("Refusing to replace a symlink at the documentation output")
    if not destination.exists():
        staged.rename(destination)
        return
    if not destination.is_dir():
        raise ValueError("Expected a generated directory")
    # Keep the backup outside the staging tree so even a failed restore
    # cannot remove the previous site during temporary directory cleanup.
    backup = Path(tempfile.mkdtemp(prefix=".previous-site-", dir=destination.parent))
    try:
        destination.rename(backup / "site")
        try:
            staged.rename(destination)
        except BaseException:
            (backup / "site").rename(destination)
            raise
    finally:
        if not (backup / "site").exists():
            backup.rmdir()
    shutil.rmtree(backup)


def build(*, beginner=False):
    catalog = read_catalog()
    pages = beginner_pages(catalog) if beginner else catalog["pages"]
    entries = [] if beginner else read_journal()
    revision = git_revision()
    repository = catalog["repository"]
    routes = {page["source"]: page["url"] for page in pages + entries}
    search = []
    destination_root = BEGINNER_OUTPUT if beginner else OUTPUT
    destination_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="docs-site-", dir=destination_root.parent) as staging:
        output = Path(staging) / "site"
        shutil.copytree(ROOT / "docs/site-assets", output / "assets")
        if not beginner:
            shutil.copytree(ROOT / "docs/vendor", output / "vendor")
            shutil.copy2(ROOT / "docs/math-rendering.js", output / "math-rendering.js")
            shutil.copy2(ROOT / "docs/lesson-examples.js", output / "lesson-examples.js")

        def write_page(page, body, toc="", legacy_head=""):
            destination = output / page["url"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(shell(page, body, pages, revision, repository, toc, legacy_head,
                                         catalog["public_base_url"], beginner=beginner))
            parser = PageLinks()
            # Strip scripts/styles from indexed text, keeping the article itself.
            indexed = re.sub(r"<(script|style)\b[^>]*>[\s\S]*?</\1>", "", body)
            parser.feed(indexed)
            search.append({
                "title": page["title"], "summary": page["summary"],
                "group": page["group"], "url": page["url"],
                "text": " ".join(" ".join(parser.text).split()),
            })

        for position, page in enumerate(pages + entries):
            if beginner:
                # A public deep dive can use the canonical Markdown article;
                # shorter lessons keep their separately edited guide text.
                text = page["text"] if "text" in page else (ROOT / page["source"]).read_text()
                body, _, _ = render_markdown(text)
                body = preserve_title_anchor(body)
                body = rewrite_links(body, page["source"], page["url"], routes, repository, revision)
                demo = visual_lesson(page["visual_demo"]) if page.get("visual_demo") else ""
                following = pages[position + 1] if position + 1 < len(pages) else None
                url, label = (following["url"], "Next · " + following["title"]) if following else ("index.html", "Back to the guide")
                write_page(page, f'<article class="site-article"><h1>{escape(page["title"])}</h1>'
                                 f'{body}</article>{demo}<nav class="site-article site-read-next" '
                                 f'aria-label="Continue reading"><a href="{url}">{escape(label)}</a></nav>')
                continue
            text = (ROOT / page["source"]).read_text()
            if page["source"].endswith(".html"):
                head = re.search(r"<head>([\s\S]*?)</head>", text)[1]
                head = re.sub(r"<title>[\s\S]*?</title>|<meta[^>]*>", "", head)
                head = head.replace('href="site-assets/', 'href="assets/')
                body = re.search(r"<body[^>]*>([\s\S]*?)</body>", text)[1]
                body = body.replace("<main>", '<div class="legacy-main">').replace("</main>", "</div>")
                body = preserve_title_anchor(body)
                # HTML explainers have root-relative sibling assets already.
                body = rewrite_links(body, page["source"], page["url"], routes, repository, revision)
                write_page(page, concise_article(page, '<div class="site-legacy">' + body + "</div>"),
                           legacy_head=head)
            else:
                body, toc, _ = render_markdown(text, dollar_math=page.get("dollar_math", False))
                body = rewrite_links(body, page["source"], page["url"], routes, repository, revision)
                body = preserve_title_anchor(body)
                content = concise_article(page, '<article class="site-article">' + body + "</article>")
                if page["group"] == "Daily journal":
                    content = f'<div class="site-journal-banner"><time datetime="{page["date"]}">{page["date"]}</time><span>{escape(page["phase"])}</span><a href="../journal.html">← All entries</a></div>' + content
                write_page(page, content, toc)

        home = {"url": "index.html", "title": "Building the GPU path for CKKS",
                "summary": "The open engineering notebook for ntt-gpu: progress, reasoning, and exactness.",
                "group": "Start here"}
        write_page(home, beginner_home(pages, repository, revision) if beginner else home_content(pages, entries))
        journal = {"url": "journal.html", "title": "Daily engineering journal",
                   "summary": "Dated outcomes, reasoning, verification, and next steps.",
                   "group": "Daily journal"}
        if not beginner:
            write_page(journal, f"""
<div class="site-journal-intro"><h1>Daily journal</h1><p>Read what changed, why it changed and which checks ran on each calendar date. An older entry may describe work that was unfinished then. Its results remain tied to the recorded source version and machine. Use the <a href="openfhe-integration-plan.html">current roadmap</a> to find today’s milestone; a roadmap working day is not a calendar date.</p></div>
<section><h2>Entries</h2><div class="site-journal-list">{entry_cards(entries, 'journal.html')}</div></section>""")
        (output / "search-index.json").write_text(json.dumps(search, ensure_ascii=False))
        (output / "search-index.js").write_text(
            "window.nttNotebookSearchIndex = " + json.dumps(search, ensure_ascii=False) + ";\n"
        )
        (output / ".nojekyll").touch()
        count = check_links(output)
        install_generated(output, destination_root)
    print(f"Built {count} HTML pages, including {len(entries)} journal entries.")
    print(f"Validated local links and fragments. Output: {destination_root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Build and validate the site (validation is always enabled).")
    parser.add_argument("--beginner", action="store_true", help="Build the public beginner guide.")
    args = parser.parse_args()
    try:
        build(beginner=args.beginner)
    except (ValueError, OSError) as error:
        raise SystemExit(f"Documentation build failed: {error}") from error


if __name__ == "__main__":
    main()
