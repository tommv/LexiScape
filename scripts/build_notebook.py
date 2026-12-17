#!/usr/bin/env python3
"""Dual-target self-contained notebook compiler for LexiScape.

Compiles the modular Python engines in src/lexiscape/ and interactive UI cells
in notebook_cells/ into a single, 100% self-contained .ipynb file for either:
  - Google Colab (--target colab): includes !pip/!npm installs, optional Drive
    project folder mount (minimal Drive-only permissions; zero Cloud/Sheets OAuth),
    and unified ';'-CSV + formatted .xlsx curation backend inside LS_exports/
  - Local JupyterLab (--target jupyter): includes local <project_folder>/LS_exports/
    storage, unified ';'-CSV + formatted .xlsx backend, and ipywidgets form cards

Notebook Flow (Sequential Step 0 -> Step 6, plus optional Step 7 on Colab):
  - Step 0: Setup & Engine Loader (single clearly sectioned engine cell)
  - Step 1: Select Project Folder & Resume Session
  - Step 2: Load Corpus & Attach Metadata (Optional)
  - Step 3: Extract & Curate Terms
  - Step 4: Cluster Terms Semantically
  - Step 5: Index Curated Terms
  - Step 6: Build, Visualize & Export Network
  - Step 7 (Colab only): Disconnect Google Drive & Revoke Access (Optional)

Usage:
    python scripts/build_notebook.py --target colab --version 1.2
    python scripts/build_notebook.py --target jupyter --version 1.2
    python scripts/build_notebook.py --target both --version 1.2
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src" / "lexiscape"
CELLS_DIR = REPO_ROOT / "notebook_cells"
DIST_DIR = REPO_ROOT / "dist"


def _cell_id(label: str) -> str:
    return hashlib.sha1(label.encode("utf-8")).hexdigest()[:12]


def _to_source_lines(text: str) -> list[str]:
    text = text.rstrip("\n")
    if not text:
        return []
    return text.splitlines(keepends=True)


def strip_internal_imports(source: str) -> str:
    """Uses Python AST to remove `from lexiscape...` / `import lexiscape...` and module docstring."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    drop_ranges: list[tuple[int, int]] = []

    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        drop_ranges.append((tree.body[0].lineno, tree.body[0].end_lineno or tree.body[0].lineno))

    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("lexiscape"):
            drop_ranges.append((node.lineno, node.end_lineno or node.lineno))
        elif isinstance(node, ast.Import) and any(alias.name.startswith("lexiscape") for alias in node.names):
            drop_ranges.append((node.lineno, node.end_lineno or node.lineno))

    drop_lines: set[int] = set()
    for start, end in drop_ranges:
        drop_lines.update(range(start, end + 1))

    kept = [line for idx, line in enumerate(lines, start=1) if idx not in drop_lines]
    return "".join(kept).lstrip("\n")


def _validate_cell_syntax(source: str, label: str) -> None:
    """Validates Python syntax of a code cell (ignoring IPython `!` shell magics)."""
    sanitized_lines = [
        ("pass  # magic\n" if line.lstrip().startswith("!") else line)
        for line in source.splitlines(keepends=True)
    ]
    try:
        ast.parse("".join(sanitized_lines))
    except SyntaxError as exc:
        raise SyntaxError(f"Compiled cell '{label}' failed syntax validation: {exc}") from exc


def _make_markdown_cell(source: str, cell_key: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": _cell_id(cell_key),
        "metadata": {"id": _cell_id(cell_key)},
        "source": _to_source_lines(source),
    }


def _make_code_cell(source: str, cell_key: str, target: str, collapsed: bool = False) -> dict:
    _validate_cell_syntax(source, cell_key)
    cid = _cell_id(cell_key)
    metadata: dict = {"id": cid}
    if target == "colab":
        metadata["cellView"] = "form"
    elif collapsed:
        metadata["jupyter"] = {"source_hidden": True}
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cid,
        "metadata": metadata,
        "outputs": [],
        "source": _to_source_lines(source),
    }


def _extract_title_and_intro(source: str) -> tuple[str, list[str]]:
    """Extracts leading `# @title ...` and immediate `# @markdown ...` lines from a cell."""
    title = ""
    intro_md: list[str] = []
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped:
            if title and not intro_md:
                continue
            if intro_md:
                break
            continue
        if stripped.startswith("# @title"):
            title = stripped[len("# @title") :].strip()
        elif stripped.startswith("# @markdown"):
            intro_md.append(stripped[len("# @markdown") :].strip())
        else:
            break
    return title, intro_md


def _inline_md_to_html(text: str) -> str:
    """Converts simple inline markdown (hr, bold, italic, code) to clean HTML for ipywidgets."""
    s = text.strip()
    if s in ("---", "***", "___"):
        return "<hr style='margin:8px 0;border:none;border-top:1px solid #d0d7de;'>"
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"`([^`]+)`", r"<code style='background:#eef2f6;padding:1px 4px;border-radius:3px;'>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*([^*]+)\*", r"<span style='color:#4b5563;'><i>\1</i></span>", s)
    return f"<div style='margin:4px 0 2px;font-size:13px;'>{s}</div>"


def _pretty_param_label(var_name: str) -> str:
    overrides = {
        "project_folder": "Project Folder",
        "file_path": "Corpus Path (file or .txt folder)",
        "textual_fields": "Text Column",
        "language": "Language",
        "min_c_value": "Min C-Value (Termhood)",
        "min_freq": "Min Occurrences",
        "min_doc_count": "Min Documents",
        "min_topG2": "Min Keyness (topG2)",
        "list_length": "Max Terms to Keep",
        "max_length": "Max Words per Phrase",
        "monograms_forbidden": "Exclude Single Words",
        "detect_named_entities": "Detect Named Entities (merge entity variants)",
        "use_default_stoplist": "Use Default Stoplist",
        "custom_stoplist_file": "Custom Stoplist Path",
        "linguistic_preprocessing": "Group Inflections by Lemma",
        "grammatical_criterion": "Phrase Type",
        "ranking_principle": "Rank By",
        "load_from_curation": "Use Curated Spreadsheet",
        "word_boundaries": "Match Whole Words Only",
        "case_sensitive": "Case-Sensitive Matching",
        "one_occurrence_per_sentence": "Count Once per Sentence",
        "non_overlapping_longest_match": "Prefer Longer Phrases (No Sub-phrase Overlap)",
        "doc_code": "Document Code",
    }
    if var_name in overrides:
        return overrides[var_name]
    return " ".join(part.capitalize() for part in var_name.split("_") if part)


def _param_placeholder(var_name: str) -> str:
    placeholders = {
        "project_folder": "e.g. data/ or /path/to/your/project_folder",
        "file_path": "e.g. data/ or corpus.csv",
        "textual_fields": "e.g. text (or title, text)",
        "custom_stoplist_file": "Optional path to .txt or .csv stoplist",
    }
    return placeholders.get(var_name, "")


def _parse_colab_param_spec(spec_raw: str) -> dict:
    spec_str = spec_raw.strip()
    if spec_str.startswith("["):
        options = json.loads(spec_str)
        return {"kind": "dropdown", "options": options}
    if spec_str.startswith("{"):
        json_like = re.sub(r'([{,]\s*)([A-Za-z_]\w*)\s*:', r'\1"\2":', spec_str)
        parsed = json.loads(json_like)
        ptype = str(parsed.get("type", "string")).lower()
        parsed["kind"] = ptype
        return parsed
    return {"kind": "string"}


def _build_widget_def(item: dict) -> str:
    var_name = item["var_name"]
    label = item["label"]
    default_val = item["default"]
    spec = item["spec"]
    kind = spec.get("kind", "string")
    w_id = f"_w_{var_name}"
    placeholder = _param_placeholder(var_name)

    if var_name == "textual_fields":
        return "\n".join(
            [
                "_tf_prev = str(globals().get('textual_fields') or '').strip()",
                "_tf_cols = []",
                "try:",
                "    _tf_df = globals().get('parsed_corpus_df')",
                "    if _tf_df is None or not hasattr(_tf_df, 'columns') or _tf_df.empty:",
                "        _tf_df = lexiscape_load_parsed_corpus()",
                "    _tf_cols = [str(c) for c in _tf_df.columns]",
                "except Exception:",
                "    _tf_cols = []",
                "if not _tf_cols:",
                f"    _tf_cols = [{str(default_val)!r}]",
                "if _tf_prev in _tf_cols:",
                "    _tf_default = _tf_prev",
                f"elif {str(default_val)!r} in _tf_cols:",
                f"    _tf_default = {str(default_val)!r}",
                "else:",
                "    _tf_default = _tf_cols[0]",
                "textual_fields = _tf_default",
                f"{w_id} = widgets.Dropdown(options=_tf_cols, value=_tf_default, "
                f"description={label + ':'!r}, style={{'description_width': '230px'}}, "
                f"layout=widgets.Layout(width='540px'))",
            ]
        )
    if kind == "dropdown":
        opts = spec["options"]
        return (
            f"{w_id} = widgets.Dropdown(options={opts!r}, value={default_val!r}, "
            f"description={label + ':'!r}, style={{'description_width': '230px'}}, "
            f"layout=widgets.Layout(width='540px'))"
        )
    if kind == "boolean":
        return (
            f"{w_id} = widgets.Checkbox(value={bool(default_val)!r}, "
            f"description={label!r}, indent=False, style={{'description_width': 'initial'}})"
        )
    if kind == "slider":
        s_min = spec.get("min", 0)
        s_max = spec.get("max", 100)
        s_step = spec.get("step", 1)
        is_float = any(isinstance(v, float) for v in (default_val, s_min, s_max, s_step))
        cls_name = "FloatSlider" if is_float else "IntSlider"
        fmt_arg = ", readout_format='.2f'" if isinstance(s_step, float) and s_step < 0.1 else ""
        return (
            f"{w_id} = widgets.{cls_name}(value={default_val!r}, min={s_min!r}, max={s_max!r}, "
            f"step={s_step!r}{fmt_arg}, description={label + ':'!r}, "
            f"style={{'description_width': '230px'}}, layout=widgets.Layout(width='540px'))"
        )
    if kind == "integer":
        return (
            f"{w_id} = widgets.IntText(value={int(default_val)!r}, description={label + ':'!r}, "
            f"style={{'description_width': '230px'}}, layout=widgets.Layout(width='380px'))"
        )
    if kind == "number":
        return (
            f"{w_id} = widgets.FloatText(value={float(default_val)!r}, description={label + ':'!r}, "
            f"style={{'description_width': '230px'}}, layout=widgets.Layout(width='380px'))"
        )
    ph_arg = f", placeholder={placeholder!r}" if placeholder else ""
    return (
        f"{w_id} = widgets.Text(value={str(default_val)!r}{ph_arg}, description={label + ':'!r}, "
        f"style={{'description_width': '230px'}}, layout=widgets.Layout(width='540px'))"
    )


def _indent_code(code: str, spaces: int = 4) -> str:
    pad = " " * spaces
    return "\n".join((pad + line if line.strip() else "") for line in code.splitlines())


def _extract_panel_intro_html(source: str) -> str:
    """Extracts the short introduction from leading `# @markdown` lines and renders it as a clean HTML intro box."""
    _, intro_lines = _extract_title_and_intro(source)
    cleaned = []
    for line in intro_lines:
        s = re.sub(r"^\*\*▶ RUN THIS CELL TO LOAD THE USER PANEL\*\*\s*[—–-]\s*", "", line.strip())
        if s:
            cleaned.append(s)
    if not cleaned:
        return ""
    body_html = " ".join(
        re.sub(
            r"\*([^*]+)\*",
            r"<i>\1</i>",
            re.sub(
                r"\*\*([^*]+)\*\*",
                r"<b>\1</b>",
                re.sub(
                    r"`([^`]+)`",
                    r"<code style='background:#e2e8f0;padding:1px 4px;border-radius:3px;'>\1</code>",
                    part.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"),
                ),
            ),
        )
        for part in cleaned
    )
    return (
        "<div style='background:#f1f5f9; border-left:3px solid #64748b; border-radius:5px; "
        "padding:8px 12px; margin-bottom:10px; font-size:13px; color:#334155; line-height:1.45;'>"
        f"{body_html}</div>"
    )


_STEP_PANEL_PROMPTS = {
    1: "TO SELECT YOUR PROJECT FOLDER & RESUME SESSION",
    2: "TO LOAD CORPUS AND METADATA",
    3: "TO EXTRACT & CURATE TERMS",
    4: "TO CLUSTER TERMS SEMANTICALLY",
    5: "TO INDEX CURATED TERMS",
    6: "TO BUILD, VISUALIZE & EXPORT NETWORK",
    7: "TO DISCONNECT GOOGLE DRIVE & REVOKE ACCESS",
}


def _step_header_line(target: str, step_num: int = 0) -> str:
    view_hint = "click 'Show code' to view code" if target == "colab" else "click '•••' to view code"
    if step_num == 0:
        text = f"RUN THIS CELL ONCE TO LOAD ALL LEXISCAPE FUNCTIONS ({view_hint})"
    else:
        purpose = _STEP_PANEL_PROMPTS.get(step_num, "FOR THIS STEP")
        text = f"RUN THIS CELL TO LOAD THE USER PANEL {purpose} ({view_hint})"
    return f"# @title {text}" if target == "colab" else f"# {text}"


def _step0_missing_guard_lines() -> list[str]:
    msg_html = (
        "<div style='background:#fef2f2;border-left:4px solid #dc2626;border-radius:6px;"
        "padding:12px 15px;margin:8px 0;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;max-width:740px;'>"
        "<div style='font-weight:700;font-size:14px;color:#991b1b;margin-bottom:4px;'>⛔ Step 0 Not Run Yet</div>"
        "<div style='font-size:13px;color:#1f2937;'>Please run <b>Step 0 — Setup &amp; Project Folder</b> first "
        "to load all LexiScape functions before loading this panel.</div></div>"
    )
    return [
        "if 'lexiscape_require_step_ready' not in globals():",
        "    from IPython.display import display as _ls_gdisp, HTML as _ls_ghtml",
        f"    _ls_gdisp(_ls_ghtml({msg_html!r}))",
    ]


def _compile_form_panel_cell(source: str, button_label: str, step_num: int, target: str) -> str:
    """
    Compiles a parameter-based step cell into an interactive ipywidgets user panel
    (identical in JupyterLab and Google Colab) with:
      - Line 1: `# RUN THIS CELL TO LOAD THE USER PANEL FOR THIS STEP (click '•••' to view code)`
      - Prerequisite guard checking Step 0 + all required prior steps & saved choices
      - Short introduction displayed at the top of the loaded panel
      - Collapsed `⚙️ Advanced Settings` accordion + green Run button
    """
    lines = source.splitlines()
    param_re = re.compile(r"^([A-Za-z_]\w*)\s*=\s*(.+?)\s*#\s*@param\s+(.+)$")

    main_items: list[dict] = []
    adv_sections: list[dict] = []
    current_adv: dict | None = None
    body_start = 0
    seen_param = False

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# @title"):
            continue
        if stripped.startswith("# [LS_ADVANCED_START]") or stripped.startswith("# @advanced_start"):
            prefix = "# [LS_ADVANCED_START]" if stripped.startswith("# [LS_ADVANCED_START]") else "# @advanced_start"
            adv_title = stripped[len(prefix) :].strip() or "⚙️ Advanced Settings"
            current_adv = {"title": adv_title, "items": []}
            adv_sections.append(current_adv)
            continue
        if stripped.startswith("# [LS_ADVANCED_END]") or stripped.startswith("# @advanced_end"):
            current_adv = None
            continue
        if stripped.startswith("# @markdown"):
            md_body = stripped[len("# @markdown") :].strip()
            if current_adv is not None:
                if md_body not in ("---", "***", "___"):
                    current_adv["items"].append({"kind": "html", "html": _inline_md_to_html(md_body)})
            elif seen_param:
                if md_body not in ("---", "**⚙️ Advanced Settings**", "**⚙️ Advanced Matching Rules**"):
                    main_items.append({"kind": "html", "html": _inline_md_to_html(md_body)})
            continue
        m = param_re.match(stripped)
        if m:
            seen_param = True
            var_name, val_expr, spec_raw = m.group(1), m.group(2), m.group(3)
            default_val = ast.literal_eval(val_expr)
            spec = _parse_colab_param_spec(spec_raw)
            entry = {
                "kind": "param",
                "var_name": var_name,
                "label": _pretty_param_label(var_name),
                "default": default_val,
                "spec": spec,
            }
            if current_adv is not None:
                current_adv["items"].append(entry)
            else:
                main_items.append(entry)
            continue
        body_start = idx
        break
    else:
        body_start = len(lines)

    body_source = "\n".join(lines[body_start:]).lstrip("\n")
    _validate_cell_syntax(body_source, f"panel_form_body:{button_label}")

    intro_html = _extract_panel_intro_html(source)
    widget_defs: list[str] = []
    main_widget_vars: list[str] = []
    sync_lines: list[str] = []
    init_globals_lines: list[str] = []
    lbl_counter = 0

    if intro_html:
        widget_defs.append(f"_panel_intro = widgets.HTML({intro_html!r})")
        main_widget_vars.append("_panel_intro")

    def _emit_item(item: dict, target_list: list[str]) -> None:
        nonlocal lbl_counter
        if item["kind"] == "html":
            w_id = f"_lbl_{lbl_counter}"
            lbl_counter += 1
            widget_defs.append(f"{w_id} = widgets.HTML({item['html']!r})")
            target_list.append(w_id)
            return
        var_name = item["var_name"]
        w_id = f"_w_{var_name}"
        if var_name != "textual_fields":
            init_globals_lines.append(f"{var_name} = {item['default']!r}")
        sync_lines.append(f"            globals()[{var_name!r}] = {w_id}.value")
        widget_defs.append(_build_widget_def(item))
        target_list.append(w_id)

    for item in main_items:
        _emit_item(item, main_widget_vars)

    for s_idx, sec in enumerate(adv_sections):
        sec_vars: list[str] = []
        for item in sec["items"]:
            _emit_item(item, sec_vars)
        if sec_vars:
            acc_id = f"_adv_acc_{s_idx}"
            widget_defs.append(
                f"{acc_id} = widgets.Accordion(children=[widgets.VBox([{', '.join(sec_vars)}])], "
                f"layout=widgets.Layout(margin='8px 0 4px 0'))"
            )
            widget_defs.append(f"{acc_id}.set_title(0, {sec['title']!r})")
            widget_defs.append(f"{acc_id}.selected_index = None")
            main_widget_vars.append(acc_id)

    children_expr = ", ".join(main_widget_vars)
    auto_ner_init: list[str] = []
    if any(
        item.get("var_name") == "detect_named_entities"
        for item in main_items + [it for sec in adv_sections for it in sec["items"]]
    ):
        auto_ner_init = [
            "# Auto-set Detect Named Entities based on loaded corpus size (checked on small corpora, unchecked on large)",
            "if 'parsed_corpus_df' in globals() and callable(globals().get('is_small_corpus_for_ner')):",
            "    _ner_col = _w_textual_fields.value if '_w_textual_fields' in locals() else globals().get('textual_fields', 'text')",
            "    _is_small_ner = is_small_corpus_for_ner(globals()['parsed_corpus_df'], textual_fields=_ner_col)",
            "    _w_detect_named_entities.value = bool(_is_small_ner)",
            "    detect_named_entities = bool(_is_small_ner)",
            "    if '_w_textual_fields' in locals():",
            "        def _on_tf_change(_chg):",
            "            _small = is_small_corpus_for_ner(globals()['parsed_corpus_df'], textual_fields=_chg['new'])",
            "            _w_detect_named_entities.value = bool(_small)",
            "        _w_textual_fields.observe(_on_tf_change, names='value')",
            "",
        ]

    inner_lines = [
        "import ipywidgets as widgets",
        "from IPython.display import display, clear_output",
        "",
        *init_globals_lines,
        "",
        *widget_defs,
        *auto_ner_init,
        f"_run_btn = widgets.Button(description={button_label!r}, button_style='success', layout=widgets.Layout(width='300px', margin='10px 0 4px 0'))",
        "_block_out = widgets.Output()",
        f"_block_body = {body_source!r}",
        "",
        "def _on_run_block(_btn):",
        "    with _block_out:",
        "        clear_output(wait=True)",
        "        try:",
        *sync_lines,
        "            exec(_block_body, globals())",
        "        except Exception as _err:",
        "            import traceback",
        "            print(f'❌ Error: {_err}')",
        "            traceback.print_exc()",
        "",
        "_run_btn.on_click(_on_run_block)",
        "_card = widgets.VBox(",
        f"    [{children_expr}, _run_btn],",
        "    layout=widgets.Layout(border='1px solid #d0d7de', border_radius='8px', padding='12px 16px', background='#f8fafc', max_width='740px'),",
        ")",
        "display(_card, _block_out)",
    ]

    code_lines = [
        _step_header_line(target, step_num=step_num),
        *_step0_missing_guard_lines(),
        f"elif lexiscape_require_step_ready({step_num}):",
        _indent_code("\n".join(inner_lines), 4),
    ]
    return "\n".join(code_lines)


def _wrap_widget_panel_cell(source: str, step_num: int, target: str, require_prereq: bool = True) -> str:
    """
    Wraps a native ipywidgets panel cell (Steps 2, 4, 6, and Colab Step 7) with:
      - Line 1: `# RUN THIS CELL TO LOAD THE USER PANEL FOR THIS STEP (...)`
      - Optional prerequisite guard checking Step 0 + required prior steps & saved choices
      - Short introduction injected as `LEXISCAPE_PANEL_INTRO_HTML` at the top of the panel
    """
    intro_html = _extract_panel_intro_html(source)
    body_lines = []
    past_header = False
    for line in source.splitlines():
        stripped = line.strip()
        if not past_header:
            if not stripped or stripped.startswith("# @title") or stripped.startswith("# @markdown"):
                continue
            past_header = True
        body_lines.append(line)
    body_src = "\n".join(body_lines).lstrip("\n")
    _validate_cell_syntax(body_src, f"widget_panel_step_{step_num}")

    if not require_prereq:
        code_lines = [
            _step_header_line(target, step_num=step_num),
            f"LEXISCAPE_PANEL_INTRO_HTML = {intro_html!r}",
            body_src,
        ]
        return "\n".join(code_lines)

    code_lines = [
        _step_header_line(target, step_num=step_num),
        *_step0_missing_guard_lines(),
        f"elif lexiscape_require_step_ready({step_num}):",
        f"    LEXISCAPE_PANEL_INTRO_HTML = {intro_html!r}",
        _indent_code(body_src, 4),
    ]
    return "\n".join(code_lines)


def _read_src(rel_path: str) -> str:
    return strip_internal_imports((SRC_DIR / rel_path).read_text(encoding="utf-8"))


def _read_cell(filename: str) -> str:
    return (CELLS_DIR / filename).read_text(encoding="utf-8")


def _build_workspace_helpers_src() -> str:
    """Returns shared Step 0 workspace (LS_exports/) and styled status box helpers."""
    return '''
import os as _ls_os
import re as _ls_re
import pandas as _ls_pd
from IPython.display import display as _ls_display, HTML as _ls_HTML

lexiscape_project_name = globals().get("lexiscape_project_name", "LexiScape_Session")
lexiscape_data_dir = globals().get("lexiscape_data_dir", "")
lexiscape_drive_dir = globals().get("lexiscape_drive_dir", "")
lexiscape_drive_rel_path = globals().get("lexiscape_drive_rel_path", "")
lexiscape_exports_dir = globals().get("lexiscape_exports_dir", "")
lexiscape_checkpoints_dir = globals().get("lexiscape_checkpoints_dir", "")


def _lexiscape_sanitize_project_name(raw_name):
    cleaned = _ls_re.sub(r"\\W+", "_", str(raw_name or "LexiScape_Session").strip()).strip("_")
    return cleaned or "LexiScape_Session"


def lexiscape_configure_workspace(corpus_input_path=None):
    """
    Configures unified LS_exports/ storage:
      - JupyterLab: <corpus_folder>/LS_exports/ (derived from the folder containing the corpus)
      - Colab: <corpus_Drive_folder>/LS_exports/ whenever Drive is connected or corpus is in /content/drive/,
        else temporary /content/LS_exports/
    """
    global lexiscape_project_name, lexiscape_data_dir, lexiscape_drive_rel_path
    global lexiscape_exports_dir, lexiscape_checkpoints_dir

    if LEXISCAPE_RUNTIME == "colab":
        corpus_abs = ""
        if corpus_input_path and str(corpus_input_path).strip():
            corpus_abs = _ls_os.path.abspath(_ls_os.path.expanduser(str(corpus_input_path).strip()))

        if corpus_abs and corpus_abs.startswith("/content/drive/"):
            if _ls_os.path.isdir(corpus_abs):
                base_dir = corpus_abs
                proj_seed = _ls_os.path.basename(_ls_os.path.normpath(base_dir))
            else:
                base_dir = _ls_os.path.dirname(corpus_abs)
                proj_seed = _ls_os.path.splitext(_ls_os.path.basename(corpus_abs))[0]
            lexiscape_drive_rel_path = base_dir[len("/content/drive/") :].lstrip("/")
        elif lexiscape_drive_dir and _ls_os.path.isdir(lexiscape_drive_dir):
            base_dir = lexiscape_drive_dir
            proj_seed = _ls_os.path.basename(_ls_os.path.normpath(base_dir))
            if base_dir.startswith("/content/drive/"):
                lexiscape_drive_rel_path = base_dir[len("/content/drive/") :].lstrip("/")
        else:
            base_dir = "/content" if _ls_os.path.isdir("/content") else _ls_os.getcwd()
            if corpus_abs:
                base_name = _ls_os.path.basename(_ls_os.path.normpath(corpus_abs))
                proj_seed = _ls_os.path.splitext(base_name)[0] if _ls_os.path.isfile(corpus_abs) else base_name
            else:
                proj_seed = "LexiScape_Session"
        lexiscape_data_dir = base_dir
        lexiscape_exports_dir = _ls_os.path.join(base_dir, "LS_exports")
        lexiscape_checkpoints_dir = _ls_os.path.join(lexiscape_exports_dir, "checkpoints")
        lexiscape_project_name = _lexiscape_sanitize_project_name(proj_seed)
    else:
        if corpus_input_path and str(corpus_input_path).strip():
            resolved = _ls_os.path.abspath(_ls_os.path.expanduser(str(corpus_input_path).strip()))
            if _ls_os.path.isdir(resolved):
                data_dir = resolved
                proj_seed = _ls_os.path.basename(_ls_os.path.normpath(data_dir))
            else:
                data_dir = _ls_os.path.dirname(resolved) or _ls_os.getcwd()
                proj_seed = _ls_os.path.splitext(_ls_os.path.basename(resolved))[0]
        else:
            data_dir = lexiscape_data_dir or _ls_os.getcwd()
            proj_seed = _ls_os.path.basename(_ls_os.path.normpath(data_dir))
        lexiscape_data_dir = data_dir
        lexiscape_exports_dir = _ls_os.path.join(data_dir, "LS_exports")
        lexiscape_checkpoints_dir = _ls_os.path.join(lexiscape_exports_dir, "checkpoints")
        lexiscape_project_name = _lexiscape_sanitize_project_name(proj_seed)

    _ls_os.makedirs(lexiscape_exports_dir, exist_ok=True)
    _ls_os.makedirs(lexiscape_checkpoints_dir, exist_ok=True)
    return {
        "project_name": lexiscape_project_name,
        "data_dir": lexiscape_data_dir,
        "exports_dir": lexiscape_exports_dir,
        "checkpoints_dir": lexiscape_checkpoints_dir,
    }


def lexiscape_resolve_input_path(raw_path):
    """Resolves a user-entered corpus or metadata path (handles ~, quotes, escaped spaces, or relative to data_dir)."""
    raw = str(raw_path or "").strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        raw = raw[1:-1].strip()
    if not raw:
        return ""
    expanded = _ls_os.path.expanduser(raw)
    if _ls_os.path.exists(expanded):
        return expanded
    unescaped = expanded.replace("\\\\ ", " ")
    if _ls_os.path.exists(unescaped):
        return unescaped
    base = globals().get("lexiscape_data_dir") or ""
    if base:
        for cand_rel in (expanded, unescaped):
            candidate = _ls_os.path.join(base, cand_rel)
            if _ls_os.path.exists(candidate):
                return candidate
    return expanded


def lexiscape_ckpt_path(filename):
    """Returns a checkpoint path inside LS_exports/checkpoints/."""
    ckpt_dir = globals().get("lexiscape_checkpoints_dir") or ""
    if not ckpt_dir:
        lexiscape_configure_workspace()
        ckpt_dir = lexiscape_checkpoints_dir
    _ls_os.makedirs(ckpt_dir, exist_ok=True)
    return _ls_os.path.join(ckpt_dir, filename)


def lexiscape_export_path(filename):
    """Returns an export file path directly inside LS_exports/."""
    exp_dir = globals().get("lexiscape_exports_dir") or ""
    if not exp_dir:
        lexiscape_configure_workspace()
        exp_dir = lexiscape_exports_dir
    _ls_os.makedirs(exp_dir, exist_ok=True)
    return _ls_os.path.join(exp_dir, filename)


def lexiscape_embeddings_dir():
    """Keeps ChromaDB SQLite on fast local disk in Colab, or inside LS_exports/ in JupyterLab."""
    if LEXISCAPE_RUNTIME == "colab":
        return "/content/embeddings_cluster" if _ls_os.path.isdir("/content") else "embeddings_cluster"
    exp_dir = globals().get("lexiscape_exports_dir") or ""
    if not exp_dir:
        lexiscape_configure_workspace()
        exp_dir = lexiscape_exports_dir
    return _ls_os.path.join(exp_dir, "embeddings_cluster")


def lexiscape_load_parsed_corpus():
    """Loads parsed_corpus_df from active RAM or LS_exports/checkpoints/."""
    if "parsed_corpus_df" in globals() and isinstance(globals()["parsed_corpus_df"], _ls_pd.DataFrame) and not globals()["parsed_corpus_df"].empty:
        return globals()["parsed_corpus_df"].copy()
    proj = globals().get("lexiscape_project_name", "LexiScape_Session")
    candidates = []
    ckpt_dir = globals().get("lexiscape_checkpoints_dir") or ""
    if ckpt_dir:
        candidates.append(_ls_os.path.join(ckpt_dir, f"{proj}_parsed_corpus_output.csv"))
        if _ls_os.path.isdir(ckpt_dir):
            for fname in sorted(_ls_os.listdir(ckpt_dir)):
                if fname.endswith("_parsed_corpus_output.csv"):
                    candidates.append(_ls_os.path.join(ckpt_dir, fname))
    candidates.extend([
        _ls_os.path.join("projects", proj, "checkpoints", f"{proj}_parsed_corpus_output.csv"),
        f"{proj}_parsed_corpus_output.csv",
        "parsed_corpus_output.csv",
    ])
    for cand in candidates:
        if _ls_os.path.exists(cand):
            df_loaded = _ls_pd.read_csv(cand)
            globals()["parsed_corpus_df"] = df_loaded
            return df_loaded.copy()
    raise FileNotFoundError("Parsed corpus not found. Please run Step 2 (Load Corpus & Attach Metadata) first.")


def lexiscape_status_box(title, body_html, next_step=None, tone="success"):
    """Displays a clean styled status summary card inviting the user to the next step."""
    palettes = {
        "success": ("#f0fdf4", "#16a34a", "#14532d"),
        "info": ("#eff6ff", "#2563eb", "#1e3a8a"),
        "warning": ("#fffbeb", "#d97706", "#78350f"),
        "error": ("#fef2f2", "#dc2626", "#991b1b"),
    }
    bg, border, heading = palettes.get(tone, palettes["success"])
    next_html = (
        f"<div style='margin-top:8px; padding-top:8px; border-top:1px solid rgba(0,0,0,0.08); "
        f"font-size:13px; color:{heading};'><b>👉 Next step:</b> {next_step}</div>"
        if next_step
        else ""
    )
    html = (
        f"<div style='background:{bg}; border-left:4px solid {border}; border-radius:6px; "
        f"padding:12px 15px; margin:10px 0; font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif; max-width:760px;'>"
        f"<div style='font-weight:700; font-size:14px; color:{heading}; margin-bottom:4px;'>{title}</div>"
        f"<div style='font-size:13px; color:#1f2937; line-height:1.45;'>{body_html}</div>"
        f"{next_html}"
        f"</div>"
    )
    _ls_display(_ls_HTML(html))


lexiscape_completed_steps = globals().get("lexiscape_completed_steps", set())
_lexiscape_step4_curated_df = None


def lexiscape_mark_step_done(step_num):
    """Records a completed pipeline step so downstream panels can unlock cleanly."""
    global lexiscape_completed_steps
    lexiscape_completed_steps.add(int(step_num))


def _lexiscape_find_ckpt(suffix):
    """Finds a checkpoint in LS_exports/checkpoints/ matching <proj>_<suffix> or any *_<suffix>."""
    ckpt_dir = globals().get("lexiscape_checkpoints_dir") or ""
    proj = globals().get("lexiscape_project_name", "")
    if not ckpt_dir or not _ls_os.path.isdir(ckpt_dir):
        return None
    preferred = _ls_os.path.join(ckpt_dir, f"{proj}_{suffix}")
    if proj and _ls_os.path.isfile(preferred):
        return preferred
    for fname in sorted(_ls_os.listdir(ckpt_dir)):
        if fname.endswith(f"_{suffix}") or fname == suffix:
            return _ls_os.path.join(ckpt_dir, fname)
    return None


def lexiscape_select_project_folder(raw_folder_path):
    """
    Connects a project folder (local or Google Drive), sets up <folder>/LS_exports/,
    and resets stale in-memory session state before scanning for resumable checkpoints.
    """
    global lexiscape_project_name, lexiscape_data_dir, lexiscape_drive_dir, lexiscape_drive_rel_path
    global lexiscape_exports_dir, lexiscape_checkpoints_dir, lexiscape_completed_steps, _lexiscape_step4_curated_df

    raw = str(raw_folder_path or "").strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        raw = raw[1:-1].strip()
    if not raw:
        raise ValueError("Project folder path cannot be empty.")

    expanded = _ls_os.path.expanduser(raw)
    if not _ls_os.path.exists(expanded) and "\\\\ " in raw:
        expanded = expanded.replace("\\\\ ", " ")
    folder_abs = _ls_os.path.abspath(expanded)
    if _ls_os.path.isfile(folder_abs):
        folder_abs = _ls_os.path.dirname(folder_abs) or _ls_os.getcwd()

    _ls_os.makedirs(folder_abs, exist_ok=True)
    lexiscape_data_dir = folder_abs
    lexiscape_exports_dir = _ls_os.path.join(folder_abs, "LS_exports")
    lexiscape_checkpoints_dir = _ls_os.path.join(lexiscape_exports_dir, "checkpoints")
    _ls_os.makedirs(lexiscape_exports_dir, exist_ok=True)
    _ls_os.makedirs(lexiscape_checkpoints_dir, exist_ok=True)

    proj_seed = _ls_os.path.basename(_ls_os.path.normpath(folder_abs))
    lexiscape_project_name = _lexiscape_sanitize_project_name(proj_seed)

    if folder_abs.startswith("/content/drive/"):
        lexiscape_drive_dir = folder_abs
        lexiscape_drive_rel_path = folder_abs[len("/content/drive/") :].lstrip("/")
    elif LEXISCAPE_RUNTIME == "colab":
        lexiscape_drive_dir = ""
        lexiscape_drive_rel_path = ""

    # Clear prior project DataFrames in RAM so switching folders never leaks state
    for var_name in ("parsed_corpus_df", "active_df", "clusters_df", "current_occ_df", "current_terms_df"):
        globals().pop(var_name, None)
    _lexiscape_step4_curated_df = None
    lexiscape_completed_steps = {0, 1}

    return {
        "project_name": lexiscape_project_name,
        "data_dir": lexiscape_data_dir,
        "exports_dir": lexiscape_exports_dir,
        "checkpoints_dir": lexiscape_checkpoints_dir,
    }


def lexiscape_scan_workspace(display_report=True):
    """
    Scans <project_folder>/LS_exports/ for existing checkpoints and curation tables from
    earlier runs (even across different runtimes), re-hydrates them into memory, unlocks
    every completed step, and reports which step the user can resume from directly.
    """
    global _lexiscape_step4_curated_df
    proj = globals().get("lexiscape_project_name", "LexiScape_Session")
    exp_dir = globals().get("lexiscape_exports_dir") or ""
    data_dir = globals().get("lexiscape_data_dir") or ""

    status = {
        "step2_corpus": False,
        "step3_extracted": False,
        "step3_curated_count": None,
        "step4_clusters": False,
        "step5_indexed": False,
        "step6_network": False,
        "resume_step": 2,
    }
    rows_html = []

    # Step 2: Parsed corpus (+ any merged metadata)
    parsed_p = _lexiscape_find_ckpt("parsed_corpus_output.csv")
    if parsed_p:
        try:
            df_c = _ls_pd.read_csv(parsed_p)
            if not df_c.empty:
                globals()["parsed_corpus_df"] = df_c
                lexiscape_mark_step_done(2)
                status["step2_corpus"] = True
                meta_cols = [c for c in df_c.columns if c not in ("text", "lexiscape_id")]
                rows_html.append(
                    f"<li>✅ <b>Step 2 — Corpus &amp; Metadata:</b> Found <b>{len(df_c):,}</b> documents "
                    f"({len(meta_cols)} metadata column(s)).</li>"
                )
        except Exception:
            pass
    if not status["step2_corpus"]:
        rows_html.append("<li>⬜ <b>Step 2 — Corpus &amp; Metadata:</b> Not run yet.</li>")

    # Step 3: Extracted terms & lexical curation
    ext_tsv = _lexiscape_find_ckpt("extracted_terms_output.tsv")
    lex_csv = _ls_os.path.join(exp_dir, "01_Lexical_Curation.csv") if exp_dir else ""
    lex_xlsx = _ls_os.path.join(exp_dir, f"LexiScape_{proj}.xlsx") if exp_dir else ""
    has_lex_file = bool((lex_csv and _ls_os.path.isfile(lex_csv)) or (lex_xlsx and _ls_os.path.isfile(lex_xlsx)))
    n_extracted = 0
    if ext_tsv:
        try:
            df_ext = _ls_pd.read_csv(ext_tsv, sep="\\t")
            if not df_ext.empty:
                globals()["active_df"] = df_ext
                n_extracted = len(df_ext)
                lexiscape_mark_step_done(3)
                status["step3_extracted"] = True
        except Exception:
            pass
    elif has_lex_file:
        lexiscape_mark_step_done(3)
        status["step3_extracted"] = True

    if status["step3_extracted"]:
        if has_lex_file:
            try:
                df_cur = load_lexical_curation(project_name=proj)
                cur_cnt = len(df_cur) if df_cur is not None else 0
                status["step3_curated_count"] = cur_cnt
                if cur_cnt > 0:
                    _lexiscape_step4_curated_df = df_cur
                    rows_html.append(
                        f"<li>✅ <b>Step 3 — Extracted &amp; Curated Terms:</b> Found <code>01_Lexical_Curation</code> "
                        f"with <b>{cur_cnt}</b> term(s) marked <code>y</code>.</li>"
                    )
                else:
                    rows_html.append(
                        f"<li>⚠️ <b>Step 3 — Extracted Terms:</b> Found {n_extracted or 'saved'} extracted terms, "
                        "but <b>0 terms marked <code>y</code></b> in <code>01_Lexical_Curation</code> yet.</li>"
                    )
            except Exception:
                rows_html.append("<li>✅ <b>Step 3 — Extracted Terms:</b> Found previous extraction checkpoint.</li>")
        else:
            rows_html.append(
                f"<li>⚠️ <b>Step 3 — Extracted Terms:</b> Found {n_extracted or 'saved'} extracted terms checkpoint, "
                "but no <code>01_Lexical_Curation</code> spreadsheet in <code>LS_exports/</code> yet.</li>"
            )
    else:
        rows_html.append("<li>⬜ <b>Step 3 — Extract &amp; Curate Terms:</b> Not run yet.</li>")

    # Step 4: 3-tier semantic clusters
    cl_tsv = _lexiscape_find_ckpt("semantic_clusters_checkpoint.tsv")
    cl_csv = _ls_os.path.join(exp_dir, "02_Semantic_Clusters.csv") if exp_dir else ""
    if cl_tsv:
        try:
            df_cl = _ls_pd.read_csv(cl_tsv, sep="\\t")
            if not df_cl.empty:
                globals()["clusters_df"] = df_cl
                lexiscape_mark_step_done(4)
                status["step4_clusters"] = True
                rows_html.append(
                    f"<li>✅ <b>Step 4 — Semantic Clusters:</b> Found <b>{len(df_cl)}</b> clustered terms.</li>"
                )
        except Exception:
            pass
    elif cl_csv and _ls_os.path.isfile(cl_csv):
        lexiscape_mark_step_done(4)
        status["step4_clusters"] = True
        rows_html.append("<li>✅ <b>Step 4 — Semantic Clusters:</b> Found <code>02_Semantic_Clusters.csv</code>.</li>")
    if not status["step4_clusters"]:
        rows_html.append("<li>⬜ <b>Step 4 — Semantic Clusters:</b> Not run yet.</li>")

    # Step 5: Indexed document-term matrix
    occ_p = _lexiscape_find_ckpt("indexed_corpus_output.csv")
    terms_p = _lexiscape_find_ckpt("curated_terms_final.tsv")
    if occ_p and terms_p:
        try:
            df_occ_r = _ls_pd.read_csv(occ_p)
            df_t_r = _ls_pd.read_csv(terms_p, sep="\\t")
            if not df_t_r.empty:
                globals()["current_occ_df"] = df_occ_r
                globals()["current_terms_df"] = df_t_r
                lexiscape_mark_step_done(5)
                status["step5_indexed"] = True
                rows_html.append(
                    f"<li>✅ <b>Step 5 — Indexed Corpus:</b> Found <b>{len(df_t_r)}</b> indexed terms "
                    f"({len(df_occ_r):,} document–term links).</li>"
                )
        except Exception:
            pass
    if not status["step5_indexed"]:
        rows_html.append("<li>⬜ <b>Step 5 — Index Curated Terms:</b> Not run yet.</li>")

    # Step 6: Network exports
    net_files = []
    if exp_dir and _ls_os.path.isdir(exp_dir):
        net_files = sorted(
            f for f in _ls_os.listdir(exp_dir) if f.endswith("_network.gexf") or f.endswith("_network.html")
        )
    if net_files:
        lexiscape_mark_step_done(6)
        status["step6_network"] = True
        rows_html.append(
            "<li>✅ <b>Step 6 — Network Exports:</b> Found "
            + ", ".join(f"<code>{f}</code>" for f in net_files[:4])
            + ".</li>"
        )
    else:
        rows_html.append("<li>⬜ <b>Step 6 — Build &amp; Export Network:</b> Not run yet.</li>")

    # Determine recommended resume stage
    has_any_prior = any(
        (status["step2_corpus"], status["step3_extracted"], status["step4_clusters"], status["step5_indexed"], status["step6_network"])
    )
    if not status["step2_corpus"]:
        status["resume_step"] = 2
        next_msg = "Move to <b>Step 2 — Load Corpus &amp; Attach Metadata</b> to start your project."
    elif not status["step3_extracted"]:
        status["resume_step"] = 3
        next_msg = "You can resume directly at <b>Step 3 — Extract &amp; Curate Terms</b> (or re-run Step 2 to reload corpus / attach metadata)."
    elif not status["step4_clusters"]:
        status["resume_step"] = 4
        if status["step3_curated_count"] == 0:
            next_msg = "Curate and save <code>01_Lexical_Curation</code> (mark terms with <code>y</code>), then resume at <b>Step 4 — Cluster Terms Semantically</b> (or re-run Step 3)."
        else:
            next_msg = "You can resume directly at <b>Step 4 — Cluster Terms Semantically</b> (or re-run any earlier step if you prefer)."
    elif not status["step5_indexed"]:
        status["resume_step"] = 5
        next_msg = "You can resume directly at <b>Step 5 — Index Curated Terms</b> (or re-run any earlier step if you prefer)."
    elif not status["step6_network"]:
        status["resume_step"] = 6
        next_msg = "You can resume directly at <b>Step 6 — Build, Visualize &amp; Export Network</b> (or re-run any earlier step if you prefer)."
    else:
        status["resume_step"] = 6
        next_msg = "All stages already have saved outputs! Jump straight to <b>Step 6 — Build, Visualize &amp; Export Network</b> to explore or re-style your graph, or re-run any earlier step."

    if display_report:
        heading = (
            f"✅ Step 1 Complete — Previous Work Found in '{proj}' (Ready to Resume!)"
            if has_any_prior
            else f"✅ Step 1 Complete — Project Folder Connected ('{proj}')"
        )
        body = (
            f"<b>Project folder:</b> <code>{data_dir}</code><br>"
            f"<b>Exports &amp; checkpoints folder:</b> <code>{exp_dir}</code>"
            f"<ul style='margin:8px 0 4px 18px;padding:0;'>{''.join(rows_html)}</ul>"
        )
        lexiscape_status_box(heading, body, next_step=next_msg, tone="success" if has_any_prior else "info")

    return status


def lexiscape_resolve_drive_folder_input(
    raw_input,
    mount_root="/content/drive",
    timeout_sec=20.0,
    max_depth=8,
    xattr_getter=None,
):
    """
    Resolves a Google Drive folder input in Colab without any Google Drive API or extra OAuth.
    Accepts:
      - A Google Drive folder URL (e.g. https://drive.google.com/drive/folders/<ID>,
        https://drive.google.com/drive/u/0/folders/<ID>?usp=sharing, https://drive.google.com/open?id=<ID>,
        or https://drive.google.com/drive/my-drive)
      - A full mounted path (e.g. /content/drive/MyDrive/LexiScape/MyProject)
      - A relative Drive path (e.g. MyDrive/LexiScape/MyProject or LexiScape/MyProject)
    For folder URLs, inspects Colab FUSE's native `user.drive.id` extended attribute via BFS
    over directories only (plus `.shortcut-targets-by-id/<ID>` for shared shortcuts).
    """
    import time as _ls_time
    from collections import deque as _ls_deque

    s = str(raw_input or "").strip()
    if not s:
        return _ls_os.path.join(mount_root, "MyDrive", "LexiScape")

    # 1. Google Drive URL handling (zero Drive API / zero extra OAuth)
    if "drive.google.com" in s.lower() or s.lower().startswith(("http://", "https://")):
        if _ls_re.search(r"drive\\.google\\.com/drive(?:/u/\\d+)?/my-drive(?:[/?#]|$)", s, flags=_ls_re.IGNORECASE):
            return _ls_os.path.join(mount_root, "MyDrive")

        m_id = (
            _ls_re.search(r"/folders/([A-Za-z0-9_-]{10,})", s)
            or _ls_re.search(r"[?&]id=([A-Za-z0-9_-]{10,})", s)
        )
        if not m_id:
            raise ValueError(
                "Could not find a Google Drive folder ID in that URL. "
                "Paste a folder URL like 'https://drive.google.com/drive/folders/<FOLDER_ID>' "
                "or a Drive path like 'MyDrive/LexiScape/MyProject'."
            )
        folder_id = m_id.group(1)
        print(f"🔎 Resolving Google Drive folder URL (ID: {folder_id}) inside mounted Drive...", flush=True)

        def _get_drive_id(path):
            if xattr_getter is not None:
                val = xattr_getter(path)
                return str(val).strip() if val is not None else ""
            if hasattr(_ls_os, "getxattr"):
                try:
                    raw = _ls_os.getxattr(path, "user.drive.id")
                    return raw.decode("utf-8", errors="ignore").strip()
                except OSError:
                    return ""
            return ""

        # Fast O(1) check for shared-folder shortcuts in Colab FUSE
        shortcut_parent = _ls_os.path.join(mount_root, ".shortcut-targets-by-id", folder_id)
        if _ls_os.path.isdir(shortcut_parent):
            try:
                sub_dirs = [e.path for e in _ls_os.scandir(shortcut_parent) if e.is_dir(follow_symlinks=True)]
                for sub in sub_dirs:
                    if _get_drive_id(sub) == folder_id:
                        print(f"✅ Resolved Drive URL -> {sub}", flush=True)
                        return sub
                if len(sub_dirs) == 1:
                    print(f"✅ Resolved Drive shortcut URL -> {sub_dirs[0]}", flush=True)
                    return sub_dirs[0]
            except OSError:
                pass

        # Breadth-first search over directories only (finds shallow project folders in <1s)
        roots = [
            p
            for p in (
                _ls_os.path.join(mount_root, "MyDrive"),
                _ls_os.path.join(mount_root, "My Drive"),
                _ls_os.path.join(mount_root, "Shareddrives"),
            )
            if _ls_os.path.isdir(p)
        ]
        skip_names = {"LS_exports", "checkpoints", "backups", ".git", "node_modules", "__pycache__"}
        deadline = _ls_time.monotonic() + float(timeout_sec)
        visited = set()
        queue = _ls_deque()

        for r in roots:
            r_real = _ls_os.path.realpath(r)
            if r_real in visited:
                continue
            visited.add(r_real)
            if _get_drive_id(r) == folder_id:
                print(f"✅ Resolved Drive URL -> {r}", flush=True)
                return r
            queue.append((r, 0))

        timed_out = False
        while queue:
            if _ls_time.monotonic() > deadline:
                timed_out = True
                break
            cur_dir, depth = queue.popleft()
            if depth >= max_depth:
                continue
            try:
                with _ls_os.scandir(cur_dir) as it:
                    for entry in it:
                        name = entry.name
                        if name.startswith(".") or name in skip_names:
                            continue
                        try:
                            if not entry.is_dir(follow_symlinks=True):
                                continue
                        except OSError:
                            continue
                        if _get_drive_id(entry.path) == folder_id:
                            print(f"✅ Resolved Drive URL -> {entry.path}", flush=True)
                            return entry.path
                        if depth + 1 < max_depth:
                            real_p = _ls_os.path.realpath(entry.path)
                            if real_p not in visited:
                                visited.add(real_p)
                                queue.append((entry.path, depth + 1))
            except OSError:
                continue

        reason = (
            f"Search timed out after {int(timeout_sec)}s across a large Drive."
            if timed_out
            else "That folder was not found under MyDrive or Shareddrives."
        )
        raise FileNotFoundError(
            f"Could not locate Google Drive folder ID '{folder_id}' in '{mount_root}'. {reason} "
            "If it is a 'Shared with me' folder, right-click it in Google Drive -> 'Organize -> Add shortcut to Drive', "
            "or enter its path directly (e.g. 'MyDrive/LexiScape/MyProject')."
        )

    # 2. Full mounted path pasted from Colab sidebar (e.g. /content/drive/MyDrive/...)
    norm_root = mount_root.rstrip("/")
    if s == norm_root or s.startswith(norm_root + "/"):
        return s

    # 3. Relative Drive path (e.g. MyDrive/LexiScape/MyProject or LexiScape/MyProject)
    rel = s.lstrip("/")
    if not (rel.startswith("MyDrive") or rel.startswith("My Drive") or rel.startswith("Shareddrives")):
        rel = "MyDrive/" + rel
    return _ls_os.path.join(mount_root, rel)


def _lexiscape_has_project_folder():
    if 1 in lexiscape_completed_steps:
        return True
    exp_dir = globals().get("lexiscape_exports_dir") or ""
    return bool(exp_dir and _ls_os.path.isdir(exp_dir))


def _lexiscape_has_saved_corpus():
    if 2 in lexiscape_completed_steps:
        return True
    if "parsed_corpus_df" in globals() and isinstance(globals()["parsed_corpus_df"], _ls_pd.DataFrame) and not globals()["parsed_corpus_df"].empty:
        return True
    return _lexiscape_find_ckpt("parsed_corpus_output.csv") is not None


def _lexiscape_has_step3_extracted():
    if 3 in lexiscape_completed_steps:
        return True
    if "active_df" in globals() and isinstance(globals()["active_df"], _ls_pd.DataFrame) and not globals()["active_df"].empty:
        return True
    proj = globals().get("lexiscape_project_name", "")
    exp_dir = globals().get("lexiscape_exports_dir") or ""
    if exp_dir and (_ls_os.path.exists(_ls_os.path.join(exp_dir, "01_Lexical_Curation.csv")) or _ls_os.path.exists(_ls_os.path.join(exp_dir, f"LexiScape_{proj}.xlsx"))):
        return True
    return _lexiscape_find_ckpt("extracted_terms_output.tsv") is not None


def _lexiscape_has_step4_clusters():
    if 4 in lexiscape_completed_steps:
        return True
    if "clusters_df" in globals() and isinstance(globals()["clusters_df"], _ls_pd.DataFrame) and not globals()["clusters_df"].empty:
        return True
    exp_dir = globals().get("lexiscape_exports_dir") or ""
    if exp_dir and _ls_os.path.exists(_ls_os.path.join(exp_dir, "02_Semantic_Clusters.csv")):
        return True
    return _lexiscape_find_ckpt("semantic_clusters_checkpoint.tsv") is not None


def _lexiscape_has_step5_indexed():
    if 5 in lexiscape_completed_steps:
        return True
    if (
        "current_occ_df" in globals()
        and isinstance(globals()["current_occ_df"], _ls_pd.DataFrame)
        and "current_terms_df" in globals()
        and isinstance(globals()["current_terms_df"], _ls_pd.DataFrame)
        and not globals()["current_terms_df"].empty
    ):
        return True
    return (_lexiscape_find_ckpt("indexed_corpus_output.csv") is not None) and (
        _lexiscape_find_ckpt("curated_terms_final.tsv") is not None
    )


def lexiscape_require_step_ready(step_num):
    """
    Prevents loading a subsequent user panel unless all required steps above it have
    been executed (or resumed from LS_exports/ in Step 1) and curation choices are saved.
    """
    global _lexiscape_step4_curated_df
    step_num = int(step_num)
    if step_num <= 1:
        return True

    if not _lexiscape_has_project_folder():
        lexiscape_status_box(
            f"⛔ Cannot Load Step {step_num} Panel — Step 1 Not Completed Yet",
            "No project folder has been connected in this session yet.",
            next_step="Run <b>Step 1 — Select Project Folder &amp; Resume Session</b> first, then re-run this cell.",
            tone="error",
        )
        return False

    if step_num == 2:
        return True

    if not _lexiscape_has_saved_corpus():
        lexiscape_status_box(
            f"⛔ Cannot Load Step {step_num} Panel — Step 2 Not Completed Yet",
            "No loaded corpus was found in this project folder.",
            next_step="Run <b>Step 2 — Load Corpus &amp; Attach Metadata</b> and load your corpus first, then re-run this cell.",
            tone="error",
        )
        return False

    if step_num == 3:
        return True

    if not _lexiscape_has_step3_extracted():
        lexiscape_status_box(
            f"⛔ Cannot Load Step {step_num} Panel — Step 3 Not Completed Yet",
            "Candidate terms have not been extracted and exported yet.",
            next_step="Run <b>Step 3 — Extract &amp; Curate Terms</b>, curate <code>01_Lexical_Curation</code>, and save your choices before loading this panel.",
            tone="error",
        )
        return False

    proj = globals().get("lexiscape_project_name", "LexiScape_Session")
    curation_where = (
        f"your <code>LS_exports/</code> spreadsheet (<code>LexiScape_{proj}.xlsx</code> or <code>01_Lexical_Curation.csv</code>)"
        if LEXISCAPE_RUNTIME == "jupyter"
        else f"your <code>LS_exports/</code> spreadsheet (<code>LexiScape_{proj}.xlsx</code> — double-click in Google Drive to edit in Google Sheets — or <code>01_Lexical_Curation.csv</code>)"
    )

    if step_num == 4:
        df_cur = load_lexical_curation(project_name=proj)
        if df_cur is None or df_cur.empty:
            lexiscape_status_box(
                "⛔ Cannot Load Step 4 Panel — Lexical Curation Choices Not Saved Yet",
                f"Before clustering, you must review {curation_where}, mark the terms you want to keep with <code>y</code> in the <b>Keep? (y)</b> column, and <b>save the file</b>.",
                next_step="Save your selections in <code>01_Lexical_Curation</code>, then re-run this Step 4 cell.",
                tone="warning",
            )
            return False
        _lexiscape_step4_curated_df = df_cur
        return True

    if step_num == 5:
        if not _lexiscape_has_step4_clusters():
            lexiscape_status_box(
                "⛔ Cannot Load Step 5 Panel — Step 4 Not Completed Yet",
                "3-tier semantic clusters have not been computed and exported yet.",
                next_step="Run <b>Step 4 — Cluster Terms Semantically</b> (click <b>▶ Run 3-Tier Clustering &amp; Export</b>), review/save any optional canonical merges in <code>02_Semantic_Clusters</code>, and then re-run this cell.",
                tone="error",
            )
            return False
        return True

    if step_num == 6:
        if not _lexiscape_has_step5_indexed():
            lexiscape_status_box(
                "⛔ Cannot Load Step 6 Panel — Step 5 Not Completed Yet",
                "Your curated terms have not been indexed across the corpus yet.",
                next_step="Run <b>Step 5 — Index Curated Terms</b> and click <b>▶ Run Step 5: Index Corpus</b> first, then re-run this cell.",
                tone="error",
            )
            return False
        return True

    return True
'''.strip()


def _banner(title: str) -> str:
    bar = "#" + "=" * 78
    return f"{bar}\n# {title}\n{bar}"


def _build_colab_step1_folder_cell() -> str:
    """Colab Step 1: connects a Google Drive folder (path or URL) or temporary /content and scans LS_exports/ for resumable work."""
    return "\n".join(
        [
            "# @title RUN THIS CELL TO SELECT YOUR PROJECT FOLDER & CHECK RESUME STATUS (click 'Show code' to view code)",
            "# @markdown **Privacy & Minimal Permissions:** LexiScape never requests Google Cloud or Google Sheets API access. When `use_drive_folder` is checked, only Colab's built-in Google Drive mount is used, and LexiScape strictly reads from your chosen project folder and writes only inside `<project_folder>/LS_exports/`. Uncheck `use_drive_folder` to run with **zero** Google Drive permissions using temporary `/content/LS_exports/` storage. *(Note: Colab's Drive mount cannot restrict access to one folder; for strict Drive isolation, share only your project folder with a secondary Google account.)*",
            "use_drive_folder = True # @param {type:\"boolean\"}",
            'drive_folder_path = "MyDrive/LexiScape/MyProject" # @param {type:"string"}',
            "# @markdown *Accepts a Drive path (e.g. `MyDrive/LexiScape/MyProject`), a full `/content/drive/...` path, or a pasted Google Drive folder URL (e.g. `https://drive.google.com/drive/folders/...`).*",
            "",
            *_step0_missing_guard_lines(),
            "else:",
            "    import os as _ls_drv_os",
            "    try:",
            "        if use_drive_folder:",
            "            from google.colab import drive as _colab_drive",
            '            _colab_drive.mount("/content/drive")',
            '            _target_folder = lexiscape_resolve_drive_folder_input(drive_folder_path, mount_root="/content/drive")',
            "        else:",
            '            _target_folder = "/content" if _ls_drv_os.path.isdir("/content") else _ls_drv_os.getcwd()',
            "        lexiscape_select_project_folder(_target_folder)",
            "        lexiscape_mark_step_done(1)",
            "        lexiscape_scan_workspace(display_report=True)",
            "    except Exception as _drv_err:",
            "        lexiscape_status_box(",
            '            "⚠️ Could Not Connect Project Folder",',
            '            f"Error: <code>{_drv_err}</code><br>Your Step 0 functions are still loaded—fix the path/URL or retry mounting by re-running <b>only this Step 1 cell</b>.",',
            '            tone="warning",',
            "        )",
        ]
    )


def _build_step0_engine_cell(target: str, version: str) -> str:
    """Assembles the single consolidated Step 0 cell with clear per-step comment banners."""
    is_colab = target == "colab"

    parts: list[str] = []
    if is_colab:
        parts.extend(
            [
                _step_header_line(target, step_num=0),
                "",
                _banner("SECTION 0 — ENVIRONMENT SETUP, WORKSPACE (LS_exports/) & UI HELPERS"),
                f'LEXISCAPE_RUNTIME = "{target}"',
                f'LEXISCAPE_VERSION = "{version}"',
                "",
                'print("⏳ Installing LexiScape dependencies (this runs once per Colab session)...")',
                "!pip install -q openpyxl sentence-transformers umap-learn bertopic scikit-learn",
                "!npm install --no-save --silent graphology graphology-layout-forceatlas2",
                'print("✅ Dependencies installed!\\n")',
            ]
        )
    else:
        parts.extend(
            [
                _step_header_line(target, step_num=0),
                _banner("SECTION 0 — ENVIRONMENT SETUP, WORKSPACE (LS_exports/) & UI HELPERS"),
                f'LEXISCAPE_RUNTIME = "{target}"',
                f'LEXISCAPE_VERSION = "{version}"',
                "",
                "import os as _os",
                'if _os.path.basename(_os.getcwd()) == "dist" and _os.path.isdir(_os.path.join("..", "data")):',
                '    _os.chdir("..")',
                '    print(f"📁 Working directory set to workspace root: {_os.getcwd()}")',
                "",
                "def _lexiscape_ensure_local_dependencies():",
                '    """Installs only missing Python packages (into the active kernel) and Graphology FA2 (via npm)."""',
                "    import importlib as _ls_importlib",
                "    import importlib.util as _ls_importlib_util",
                "    import shutil as _ls_shutil",
                "    import subprocess as _ls_subprocess",
                "    import sys as _ls_sys",
                "",
                "    required_py = [",
                '        ("numpy", "numpy"),',
                '        ("pandas", "pandas"),',
                '        ("scipy", "scipy"),',
                '        ("networkx", "networkx"),',
                '        ("tqdm", "tqdm"),',
                '        ("openpyxl", "openpyxl"),',
                '        ("ipywidgets", "ipywidgets"),',
                '        ("spacy", "spacy"),',
                '        ("sklearn", "scikit-learn"),',
                '        ("umap", "umap-learn"),',
                '        ("sentence_transformers", "sentence-transformers"),',
                '        ("bertopic", "bertopic"),',
                "    ]",
                "    missing_py = [pip_name for mod_name, pip_name in required_py if _ls_importlib_util.find_spec(mod_name) is None]",
                "    if missing_py:",
                '        print(f"⏳ Installing missing Python package(s) into active environment: {missing_py} ...", flush=True)',
                '        _ls_subprocess.check_call([_ls_sys.executable, "-m", "pip", "install", "-q", *missing_py])',
                "        _ls_importlib.invalidate_caches()",
                '        print("✅ Missing Python packages installed!", flush=True)',
                '        if "ipywidgets" in missing_py:',
                '            print("ℹ️ Note: ipywidgets was just installed. If interactive panels do not appear, reload the JupyterLab browser tab once.", flush=True)',
                "",
                "    # Check for Graphology ForceAtlas2 Node.js packages (used in Step 6 spatialization)",
                "    nm_candidates = []",
                "    cur_d = _os.path.abspath(_os.getcwd())",
                "    for _ in range(4):",
                '        nm_candidates.append(_os.path.join(cur_d, "node_modules"))',
                "        parent_d = _os.path.dirname(cur_d)",
                "        if parent_d == cur_d:",
                "            break",
                "        cur_d = parent_d",
                '    nm_candidates.append(_os.path.join(_os.path.expanduser("~"), ".lexiscape", "node_modules"))',
                '    for extra_nm in _os.environ.get("NODE_PATH", "").split(_os.pathsep):',
                "        if extra_nm:",
                "            nm_candidates.append(extra_nm)",
                "",
                "    has_graphology = any(",
                '        _os.path.isdir(_os.path.join(nm, "graphology"))',
                '        and _os.path.isdir(_os.path.join(nm, "graphology-layout-forceatlas2"))',
                "        for nm in nm_candidates",
                "    )",
                "    if not has_graphology:",
                '        if _ls_shutil.which("npm"):',
                '            ls_node_home = _os.path.join(_os.path.expanduser("~"), ".lexiscape")',
                "            _os.makedirs(ls_node_home, exist_ok=True)",
                '            print("⏳ Installing missing Node.js ForceAtlas2 packages (graphology, graphology-layout-forceatlas2)...", flush=True)',
                "            try:",
                "                _ls_subprocess.check_call(",
                '                    ["npm", "install", "--prefix", ls_node_home, "--no-save", "--silent", "graphology", "graphology-layout-forceatlas2"]',
                "                )",
                '                print(f"✅ Graphology ForceAtlas2 installed in {ls_node_home}/node_modules!", flush=True)',
                "            except Exception as _npm_err:",
                '                print(f"⚠️ Could not auto-install Graphology ForceAtlas2 ({_npm_err}). Step 6 will fall back to NetworkX spring layout.", flush=True)',
                "        else:",
                '            print("ℹ️ Node.js/npm not detected on PATH — Step 6 will use NetworkX spring layout fallback unless Node.js is installed.", flush=True)',
                "    elif not missing_py:",
                '        print("✅ All required Python and Node.js packages are already installed.", flush=True)',
                "",
                "_lexiscape_ensure_local_dependencies()",
            ]
        )

    parts.extend(
        [
            "",
            _build_workspace_helpers_src(),
            "",
            _banner("STEP 1 FUNCTIONS — LOAD CORPUS (parsing.py)"),
            _read_src("parsing.py"),
            "",
            _banner("STEP 2 FUNCTIONS — ATTACH EXTERNAL METADATA (metadata.py)"),
            _read_src("metadata.py"),
            "",
            _banner("STEP 3 FUNCTIONS — TERMS EXTRACTION & CURATION (logic + backend + extraction)"),
            "# --- Shared Curation Logic ---",
            _read_src("curation/logic.py"),
            "",
            "# --- Curation Backend (Unified Excel .xlsx + ';'-CSV in LS_exports/) ---",
            _read_src("curation/local_backend.py"),
            "",
            "# --- Lexical Extraction Engine ---",
            _read_src("extraction.py"),
            "",
            _banner("STEP 4 FUNCTIONS — 3-TIER SEMANTIC CLUSTERING (clustering.py)"),
            _read_src("clustering.py"),
            "",
            _banner("STEP 5 FUNCTIONS — CORPUS TERMS INDEXING (indexing.py)"),
            _read_src("indexing.py"),
            "",
            _banner("STEP 6 FUNCTIONS — NETWORK BUILDING, FORCEATLAS2 LAYOUT & HTML VIEWER (network.py)"),
            _read_src("network.py"),
            "",
            _banner("STEP 0 INITIALIZATION — WORKSPACE ACTIVATION"),
        ]
    )

    if is_colab:
        parts.extend(
            [
                "lexiscape_mark_step_done(0)",
                "lexiscape_status_box(",
                '    "✅ Step 0 Complete — All LexiScape Engines Loaded (Steps 1–6)",',
                '    "Next, select your Google Drive project folder (or temporary Colab storage) in <b>Step 1</b>. "',
                '    "If previous checkpoints or curation tables already exist there, Step 1 will detect them automatically so you can resume right where you left off.",',
                '    next_step="Run <b>Step 1 — Select Project Folder &amp; Resume Session</b> below.",',
                ")",
            ]
        )
    else:
        parts.extend(
            [
                "lexiscape_mark_step_done(0)",
                "lexiscape_status_box(",
                '    "✅ Step 0 Complete — All LexiScape Engines Loaded (Steps 1–6)",',
                '    "Next, select your local project folder in <b>Step 1</b>. LexiScape will save all curation spreadsheets, "',
                '    "checkpoints, and network exports inside <code>&lt;project_folder&gt;/LS_exports/</code> and automatically detect any previous work to resume.",',
                '    next_step="Run the cell under <b>Step 1 — Select Project Folder &amp; Resume Session</b> below.",',
                ")",
            ]
        )

    return "\n".join(parts)


def build_notebook_dict(target: str = "colab", version: str = "1.2") -> dict:
    """Assembles the complete Step 0 -> Step 6 LexiScape notebook dictionary for colab or jupyter."""
    if target not in ("colab", "jupyter"):
        raise ValueError(f"Unsupported target '{target}'. Choose 'colab' or 'jupyter'.")

    is_colab = target == "colab"

    # Cell 00: Welcome & Documentation
    intro_template = _read_cell("00_intro.md")
    curation_details = (
        "Exports a color-coded multi-tab `.xlsx` workbook (`LexiScape_<Project>.xlsx`) plus `;`-delimited UTF-8-BOM CSV backups "
        "(`01_Lexical_Curation.csv`, `02_Semantic_Clusters.csv`) directly into `<project_folder>/LS_exports/` with **zero Google Cloud or Sheets API permissions**. "
        "Double-click `LexiScape_<Project>.xlsx` in Google Drive to open and edit it natively in Google Sheets (preserving frozen headers, filters, and pastel cluster colors); "
        "prior manual edits are automatically preserved with timestamped `.bak` backups on re-export."
        if is_colab
        else "Exports Excel-ready `;`-delimited UTF-8-BOM CSV files (`01_Lexical_Curation.csv`, `02_Semantic_Clusters.csv`) "
        "plus a color-coded multi-tab `.xlsx` workbook (`LexiScape_<Project>.xlsx`) directly into `<project_folder>/LS_exports/`, "
        "automatically preserving prior manual edits and saving timestamped `.bak` backups on re-export."
    )
    storage_summary = (
        "Connect a Google Drive project folder in **Step 1** to read data from Drive and save all checkpoints, curation spreadsheets, and exports persistently inside `<DriveFolder>/LS_exports/` (or uncheck `use_drive_folder` to work with **zero** Google Drive permissions in temporary `/content/LS_exports/`)."
        if is_colab
        else "All curation spreadsheets, checkpoints, and network exports are automatically saved inside `<project_folder>/LS_exports/`."
    )
    intro_md = (
        intro_template.replace("{version}", version)
        .replace("{runtime_title}", "Google Colab" if is_colab else "Local JupyterLab")
        .replace(
            "{curation_target}",
            "Excel (`.xlsx`, editable in Google Sheets) & `;`-CSV in `LS_exports/`"
            if is_colab
            else "Local `;`-CSV / Excel (`.xlsx`)",
        )
        .replace("{curation_details}", curation_details)
        .replace("{storage_summary}", storage_summary)
    )

    step0_engine = _build_step0_engine_cell(target=target, version=version)
    step1_folder_src = _read_cell("01_project_folder_ui.py")
    step2_corpus_meta = _read_cell("02_corpus_and_metadata_ui.py")
    step3_extract = _read_cell("04_extraction_ui.py")
    step4_cluster = _read_cell("06_clustering_ui.py")
    step5_index = _read_cell("08_indexing_ui.py")
    step6_network = _read_cell("10_network_ui.py")

    # Unified symmetric layout for BOTH Google Colab and Local JupyterLab:
    # - Step 0: Setup & Engine Loader
    # - Step 1: Select Project Folder & Resume Session (checks LS_exports/ for prior checkpoints!)
    # - Step 2: Load Corpus & Attach Metadata (Optional)
    # - Step 3: Extract & Curate Terms
    # - Step 4: Cluster Terms Semantically
    # - Step 5: Index Curated Terms
    # - Step 6: Build, Visualize & Export Network
    # - Step 7 (Colab only): Disconnect Google Drive & Revoke Access (Optional)
    colab_runtime_guide = (
        "\n\n---\n\n"
        "## 💻 Recommended Google Colab Runtime\n"
        "Before running **Step 0**, check your hardware accelerator via **Runtime → Change runtime type**:\n"
        "* **T4 GPU *(Recommended)*:** Best balance of speed and cost. Accelerates **Step 4 (Semantic Clustering)** with `intfloat/multilingual-e5-large-instruct` from several minutes down to a few seconds.\n"
        "* **L4 / A100 / G4 GPU:** Usually unnecessary—Step 4 encodes curated term lists (hundreds to a few thousand terms), so a **T4 GPU** is already very fast and uses far fewer compute units.\n"
        "* **Avoid TPUs (`v5e-1` / `v6e-1`):** `sentence-transformers` runs on CUDA GPUs, not TPUs, so selecting a TPU falls back to slow CPU execution.\n"
        "* **Standard CPU:** Works for the entire pipeline, though Step 4's first embedding pass takes a few minutes (embeddings are cached on disk afterward, so slider re-runs take `< 1s`).\n"
        "* **Tip to save GPU quota:** Because LexiScape saves resumable checkpoints in `LS_exports/`, you can run Steps 2–3 on **CPU**, switch to **T4 GPU** just for **Step 4**, and resume seamlessly."
        if is_colab
        else ""
    )

    runtime_tip = (
        f"{colab_runtime_guide}\n\n---\n"
        "> **How to use this notebook:** Run **Step 0** once to load all LexiScape functions, then run **Step 1** to point "
        "to your project folder. If previous checkpoints or curation tables already exist in `<project_folder>/LS_exports/`, "
        "Step 1 automatically detects them and unlocks every completed stage so you can resume right where you left off—even in a brand-new runtime."
    )

    step1_cell_code = (
        _build_colab_step1_folder_cell()
        if is_colab
        else _compile_form_panel_cell(
            step1_folder_src, "▶ Connect Project Folder & Check Status", step_num=1, target=target
        )
    )

    cells = [
        _make_markdown_cell(intro_md + runtime_tip, f"{target}_00_intro"),
        _make_markdown_cell("## ⚙️ Step 0 — Setup & Engine Loader", f"{target}_step0_header"),
        _make_code_cell(step0_engine, f"{target}_step0_setup", target, collapsed=True),
        _make_markdown_cell("## 📁 Step 1 — Select Project Folder & Resume Session", f"{target}_step1_header"),
        _make_code_cell(step1_cell_code, f"{target}_step1_project_folder", target, collapsed=True),
        _make_markdown_cell("## 📂 Step 2 — Load Corpus & Attach Metadata (Optional)", f"{target}_step2_header"),
        _make_code_cell(
            _wrap_widget_panel_cell(step2_corpus_meta, step_num=2, target=target),
            f"{target}_step2_corpus_metadata",
            target,
            collapsed=True,
        ),
        _make_markdown_cell("## 🔍 Step 3 — Extract & Curate Terms", f"{target}_step3_header"),
        _make_code_cell(
            _compile_form_panel_cell(step3_extract, "▶ Run Step 3: Extract Terms", step_num=3, target=target),
            f"{target}_step3_extract_terms",
            target,
            collapsed=True,
        ),
        _make_markdown_cell("## 🧩 Step 4 — Cluster Terms Semantically", f"{target}_step4_header"),
        _make_code_cell(
            _wrap_widget_panel_cell(step4_cluster, step_num=4, target=target),
            f"{target}_step4_cluster_terms",
            target,
            collapsed=True,
        ),
        _make_markdown_cell("## 📊 Step 5 — Index Curated Terms", f"{target}_step5_header"),
        _make_code_cell(
            _compile_form_panel_cell(step5_index, "▶ Run Step 5: Index Corpus", step_num=5, target=target),
            f"{target}_step5_index_terms",
            target,
            collapsed=True,
        ),
        _make_markdown_cell("## 🌐 Step 6 — Build, Visualize & Export Network", f"{target}_step6_header"),
        _make_code_cell(
            _wrap_widget_panel_cell(step6_network, step_num=6, target=target),
            f"{target}_step6_network",
            target,
            collapsed=True,
        ),
    ]

    if is_colab:
        step7_revoke = _read_cell("11_colab_revoke_ui.py")
        cells.extend(
            [
                _make_markdown_cell(
                    "## 🔒 Step 7 — Disconnect Google Drive & Revoke Access (Optional)",
                    f"{target}_step7_header",
                ),
                _make_code_cell(
                    _wrap_widget_panel_cell(step7_revoke, step_num=7, target=target, require_prereq=False),
                    f"{target}_step7_revoke",
                    target,
                    collapsed=True,
                ),
            ]
        )

    metadata: dict = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }
    if is_colab:
        metadata["colab"] = {"provenance": []}

    return {
        "cells": cells,
        "metadata": metadata,
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build(target: str = "colab", version: str = "1.2", output_path: str | Path | None = None) -> Path:
    """Compiles and writes a self-contained .ipynb file to disk."""
    nb = build_notebook_dict(target=target, version=version)
    version_slug = version.replace(".", "_")

    if output_path is not None:
        out = Path(output_path)
    else:
        DIST_DIR.mkdir(parents=True, exist_ok=True)
        suffix = "" if target == "colab" else "_jupyter"
        out = DIST_DIR / f"LexiScape_{version_slug}{suffix}.ipynb"

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compile LexiScape modular source into self-contained Colab and/or JupyterLab .ipynb."
    )
    parser.add_argument(
        "--target",
        choices=["colab", "jupyter", "both"],
        default="both",
        help="Target notebook environment (default: both).",
    )
    parser.add_argument("--version", default="1.2", help="Version label (e.g. 1.2).")
    parser.add_argument("-o", "--output", default=None, help="Explicit output path (single target only).")
    args = parser.parse_args()

    targets = ["colab", "jupyter"] if args.target == "both" else [args.target]
    for tgt in targets:
        path = build(target=tgt, version=args.version, output_path=args.output if len(targets) == 1 else None)
        print(f"✅ Compiled {tgt:7s} notebook -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
