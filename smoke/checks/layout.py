"""Layout and documentation: files, review headers, READMEs, imports, requirements, privacy."""
import ast
import os
import re
import stat
import sys

from harness import HAS_TK, IN_PAPER, ROOT, Skip, check

OWN = ("simulation", "tools", "figures", "tests", "smoke", "app")     # the code folders (all written for the release)
REVIEW = os.path.join(ROOT, "REVIEW.md")   # the authors' review checklist; left out of the published copy
SKIP_DIRS = {"__pycache__", "output", "results", "reports", "work", ".git"}
STDLIB = set(sys.stdlib_module_names)
REQUIRED = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "pymupdf": "PyMuPDF"}   # import: package

# A name in backticks that looks like a file (by its extension) or a folder (ending in /).
PATHLIKE = re.compile(r"`([A-Za-z0-9_.][A-Za-z0-9_./*-]*(?:\.(?:py|sh|csv|md|json|txt|tex|npz|pdf|png)|/))`")
# Parts of names that READMEs use for files the code writes, or that live outside the release: not checked.
GENERATED = ("output/", "results/", "reports/", "plots/", "fig4_Y10/", "e_Y1", "my.json", "FOLDER", "SETTINGS",
             "dead_cells.csv", "order_Y10", "size_1000", "a_Y1_N1000", "e_Y10_k10", "points.csv", "runs.csv",
             "design.csv", "reruns.csv", "summary.txt", "settings.json", "fresh.csv", "restarts.csv", "continued.csv",
             "sizes.npz", "traits.npz", "dynamics.npz", "tables.txt", "size_test.txt", "scale_sizes.txt",
             "fig4_dispersion.txt", "ed_fig",
             "fig1.pdf", "fig2.pdf", "fig3.pdf", "fig4.pdf", "size_test.pdf", "gui_test/", "Used/", "HPC/",
             "MCCP_Enzymes", "<", "*", "scripts/build")
# A command in a code block: optional VAR=value words, then python SCRIPT.py or SCRIPT.sh.
COMMAND = re.compile(r"^(?:[A-Z_]+=\S+\s+)*(?:python3?\s+(\S+\.py)|(\S+\.sh))", re.M)
# Places of files before the 2026-12-13 reorganization, and where they went.
STALE = [(r"python3? (experiments|path_dependence|collect|dead_cells|model|scoring)\.py",
          "script moved to simulation/"),
         (r"(?<![/\w])\./make_figures\.sh", "make_figures.sh moved to figures/"),
         (r"code_release/(model|scoring|experiments|path_dependence|collect|dead_cells)\.py", "moved to simulation/")]


def files(*exts, under=None):
    """The release's files ending in exts, under the given folders (default: all), outside SKIP_DIRS, sorted."""
    for top in (under or [ROOT]):
        top = os.path.join(ROOT, top) if not os.path.isabs(top) else top
        for d, dirs, names in os.walk(top):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
            for n in sorted(names):
                if n.endswith(exts):
                    yield os.path.join(d, n)


def rel(p):
    return os.path.relpath(p, ROOT)


def text(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def head(p, n):
    """The first n lines of file p."""
    return "\n".join(text(p).splitlines()[:n])


@check()
def python_compiles(ctx):
    """Every Python file of the release parses."""
    bad, n = [], 0
    for p in files(".py"):
        n += 1
        try:
            ast.parse(text(p), p)
        except SyntaxError as e:
            bad.append(f"{rel(p)}: {e}")
    ctx.expect(not bad, "; ".join(bad))
    return f"{n} files"


@check()
def review_headers(ctx):
    """Every non-empty .py and .sh file of simulation/, tools/, figures/, tests/, smoke/ and app/ has, in its first
    40 lines, the two header marks REVIEW.md names. Skipped where REVIEW.md is not present (the published copy, whose
    headers have no marks)."""
    if not os.path.exists(REVIEW):
        raise Skip("no REVIEW.md (it is only in the authors' copy)")
    named = re.search(r"just below its docstring, with `([^`]+)` and `([^`:]+:)", text(REVIEW))
    ctx.expect(named is not None, "REVIEW.md does not name the header marks")
    marks = named.groups()
    bad, n = [], 0
    for p in files(".py", ".sh", under=OWN):
        if not text(p).strip():
            continue
        n += 1
        top = head(p, 40)
        if not all(m in top for m in marks):
            bad.append(rel(p))
    ctx.expect(not bad, f"no {' and '.join(marks)} lines: " + ", ".join(bad))
    return f"{n} files"


def in_review_table(p, table, names):
    """Whether REVIEW.md's read-order table (its text, and the names in its backticks) lists file p or its folder."""
    r, base, folder = rel(p), os.path.basename(p), os.path.dirname(rel(p))
    return (r in names or base in table or f"{folder}/*.py" in names or f"`{folder}/`" in table
            or any(n.endswith("/" + base) for n in names))


@check()
def review_lists_every_file(ctx):
    """REVIEW.md's read-order table names every non-empty .py and .sh file of simulation/, tools/, figures/,
    tests/, smoke/ and app/ (or its folder). Skipped where REVIEW.md is not present (the published copy)."""
    if not os.path.exists(REVIEW):
        raise Skip("no REVIEW.md (it is only in the authors' copy)")
    review = text(REVIEW)
    table = "\n".join(line for line in review.splitlines() if line.startswith("| [ ]") or line.startswith("| [x]"))
    names = set(re.findall(r"`([^`]+)`", table))
    missing = [rel(p) for p in files(".py", ".sh", under=OWN)
               if text(p).strip() and not in_review_table(p, table, names)]
    ctx.expect(not missing, "not in REVIEW.md's read-order table: " + ", ".join(missing))


@check()
def every_folder_has_a_readme(ctx):
    """Each top-level folder has a README.md, and the top README's folder tree lists every folder."""
    tops = sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)) and not d.startswith(".")
                  and d not in SKIP_DIRS)
    no_readme = [d for d in tops if not os.path.exists(os.path.join(ROOT, d, "README.md"))]
    ctx.expect(not no_readme, "no README.md in: " + ", ".join(no_readme))
    top = text(os.path.join(ROOT, "README.md"))
    unlisted = [d for d in tops if f"{d}/" not in top]
    ctx.expect(not unlisted, "the top README does not list: " + ", ".join(unlisted))
    return ", ".join(tops)


def every_name():
    """The name of every file and folder in the release (a README may name a file by itself, e.g. `core.py`)."""
    names = set()
    for _, dirs, files_here in os.walk(ROOT):
        names.update(dirs + files_here)
    return names


@check()
def readme_paths_exist(ctx):
    """Every file or folder a README or REVIEW.md names in backticks exists: from the README's folder, the release,
    the paper repository, or anywhere in the release by name (names of generated files are not checked). REVIEW.md
    also names files of the paper repository, so it is checked only inside it."""
    bad, n = [], 0
    every = every_name()
    for readme in files(".md"):
        if os.path.basename(readme) != "README.md" and not (IN_PAPER and readme == os.path.join(ROOT, "REVIEW.md")):
            continue
        here = os.path.dirname(readme)
        for name in PATHLIKE.findall(text(readme)):
            if any(g in name for g in GENERATED):
                continue
            n += 1
            candidates = [os.path.join(here, name), os.path.join(ROOT, name), os.path.join(os.path.dirname(ROOT), name)]
            exists = any(os.path.exists(c.rstrip("*")) for c in candidates)
            if not exists and os.path.basename(name.rstrip("/")) not in every:
                bad.append(f"{rel(readme)}: {name}")
    ctx.expect(not bad, "names that do not exist: " + "; ".join(sorted(set(bad))))
    return f"{n} names"


@check()
def readme_commands_point_at_scripts(ctx):
    """Every python or shell command in a Markdown file's code blocks runs a script that exists (from the release
    folder)."""
    bad, n = [], 0
    for readme in files(".md"):
        blocks = re.findall(r"```(?:bash)?\n(.*?)```", text(readme), re.S)
        for block in blocks:
            for py, sh in COMMAND.findall(block):
                script = py or sh
                if script.startswith("-") or "<" in script:
                    continue
                n += 1
                if not os.path.exists(os.path.join(ROOT, script)):
                    bad.append(f"{rel(readme)}: {script}")
    ctx.expect(not bad, "commands naming missing scripts: " + "; ".join(bad))
    return f"{n} commands"


@check()
def no_stale_paths(ctx):
    """No .py, .sh or .md file (outside REVIEW.md and smoke/) still names a file at its place before the 2026-12-13
    reorganization."""
    bad = []
    for p in files(".py", ".sh", ".md"):
        if rel(p) == "REVIEW.md" or rel(p).startswith("smoke"):
            continue
        for i, line in enumerate(text(p).splitlines(), 1):
            for pattern, why in STALE:
                if re.search(pattern, line):
                    bad.append(f"{rel(p)}:{i} ({why}): {line.strip()[:90]}")
    ctx.expect(not bad, "; ".join(bad[:10]))


def imports_of(p):
    """The top-level names of the modules Python file p imports (absolute imports only)."""
    out = set()
    for node in ast.walk(ast.parse(text(p), p)):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split(".")[0])
    return out


@check()
def requirements_cover_imports(ctx):
    """Every third-party package the release imports is in requirements.txt."""
    local = {os.path.splitext(os.path.basename(p))[0] for p in files(".py")}     # the release's own modules
    req = text(os.path.join(ROOT, "requirements.txt")).lower()
    missing = {}
    for p in files(".py"):
        for m in imports_of(p) - STDLIB - local:
            name = REQUIRED.get(m, m)
            if name.lower() not in req:
                missing.setdefault(name, rel(p))
    ctx.expect(not missing, "imported but not in requirements.txt: "
               + ", ".join(f"{k} ({v})" for k, v in sorted(missing.items())))


@check()
def no_network_or_shell_tricks(ctx):
    """No code line of simulation/, tools/, figures/, tests/ or app/ uses urllib, requests, http.client, sockets,
    ftplib, smtplib, os.system or shell=True."""
    bad = []
    pattern = re.compile(r"\b(urllib|requests|http\.client|socket\.|ftplib|smtplib|os\.system\(|shell=True)")
    for p in files(".py", under=OWN):
        if rel(p).startswith("smoke"):
            continue
        for i, line in enumerate(text(p).splitlines(), 1):
            if pattern.search(line) and not line.strip().startswith("#"):
                bad.append(f"{rel(p)}:{i}: {line.strip()[:80]}")
    ctx.expect(not bad, "; ".join(bad))


@check()
def no_personal_paths(ctx):
    """No .py, .sh, .md, .json, .csv, .tex or .txt file of the release (outside smoke/, which names the patterns)
    contains a path of the author's computer (/Users/..., /home/..., C:\\Users\\...)."""
    bad = []
    pattern = re.compile(r"(/Users/[A-Za-z]|/home/[a-z]|[A-Z]:\\\\Users\\\\)")
    for p in files(".py", ".sh", ".md", ".json", ".csv", ".tex", ".txt"):
        if rel(p).startswith("smoke"):
            continue
        for i, line in enumerate(text(p).splitlines(), 1):
            if pattern.search(line):
                bad.append(f"{rel(p)}:{i}")
                break
    ctx.expect(not bad, "personal paths in: " + ", ".join(bad[:10]))


@check()
def scripts_are_executable(ctx):
    """Every shell script (.sh) of the release is executable by its owner."""
    bad = [rel(p) for p in files(".sh") if not os.stat(p).st_mode & stat.S_IXUSR]
    ctx.expect(not bad, "not executable: " + ", ".join(bad))


@check()
def gitignore_covers_generated(ctx):
    """.gitignore keeps generated folders out of git: output/, results/, __pycache__/, smoke/reports/."""
    ignored = text(os.path.join(ROOT, ".gitignore")).split()
    want = ["output/", "results/", "__pycache__/", "smoke/reports/"]
    ctx.expect(all(w in ignored for w in want), f"missing from .gitignore: {[w for w in want if w not in ignored]}")


@check()
def no_large_or_stray_files(ctx):
    """No file over 5 MB outside data/, and no editor or OS leftovers (.orig, .rej, ~, .swp, .bak) in the release."""
    big, stray = [], []
    for d, dirs, names in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for n in names:
            p = os.path.join(d, n)
            if n.endswith((".orig", ".rej", "~", ".swp", ".bak")):
                stray.append(rel(p))
            if os.path.getsize(p) > 5e6 and not rel(p).startswith("data"):
                big.append(f"{rel(p)} ({os.path.getsize(p) / 1e6:.1f} MB)")
    ctx.expect(not big and not stray, f"large: {big}; stray: {stray}")


@check()
def release_modules_import(ctx):
    """Every module of simulation/, tools/ and app/ (where this Python has Tkinter) imports with the paths the
    scripts set."""
    folders = ("simulation", "tools", "app") if HAS_TK else ("simulation", "tools")
    code = ("import sys, os, importlib; sys.path[:0] = ['simulation', 'tools', 'app']; bad = []\n"
            f"for d in {folders!r}:\n"
            "    for f in sorted(os.listdir(d)):\n"
            "        if f.endswith('.py'):\n"
            "            try: importlib.import_module(f[:-3])\n"
            "            except BaseException as e: bad.append(f'{d}/{f}: {type(e).__name__}: {e}')\n"
            "print(len(bad)); print('\\n'.join(bad))")
    out = ctx.run(["python", "-c", code]).stdout.splitlines()
    ctx.expect(out and out[0] == "0", "modules that do not import: " + "; ".join(out[1:6]))
    return "" if HAS_TK else "app/ not checked: this Python has no Tkinter"
