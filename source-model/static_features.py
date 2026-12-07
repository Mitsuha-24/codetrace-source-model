"""static_features.py: language-agnostic static code metrics (FR-20), regex-based."""
import re
from predictor import normalize, guess_lang

KEYWORDS = set("""and as assert async await break class continue def del elif else except finally for from
global if import in is lambda nonlocal not or pass raise return try while with yield None True False print self
abstract boolean byte case catch char const default do double enum extends final float goto implements
instanceof int interface long native new package private protected public short static super switch
synchronized this throw throws transient void volatile null String System out main args
auto bool delete include namespace operator signed sizeof struct template typedef typename union unsigned
using virtual std cout cin endl vector string""".split())

CONTROL = {"if", "for", "while", "switch", "return", "else", "catch", "do"}

FEATURES = ["n_lines", "avg_line_len", "blank_ratio", "comment_ratio", "inline_comment_ratio",
            "has_docstring", "avg_ident_len", "single_char_ident_ratio", "descriptive_ident_ratio",
            "n_functions", "max_nesting", "cyclomatic_approx", "cc_per_function",
            "python_main_guard", "has_type_hints"]

DESCRIPTIONS = {
    "n_lines": "Number of non-blank lines",
    "avg_line_len": "Average line length (characters)",
    "blank_ratio": "Share of blank lines",
    "comment_ratio": "Share of lines that are comments",
    "inline_comment_ratio": "Share of code lines with a trailing comment",
    "has_docstring": "Has docstring / doc-comment",
    "avg_ident_len": "Average identifier length",
    "single_char_ident_ratio": "Share of one-letter identifiers",
    "descriptive_ident_ratio": "Share of long descriptive identifiers (6+ chars)",
    "n_functions": "Number of functions/methods",
    "max_nesting": "Maximum nesting depth",
    "cyclomatic_approx": "Approx. cyclomatic complexity",
    "cc_per_function": "Complexity per function",
    "python_main_guard": "Has `if __name__ == '__main__'` guard",
    "has_type_hints": "Uses type hints (Python)",
}

def _nesting(lines, lang):
    if lang == "python":
        inds = [len(l) - len(l.lstrip(" ")) for l in lines if l.strip()]
        pos = [i for i in inds if i > 0]
        unit = min(pos) if pos else 4
        return max(inds, default=0) // max(unit, 1)
    depth = best = 0
    for ch in "".join(lines):
        if ch == "{":
            depth += 1; best = max(best, depth)
        elif ch == "}":
            depth = max(depth - 1, 0)
    return best

def _count_functions(lines, lang):
    n = 0
    for l in lines:
        s = l.strip()
        if lang == "python":
            n += s.startswith("def ")
        elif re.match(r"^[\w<>\[\],\s\*&:]+\s+\w+\s*\([^;{}]*\)\s*(const)?\s*(throws\s+[\w., ]+)?\s*\{?\s*$", s):
            if s.split("(")[0].split()[0] not in CONTROL:
                n += 1
    return n

def extract(code, lang=None):
    code = normalize(code)[:20000]
    lang = lang or guess_lang(code)
    lines = code.split("\n")
    nonblank = [l for l in lines if l.strip()]
    n = max(len(nonblank), 1)

    if lang == "python":
        is_comment = lambda s: s.lstrip().startswith("#")
        inline = re.compile(r"\S.*\s#\s?\S")
    else:
        is_comment = lambda s: s.lstrip().startswith(("//", "/*", "*"))
        inline = re.compile(r"\S.*\s//\s?\S")
    comment_lines = sum(is_comment(l) for l in nonblank)
    inline_c = sum(bool(inline.search(l)) and not is_comment(l) for l in nonblank)
    code_lines = max(n - comment_lines, 1)

    stripped = re.sub(r'"[^"\n]*"|\'[^\'\n]*\'', "", code)
    idents = {w for w in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stripped) if w not in KEYWORDS}
    ni = max(len(idents), 1)

    n_funcs = _count_functions(lines, lang)
    cyc = 1 + len(re.findall(r"\b(?:if|elif|for|while|case|catch|except)\b|&&|\|\||\band\b|\bor\b", stripped))

    return {
        "n_lines": float(n),
        "avg_line_len": sum(len(l) for l in nonblank) / n,
        "blank_ratio": (len(lines) - len(nonblank)) / max(len(lines), 1),
        "comment_ratio": comment_lines / n,
        "inline_comment_ratio": inline_c / code_lines,
        "has_docstring": float(bool(re.search(r'"""|\'\'\'|/\*\*', code))),
        "avg_ident_len": sum(map(len, idents)) / ni,
        "single_char_ident_ratio": sum(len(w) == 1 for w in idents) / ni,
        "descriptive_ident_ratio": sum(len(w) >= 6 for w in idents) / ni,
        "n_functions": float(n_funcs),
        "max_nesting": float(_nesting(lines, lang)),
        "cyclomatic_approx": float(cyc),
        "cc_per_function": cyc / max(n_funcs, 1),
        "python_main_guard": float(lang == "python" and bool(re.search(r"__name__\s*==\s*['\"]__main__['\"]", code))),
        "has_type_hints": float(lang == "python" and bool(re.search(r"def\s+\w+\([^)]*:\s*\w+|->", code))),
    }

def extract_vector(code, lang=None):
    f = extract(code, lang)
    return [f[k] for k in FEATURES]