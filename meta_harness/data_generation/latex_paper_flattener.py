"""Flatten a multi-file LaTeX paper and describe its document structure.

The public functions are :func:`flatten_latex_paper`,
:func:`compile_flattened_latex_to_pdf`, and
:func:`process_latex_paper_archives`.

Only LaTeX source pulled in with ``\\input``, ``\\include``, or ``\\subfile``
is inlined.  Binary figures, bibliography databases, document classes, and
style files remain external dependencies and are listed in the returned
metadata.  Consequently, "single file" here means a single paper source file,
not necessarily a completely self-contained compilation bundle.

By default, :func:`flatten_latex_paper` also applies conservative source-level
compatibility rewrites for Tectonic's XeTeX engine.  It removes forced pdfTeX
drivers, disables known pdfTeX-only optional packages, patches local template
files, guards simple pdfTeX-only integer assignments, and applies conservative
fallbacks for ``biber``, unavailable ``bbm``/``ifsym`` fonts, Unicode BibTeX
data, and figure conversion. Unusable figures are errors by default instead of
being silently replaced. It does not emulate PDF primitives whose semantics
cannot safely be reproduced under XeTeX.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import struct
import subprocess
import tarfile
import unicodedata
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Iterable


__version__ = "2026.09.18-figure-safety.1"
DEFAULT_MAX_WORKERS = 8
_UNUSABLE_FIGURE_POLICIES = frozenset({"error", "keep", "placeholder"})


class LatexFlattenError(RuntimeError):
    """Raised when the LaTeX project cannot be flattened safely."""


def process_latex_paper_archives(
    input_folder: str | Path,
    output_folder: str | Path,
    *,
    tectonic_executable: str | Path = "tectonic",
    compilation_timeout: float | None = 300,
    overwrite_existing: bool = False,
    convert_eps_figures: bool = True,
    unusable_figure_policy: str = "error",
    max_workers: int | None = None,
    verbose: bool = False,
) -> dict[str, tuple[bool, dict[str, Any] | None]]:
    """Extract, flatten, and compile ``.tar.gz`` papers in parallel.

    For an archive named ``paper_001.tar.gz``, the extracted project is placed
    in ``<output_folder>/paper_001``. Each worker handles one complete paper,
    so extraction, flattening, and Tectonic compilation can use multiple CPUs.
    A failure for one paper does not stop the remaining papers.

    Parameters
    ----------
    input_folder:
        Folder containing the paper ``.tar.gz`` files.  Only archives directly
        inside this folder are processed.
    output_folder:
        Parent folder for the extracted paper subfolders.
    tectonic_executable:
        Tectonic command or executable path passed to
        :func:`compile_flattened_latex_to_pdf`.
    compilation_timeout:
        Maximum Tectonic runtime per paper in seconds.  Use ``None`` for no
        timeout.
    overwrite_existing:
        If true, remove an existing destination subfolder before extracting the
        corresponding archive.  The default is false to avoid deleting files.
    convert_eps_figures:
        Convert EPS/PS figures to PDF while flattening when a supported local
        converter is available.  Enabled by default for Tectonic compatibility.
    unusable_figure_policy:
        What to do when a referenced figure is missing, corrupt, or cannot be
        converted for Tectonic. ``"error"`` (the default) stops that paper so
        a wrong PDF cannot be mistaken for a complete one. ``"keep"`` leaves
        the original reference and records a warning; Tectonic will normally
        fail later. ``"placeholder"`` substitutes a conspicuous crossed
        diagnostic image and records the fidelity loss in metadata.
    max_workers:
        Number of paper-processing worker processes. ``None`` automatically
        uses up to eight CPUs available to this process. Use ``1`` for the old
        sequential behavior, or pass a larger value on a high-memory server.
    verbose:
        If true, print per-paper progress/errors and Tectonic output. In
        parallel mode, output is captured in each worker and printed as one
        contiguous block when that paper finishes, avoiding interleaved logs.

    Returns
    -------
    dict
        Maps each archive filename to ``(True, metadata)`` when flattening and
        compilation succeed, or ``(False, None)`` otherwise.  Metadata is the
        dictionary returned by :func:`flatten_latex_paper`.

    Notes
    -----
    The returned dictionary retains sorted archive-name order even though
    workers finish out of order. Every paper uses a distinct output subfolder,
    so workers do not write to the same project files.

    Extraction accepts regular files and directories only.  Absolute paths,
    path traversal, symbolic links, hard links, devices, and other special tar
    members are rejected.
    """

    archive_folder = Path(input_folder).expanduser().resolve()
    destination_root = Path(output_folder).expanduser().resolve()

    if not archive_folder.is_dir():
        raise NotADirectoryError(
            f"Input archive folder does not exist: {archive_folder}"
        )

    destination_root.mkdir(parents=True, exist_ok=True)
    archives = sorted(
        (
            path
            for path in archive_folder.iterdir()
            if path.is_file() and path.name.lower().endswith(".tar.gz")
        ),
        key=lambda path: path.name.lower(),
    )

    if max_workers is not None and max_workers < 1:
        raise ValueError("max_workers must be at least 1 or None")
    unusable_figure_policy = _validate_unusable_figure_policy(
        unusable_figure_policy
    )
    if not archives:
        return {}

    available_cpus = _available_cpu_count()
    requested_workers = (
        min(DEFAULT_MAX_WORKERS, available_cpus)
        if max_workers is None
        else max_workers
    )
    worker_count = max(1, min(requested_workers, len(archives)))

    # Prepopulate in sorted order. Updating a dict value later does not change
    # insertion order, even though futures complete out of order.
    results: dict[str, tuple[bool, dict[str, Any] | None]] = {
        archive.name: (False, None) for archive in archives
    }

    worker_arguments = {
        "destination_root": destination_root,
        "tectonic_executable": str(tectonic_executable),
        "compilation_timeout": compilation_timeout,
        "overwrite_existing": overwrite_existing,
        "convert_eps_figures": convert_eps_figures,
        "unusable_figure_policy": unusable_figure_policy,
        "verbose": verbose,
    }

    if verbose:
        print(
            f"Processing {len(archives)} LaTeX archive(s) with "
            f"{worker_count} worker process(es)."
        )

    if worker_count == 1:
        for archive in archives:
            archive_name, result, captured_output = _process_latex_archive_worker(
                archive,
                **worker_arguments,
            )
            results[archive_name] = result
            if verbose and captured_output:
                print(
                    captured_output,
                    end="" if captured_output.endswith("\n") else "\n",
                )
        return results

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_to_archive = {
            executor.submit(
                _process_latex_archive_worker,
                archive,
                **worker_arguments,
            ): archive.name
            for archive in archives
        }
        for future in as_completed(future_to_archive):
            expected_name = future_to_archive[future]
            try:
                archive_name, result, captured_output = future.result()
            except Exception as exc:
                archive_name = expected_name
                result = (False, None)
                captured_output = (
                    f"Processing {archive_name} ...\n"
                    f"{archive_name}: worker process failed: {exc}\n"
                )
            results[archive_name] = result
            if verbose and captured_output:
                print(
                    captured_output,
                    end="" if captured_output.endswith("\n") else "\n",
                )

    return results


def _available_cpu_count() -> int:
    """Return CPUs available to this process, respecting Linux affinity."""

    try:
        affinity_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity_count = 0
    return max(1, affinity_count or os.cpu_count() or 1)


def _validate_unusable_figure_policy(policy: str) -> str:
    """Normalize and validate the fallback policy for unusable figures."""

    normalized = str(policy).strip().lower().replace("-", "_")
    if normalized == "visible_placeholder":
        normalized = "placeholder"
    if normalized not in _UNUSABLE_FIGURE_POLICIES:
        choices = ", ".join(sorted(_UNUSABLE_FIGURE_POLICIES))
        raise ValueError(
            f"unusable_figure_policy must be one of: {choices}; got {policy!r}"
        )
    return normalized


def _process_latex_archive_worker(
    archive: Path,
    *,
    destination_root: Path,
    tectonic_executable: str,
    compilation_timeout: float | None,
    overwrite_existing: bool,
    convert_eps_figures: bool,
    unusable_figure_policy: str,
    verbose: bool,
) -> tuple[str, tuple[bool, dict[str, Any] | None], str]:
    """Process one archive; designed to be pickled by ProcessPoolExecutor."""

    captured = io.StringIO()
    if verbose:
        with redirect_stdout(captured):
            result = _process_latex_archive(
                archive,
                destination_root=destination_root,
                tectonic_executable=tectonic_executable,
                compilation_timeout=compilation_timeout,
                overwrite_existing=overwrite_existing,
                convert_eps_figures=convert_eps_figures,
                unusable_figure_policy=unusable_figure_policy,
                verbose=True,
            )
    else:
        result = _process_latex_archive(
            archive,
            destination_root=destination_root,
            tectonic_executable=tectonic_executable,
            compilation_timeout=compilation_timeout,
            overwrite_existing=overwrite_existing,
            convert_eps_figures=convert_eps_figures,
            unusable_figure_policy=unusable_figure_policy,
            verbose=False,
        )
    return archive.name, result, captured.getvalue()


def _process_latex_archive(
    archive: Path,
    *,
    destination_root: Path,
    tectonic_executable: str,
    compilation_timeout: float | None,
    overwrite_existing: bool,
    convert_eps_figures: bool,
    unusable_figure_policy: str,
    verbose: bool,
) -> tuple[bool, dict[str, Any] | None]:
    """Extract, flatten, and compile one paper archive."""

    paper_name = archive.name[: -len(".tar.gz")]
    paper_folder = destination_root / paper_name
    if verbose:
        print(f"Processing {archive.name} ...")

    try:
        if not paper_name or paper_name in {".", ".."}:
            raise LatexFlattenError(
                f"Cannot derive a safe paper folder from {archive.name!r}"
            )
        if paper_folder.resolve() == destination_root:
            raise LatexFlattenError(
                f"Unsafe destination folder derived from {archive.name!r}"
            )
        if paper_folder.is_symlink():
            raise LatexFlattenError(
                f"Destination folder is a symbolic link: {paper_folder}"
            )

        if paper_folder.exists():
            if not overwrite_existing:
                raise FileExistsError(f"Destination already exists: {paper_folder}")
            if not paper_folder.is_dir():
                raise NotADirectoryError(
                    f"Destination exists and is not a folder: {paper_folder}"
                )
            shutil.rmtree(paper_folder)

        paper_folder.mkdir(parents=False, exist_ok=False)
        _extract_tar_gz_safely(archive, paper_folder)

        flattened_file, metadata = flatten_latex_paper(
            paper_folder,
            convert_eps_figures=convert_eps_figures,
            unusable_figure_policy=unusable_figure_policy,
        )
        compiled = compile_flattened_latex_to_pdf(
            flattened_file,
            tectonic_executable=tectonic_executable,
            timeout=compilation_timeout,
            verbose=verbose,
        )

        if compiled:
            compilation_warnings = _collect_compilation_fallback_warnings(
                flattened_file
            )
            metadata["compilation"] = {
                "successful": True,
                "pdf_file": str(flattened_file.with_suffix(".pdf")),
                "warnings": compilation_warnings,
            }
            for warning in compilation_warnings:
                if warning not in metadata["warnings"]:
                    metadata["warnings"].append(warning)

        if verbose:
            status = "successful" if compiled else "failed"
            print(f"{archive.name}: compilation {status}.")
        return (True, metadata) if compiled else (False, None)
    except Exception as exc:
        if verbose:
            print(f"{archive.name}: failed: {exc}")
        return False, None


def _collect_compilation_fallback_warnings(flattened_file: Path) -> list[str]:
    """Describe compile-only recoveries that intentionally reduce fidelity."""

    warnings: list[str] = []
    bbl_file = flattened_file.with_suffix(".bbl")
    try:
        bbl_prefix = bbl_file.read_text(encoding="utf-8", errors="replace")[:256]
    except OSError:
        bbl_prefix = ""
    if "Generated fallback: bibliography processing failed" in bbl_prefix:
        warnings.append(
            "The PDF was compiled with an empty fallback bibliography because "
            "BibTeX processing failed; citations may be unresolved."
        )

    for style_file in sorted(flattened_file.parent.glob("*.sty")):
        try:
            style_prefix = style_file.read_text(
                encoding="utf-8", errors="replace"
            )[:256]
        except OSError:
            continue
        if "compile-only Tectonic fallback" in style_prefix:
            warnings.append(
                f"Used compile-only fallback style {style_file.name!r}; the PDF "
                "does not preserve the official conference layout."
            )
    return warnings


def _extract_tar_gz_safely(archive: Path, destination: Path) -> None:
    destination = destination.resolve()

    with tarfile.open(archive, mode="r:gz") as tar:
        members = tar.getmembers()

        for member in members:
            member_path = (destination / member.name).resolve()
            if not _is_within(member_path, destination):
                raise LatexFlattenError(
                    f"Unsafe archive path in {archive.name}: {member.name!r}"
                )
            if not (member.isfile() or member.isdir()):
                raise LatexFlattenError(
                    f"Unsupported archive member in {archive.name}: "
                    f"{member.name!r}"
                )

        if hasattr(tarfile, "data_filter"):
            tar.extractall(path=destination, members=members, filter="data")
        else:
            # Python 3.10/3.11 do not expose extraction filters. The explicit
            # member validation above provides the equivalent safety boundary.
            tar.extractall(path=destination, members=members)


def compile_flattened_latex_to_pdf(
    flattened_file: str | Path,
    *,
    tectonic_executable: str | Path = "tectonic",
    timeout: float | None = 300,
    verbose: bool = False,
) -> bool:
    """Compile a flattened LaTeX file to PDF with Tectonic.

    The PDF is written next to the input file with the same stem.  The command
    runs from the input file's directory so relative paths to figures, local
    classes, style files, and bibliography files continue to work.

    Parameters
    ----------
    flattened_file:
        Path to the flattened ``.tex`` file.
    tectonic_executable:
        Tectonic command or executable path.  The default assumes ``tectonic``
        is available on ``PATH``.
    timeout:
        Maximum compilation time in seconds.  Use ``None`` for no timeout.
    verbose:
        If true, show Tectonic's output in the terminal.  Otherwise, capture it.

    Returns
    -------
    bool
        ``True`` only when Tectonic exits successfully and creates the expected
        valid PDF. BibTeX diagnostics do not turn an otherwise successful PDF
        build into ``False``. If bibliography generation prevents TeX from
        finishing, the function can retry with an empty bibliography; citations
        then remain unresolved. Missing inputs, a missing executable, a timeout,
        and unrecovered compilation errors return ``False``.
    """

    tex_file = Path(flattened_file).expanduser().resolve()
    if not tex_file.is_file() or tex_file.suffix.lower() != ".tex":
        return False

    command = [
        str(tectonic_executable),
        "-X",
        "compile",
        "--keep-intermediates",
        "--keep-logs",
        tex_file.name,
    ]
    if verbose:
        command.insert(-1, "--print")

    try:
        completed = subprocess.run(
            command,
            cwd=tex_file.parent,
            check=False,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except subprocess.TimeoutExpired:
        if verbose:
            print(f"Tectonic timed out after {timeout} seconds: {tex_file}")
        return False
    except (FileNotFoundError, OSError) as exc:
        if verbose:
            print(f"Could not run Tectonic for {tex_file}: {exc}")
        return False

    tectonic_output = completed.stdout or ""
    if verbose and tectonic_output:
        print(tectonic_output, end="" if tectonic_output.endswith("\n") else "\n")

    pdf_file = tex_file.with_suffix(".pdf")
    original_succeeded = (
        completed.returncode == 0
        and pdf_file.is_file()
        and _has_pdf_header(pdf_file)
    )

    # Tectonic can report BibTeX diagnostics even though the engine exited
    # normally and wrote a valid PDF.  Those diagnostics mean that references
    # may be incomplete; they do not mean that PDF compilation failed.
    if original_succeeded:
        return True

    generated_style_fallbacks = _install_missing_conference_style_fallbacks(
        tectonic_output,
        output_directory=tex_file.parent,
    )
    if generated_style_fallbacks:
        if verbose:
            print(
                "Retrying with compile-only fallback(s) for missing local "
                "conference style(s): "
                + ", ".join(path.name for path in generated_style_fallbacks)
            )
        try:
            completed = subprocess.run(
                command,
                cwd=tex_file.parent,
                check=False,
                timeout=timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            if verbose:
                print(f"Tectonic retry with style fallback failed: {exc}")
            return False
        tectonic_output = completed.stdout or ""
        if verbose and tectonic_output:
            print(
                tectonic_output,
                end="" if tectonic_output.endswith("\n") else "\n",
            )
        if (
            completed.returncode == 0
            and pdf_file.is_file()
            and _has_pdf_header(pdf_file)
        ):
            return True

    bibliography_problem = bool(
        re.search(
            r"panicked at crates/engine_bibtex|errors were issued by BibTeX|"
            r"\.bbl:\d+: LaTeX Error: Something.s wrong--perhaps a missing \\item",
            tectonic_output,
            flags=re.IGNORECASE | re.DOTALL,
        )
    )
    if bibliography_problem:
        recovered = _retry_with_external_bibtex(
            tex_file,
            tectonic_executable=tectonic_executable,
            timeout=timeout,
            verbose=verbose,
        )
        if recovered is not None:
            if recovered:
                return True
        # A missing external BibTeX binary should not make otherwise valid
        # LaTeX un-compilable.  As a last resort, bypass bibliography
        # generation and use an empty, syntactically valid bibliography.  This
        # deliberately leaves citations unresolved but still verifies the
        # flattened document and creates a PDF.
        return _retry_with_minimal_bibliography(
            tex_file,
            tectonic_executable=tectonic_executable,
            timeout=timeout,
            verbose=verbose,
        )

    return False


def _install_missing_conference_style_fallbacks(
    tectonic_output: str,
    *,
    output_directory: Path,
) -> list[Path]:
    """Create minimal compile-only fallbacks for missing ACL-family styles.

    These files are generated only after Tectonic explicitly reports a missing
    style.  They preserve content but not the official conference layout.
    """

    missing_names = {
        match.group("name")
        for match in re.finditer(
            r"File\s+[`'](?P<name>[^`'\n]+\.sty)['`]\s+not found",
            tectonic_output,
            flags=re.IGNORECASE,
        )
    }
    generated: list[Path] = []
    fallback_commands = (
        "\\providecommand{\\aclfinalcopy}{}\n"
        "\\providecommand{\\naaclfinalcopy}{}\n"
        "\\providecommand{\\emnlpfinalcopy}{}\n"
        "\\providecommand{\\eaclfinalcopy}{}\n"
        "\\providecommand{\\aaclfinalcopy}{}\n"
        "\\providecommand{\\colingfinalcopy}{}\n"
        "\\providecommand{\\aclpaperid}[1]{}\n"
        "\\providecommand{\\And}{\\and}\n"
        "\\providecommand{\\AND}{\\and}\n"
        "\\endinput\n"
    )
    for raw_name in sorted(missing_names, key=str.casefold):
        name = Path(raw_name).name
        if not _KNOWN_CONFERENCE_STYLE_RE.fullmatch(name):
            continue
        destination = output_directory / name
        if destination.exists():
            continue
        try:
            fallback_body = (
                "\\NeedsTeXFormat{LaTeX2e}\n"
                f"\\ProvidesPackage{{{destination.stem}}}"
                "[compile-only Tectonic fallback]\n"
                + fallback_commands
            )
            destination.write_text(fallback_body, encoding="utf-8", newline="")
        except OSError:
            continue
        generated.append(destination)
    return generated


def _retry_with_minimal_bibliography(
    tex_file: Path,
    *,
    tectonic_executable: str | Path,
    timeout: float | None,
    verbose: bool,
) -> bool:
    """Compile through TeX with a minimal bibliography when BibTeX is broken."""

    try:
        source_text = tex_file.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    if "biblatex" in _package_names_in_text(source_text):
        # BibLaTeX's .bbl format is not a thebibliography environment.
        return False
    if not re.search(
        r"\\(?:bibliography|bibliographystyle)(?![A-Za-z@])",
        _mask_non_code(source_text),
    ):
        return False

    bbl_file = tex_file.with_suffix(".bbl")
    try:
        bbl_file.write_text(
            "% Generated fallback: bibliography processing failed.\n"
            "\\begin{thebibliography}{1}\n"
            "\\end{thebibliography}\n",
            encoding="utf-8",
            newline="",
        )
    except OSError:
        return False

    retry_command = [
        str(tectonic_executable),
        "-X",
        "compile",
        "--keep-intermediates",
        "--keep-logs",
        "--pass",
        "tex",
        "--reruns",
        "2",
        tex_file.name,
    ]
    if verbose:
        print(
            "Retrying TeX with an empty bibliography; citations may remain "
            "unresolved."
        )
        retry_command.insert(-1, "--print")
    try:
        retried = subprocess.run(
            retry_command,
            cwd=tex_file.parent,
            check=False,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        if verbose:
            print(f"Tectonic bibliography fallback failed: {exc}")
        return False

    retry_output = retried.stdout or ""
    if verbose and retry_output:
        print(retry_output, end="" if retry_output.endswith("\n") else "\n")
    pdf_file = tex_file.with_suffix(".pdf")
    return (
        retried.returncode == 0
        and pdf_file.is_file()
        and _has_pdf_header(pdf_file)
    )


def _retry_with_external_bibtex(
    tex_file: Path,
    *,
    tectonic_executable: str | Path,
    timeout: float | None,
    verbose: bool,
) -> bool | None:
    """Retry a failed embedded-BibTeX stage with a system BibTeX binary.

    ``None`` means that a retry was not possible, allowing the caller to use
    the result of the original Tectonic invocation.
    """

    bibtex = shutil.which("bibtex")
    aux_file = tex_file.with_suffix(".aux")
    if bibtex is None:
        if verbose:
            print("Cannot retry bibliography externally: BibTeX executable not found.")
        return None

    if not aux_file.is_file():
        aux_command = [
            str(tectonic_executable),
            "-X",
            "compile",
            "--keep-intermediates",
            "--keep-logs",
            "--pass",
            "tex",
            tex_file.name,
        ]
        if verbose:
            aux_command.insert(-1, "--print")
        try:
            aux_run = subprocess.run(
                aux_command,
                cwd=tex_file.parent,
                check=False,
                timeout=timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            if verbose:
                print(f"Could not generate an AUX file for external BibTeX: {exc}")
            return False
        aux_output = aux_run.stdout or ""
        if verbose and aux_output:
            print(aux_output, end="" if aux_output.endswith("\n") else "\n")
        if not aux_file.is_file():
            if verbose:
                print("Cannot retry bibliography externally: AUX file not found.")
            return False

    try:
        bibliography = subprocess.run(
            [bibtex, tex_file.stem],
            cwd=tex_file.parent,
            check=False,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        if verbose:
            print(f"External BibTeX retry failed to start: {exc}")
        return False

    bibliography_output = bibliography.stdout or ""
    if verbose and bibliography_output:
        print(
            bibliography_output,
            end="" if bibliography_output.endswith("\n") else "\n",
        )
    bbl_file = tex_file.with_suffix(".bbl")
    if bibliography.returncode != 0 or not bbl_file.is_file():
        return False

    retry_command = [
        str(tectonic_executable),
        "-X",
        "compile",
        "--keep-intermediates",
        "--keep-logs",
        "--pass",
        "tex",
        "--reruns",
        "2",
        tex_file.name,
    ]
    if verbose:
        retry_command.insert(-1, "--print")
    try:
        retried = subprocess.run(
            retry_command,
            cwd=tex_file.parent,
            check=False,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        if verbose:
            print(f"Tectonic retry after external BibTeX failed: {exc}")
        return False

    retry_output = retried.stdout or ""
    if verbose and retry_output:
        print(retry_output, end="" if retry_output.endswith("\n") else "\n")
    return retried.returncode == 0 and tex_file.with_suffix(".pdf").is_file()


_INCLUDE_RE = re.compile(
    r"\\(?P<command>input|include|subfile)(?![A-Za-z@])"
    r"\s*(?:\{(?P<braced>[^{}]+)\}|(?P<plain>[^\s%{}]+))",
    re.DOTALL,
)

_SECTION_RE = re.compile(
    r"\\(?P<command>subparagraph|paragraph|subsubsection|subsection|section|chapter|part)"
    r"(?![A-Za-z@])\s*(?P<star>\*)?"
)

_SECTION_LEVELS = {
    "part": 0,
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
    "paragraph": 5,
    "subparagraph": 6,
}

_VERBATIM_ENVIRONMENTS = (
    "verbatim",
    "verbatim*",
    "Verbatim",
    "lstlisting",
    "minted",
    "comment",
)

_TECTONIC_DISABLED_PACKAGES = frozenset(
    {
        "axessibility",
        "breakurl",
        "ifsym",
        "inputenc",
    }
)

_TECTONIC_SUPPORT_FILE_SUFFIXES = frozenset({".sty", ".cls", ".def", ".cfg"})

_BREAKURL_COMPATIBILITY_SHIM = (
    r"\providecommand{\burl}[1]{\url{#1}}"
    r"\providecommand{\burlalt}[2]{\href{#1}{#2}}"
)

_BBM_COMPATIBILITY_SHIM = r"\providecommand{\mathbbm}[1]{\mathds{#1}}"

_IFSYM_COMPATIBILITY_SHIM = (
    r"\providecommand{\Letter}{\texttt{@}}"
    r"\providecommand{\Email}{\texttt{@}}"
    r"\providecommand{\Telephone}{\texttt{Tel.}}"
    r"\providecommand{\Mobilefone}{\texttt{Mobile}}"
    r"\providecommand{\FilledSmallCircle}{\ensuremath{\bullet}}"
    r"\providecommand{\Sun}{\ensuremath{\ast}}"
)

_TECTONIC_PACKAGE_REPLACEMENTS = {
    "bbm": "dsfont",
}

_PDFTEX_DRIVER_FILES = frozenset(
    {
        "hpdftex.def",
        "pdftex.def",
        "pgfsys-pdftex.def",
    }
)

_PDFTEX_ASSIGNMENT_PRIMITIVES = (
    "pdfcompresslevel",
    "pdfdecimaldigits",
    "pdfimageresolution",
    "pdfinclusioncopyfonts",
    "pdfminorversion",
    "pdfobjcompresslevel",
)

_PDFTEX_ENGINE_FORCING_PRIMITIVES = ("pdfoutput",)

_UNSAFE_PDFTEX_PRIMITIVES = (
    "pdfannot",
    "pdfcatalog",
    "pdfdest",
    "pdfendlink",
    "pdfglyphtounicode",
    "pdfinfo",
    "pdfliteral",
    "pdfmapfile",
    "pdfobj",
    "pdfoutline",
    "pdfrefobj",
    "pdfrefxform",
    "pdfsavepos",
    "pdfstartlink",
    "pdfxform",
)

_PACKAGE_COMMANDS = {
    "usepackage",
    "RequirePackage",
    "RequirePackageWithOptions",
}

_KNOWN_CONFERENCE_STYLE_RE = re.compile(
    r"^(?:acl|naacl|emnlp|eacl|aacl|coling)(?:[-_]?\d{2,4})?\.sty$",
    flags=re.IGNORECASE,
)


def flatten_latex_paper(
    folder_path: str | Path,
    *,
    output_path: str | Path | None = None,
    main_file: str | Path | None = None,
    add_source_markers: bool = True,
    tectonic_compatible: bool = True,
    tectonic_disabled_packages: Iterable[str] = _TECTONIC_DISABLED_PACKAGES,
    patch_local_support_files: bool = True,
    backup_patched_support_files: bool = True,
    convert_eps_figures: bool = True,
    unusable_figure_policy: str = "error",
    encoding: str = "utf-8",
) -> tuple[Path, dict[str, Any]]:
    """Flatten a LaTeX paper and return its output path and structure metadata.

    Parameters
    ----------
    folder_path:
        Root folder of the LaTeX project.
    output_path:
        Destination for the flattened source.  By default, the function writes
        ``<main-stem>_flattened.tex`` next to the detected main file.
    main_file:
        Optional path to the main ``.tex`` file, absolute or relative to
        ``folder_path``.  If omitted, the function scores ``.tex`` files using
        ``\\documentclass``, ``\\begin{document}``, filename, and directory
        depth, then selects the best candidate.
    add_source_markers:
        Add comment lines around each inlined file.  These are useful for
        tracing the flattened source and are included in all reported line
        numbers.
    tectonic_compatible:
        Apply conservative XeTeX/Tectonic compatibility rewrites after all
        source files have been inlined.  This also changes BibLaTeX's default
backend to BibTeX and replaces ``bbm`` with ``dsfont``.  Enabled by
default.  Set this to false to reproduce the source without
engine-related rewrites.
    tectonic_disabled_packages:
        Package names to remove from ``\\usepackage``/``\\RequirePackage``
        commands in Tectonic mode. The defaults are ``axessibility``,
        ``inputenc``, ``breakurl``, and ``ifsym``. These packages are either
        pdfTeX-only, unavailable as usable PDF fonts, or unnecessary under
        Tectonic's XeTeX engine. If a
        command loads several packages, only matching names are removed.
    patch_local_support_files:
        Also patch project-local ``.sty``, ``.cls``, ``.def``, and ``.cfg``
        files.  This is necessary when a conference template forces a pdfTeX
        driver internally.  Enabled by default.
    backup_patched_support_files:
        Before changing a local support file, save its original contents beside
        it using the suffix ``.tectonic-original``.  Existing backups are never
        overwritten.  Enabled by default.
    convert_eps_figures:
        Convert project-local EPS/PS figures to PDF when a supported converter
        (``epstopdf``, ``ps2pdf``, or Ghostscript) is available. Existing
        PDF/raster siblings are reused. Enabled by default because Tectonic
        cannot embed PostScript figures directly.
    unusable_figure_policy:
        Policy for a missing, corrupt, or unconvertible figure. ``"error"``
        (the default) raises :class:`LatexFlattenError`; ``"keep"`` preserves
        the original reference with a warning; ``"placeholder"`` writes a
        conspicuous diagnostic image. Placeholder mode is intentionally opt-in
        because it produces a reduced-fidelity paper.
    encoding:
        Text encoding of the LaTeX files.

    Returns
    -------
    (output_file, metadata):
        ``output_file`` is a :class:`pathlib.Path`.  ``metadata`` contains the
        title, abstract range, nested section tree, dependency references,
        source files, warnings, and total number of output lines.  All line
        numbers are 1-based and inclusive.

    Notes
    -----
    This is a static source flattener, not a TeX engine.  An include whose path
    is computed by a macro is left unchanged and reported in ``warnings``.
    Includes outside ``folder_path`` are also left unchanged.
    """

    project_root = Path(folder_path).expanduser().resolve()
    if not project_root.is_dir():
        raise NotADirectoryError(f"LaTeX project folder does not exist: {project_root}")
    unusable_figure_policy = _validate_unusable_figure_policy(
        unusable_figure_policy
    )

    chosen_main = _choose_main_file(
        project_root=project_root,
        main_file=main_file,
        encoding=encoding,
    )

    if output_path is None:
        destination = chosen_main.with_name(f"{chosen_main.stem}_flattened.tex")
    else:
        candidate = Path(output_path).expanduser()
        destination = (
            candidate.resolve()
            if candidate.is_absolute()
            else (project_root / candidate).resolve()
        )

    if destination == chosen_main:
        raise LatexFlattenError("output_path must not overwrite the main LaTeX file")

    state: dict[str, Any] = {
        "source_files": [],
        "source_files_seen": set(),
        "warnings": [],
        "unresolved_includes": [],
        "tex_working_directory": destination.parent,
    }

    flattened = _expand_file(
        source_file=chosen_main,
        project_root=project_root,
        encoding=encoding,
        active_stack=(),
        state=state,
        add_source_markers=add_source_markers,
        is_main=True,
    )

    if tectonic_compatible:
        effective_disabled_packages = {
            package.strip().lower()
            for package in tectonic_disabled_packages
            if package.strip()
        }
        caption_resolution = _resolve_caption_package_conflicts(
            flattened,
            project_root=project_root,
            preferred_encoding=encoding,
        )
        effective_disabled_packages.update(caption_resolution["disabled_packages"])

        if patch_local_support_files:
            support_compatibility = _patch_local_support_files_for_tectonic(
                project_root,
                disabled_packages=effective_disabled_packages,
                backup_originals=backup_patched_support_files,
                preferred_encoding=encoding,
                tex_working_directory=destination.parent,
            )
            state["warnings"].extend(support_compatibility["warnings"])
        else:
            support_compatibility = {
                "enabled": False,
                "likely_compatible": None,
                "patched_files": [],
                "remaining_pdftex_primitives": [],
                "warnings": [],
            }

        flattened, compatibility = _make_tectonic_compatible(
            flattened,
            disabled_packages=effective_disabled_packages,
        )
        if caption_resolution["shim"]:
            flattened = _insert_after_documentclass(
                flattened,
                caption_resolution["shim"],
            )
        compatibility["changes"].extend(caption_resolution["changes"])
        compatibility["caption_package_resolution"] = caption_resolution["metadata"]

        flattened, source_safety_changes = _sanitize_tectonic_source(
            flattened,
            rewrite_legacy_subfigure=caption_resolution[
                "rewrite_legacy_subfigure"
            ],
        )
        compatibility["changes"].extend(source_safety_changes)

        flattened, dependency_case_changes = _correct_local_dependency_case(
            flattened,
            project_root=project_root,
            source_directory=destination.parent,
        )
        compatibility["changes"].extend(dependency_case_changes)

        flattened, path_changes, path_warnings = _normalize_local_dependency_paths(
            flattened,
            project_root=project_root,
            source_directory=destination.parent,
            convert_eps_figures=convert_eps_figures,
            unusable_figure_policy=unusable_figure_policy,
        )
        compatibility["changes"].extend(path_changes)
        compatibility["warnings"].extend(path_warnings)
        compatibility["figure_handling"] = {
            "convert_eps_figures": convert_eps_figures,
            "unusable_figure_policy": unusable_figure_policy,
            "reduced_fidelity": any(
                change.get("type", "").startswith("replaced_")
                and "figure" in change.get("type", "")
                for change in path_changes
            ),
        }
        state["warnings"].extend(path_warnings)
        if path_warnings:
            compatibility["likely_compatible"] = False
        compatibility["local_support_files"] = support_compatibility
        if support_compatibility["likely_compatible"] is False:
            compatibility["likely_compatible"] = False
        compatibility["warnings"].extend(support_compatibility["warnings"])
        for warning in compatibility["warnings"]:
            if warning not in state["warnings"]:
                state["warnings"].append(warning)
    else:
        support_compatibility = {
            "enabled": False,
            "likely_compatible": None,
            "patched_files": [],
            "remaining_pdftex_primitives": [],
            "warnings": [],
        }
        compatibility = {
            "enabled": False,
            "likely_compatible": None,
            "changes": [],
            "remaining_pdftex_primitives": [],
            "local_support_files": support_compatibility,
            "warnings": [],
        }

    # Make line counting predictable, including for a source without a final LF.
    if flattened and not flattened.endswith("\n"):
        flattened += "\n"

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(flattened, encoding=encoding, newline="")

    metadata = _extract_structure(flattened)
    metadata.update(
        {
            "main_file": _relative_display(chosen_main, project_root),
            "output_file": str(destination),
            "source_files": state["source_files"],
            "dependencies": _extract_dependencies(flattened),
            "unresolved_includes": state["unresolved_includes"],
            "tectonic_compatibility": compatibility,
            "warnings": state["warnings"],
        }
    )
    return destination, metadata


def _make_tectonic_compatible(
    text: str,
    *,
    disabled_packages: Iterable[str] = _TECTONIC_DISABLED_PACKAGES,
) -> tuple[str, dict[str, Any]]:
    """Apply conservative source-level pdfTeX-to-XeTeX rewrites.

    All edits are calculated against one masked copy of the source, so commands
    in comments and verbatim-like environments are never changed.  The
    function deliberately does not define fake versions of ``\\pdfobj``,
    ``\\pdfliteral``, and similar primitives because doing so can silently
    create a corrupt or semantically incomplete PDF.
    """

    masked = _mask_non_code(text)
    disabled = {name.strip().lower() for name in disabled_packages if name.strip()}
    edits: list[dict[str, Any]] = []

    def add_edit(
        start: int,
        end: int,
        replacement: str,
        *,
        change_type: str,
        detail: str,
    ) -> None:
        if start >= end or replacement == text[start:end]:
            return
        if any(not (end <= edit["start"] or start >= edit["end"]) for edit in edits):
            return
        edits.append(
            {
                "start": start,
                "end": end,
                "replacement": replacement,
                "change": {
                    "type": change_type,
                    "original_line": _line_number(text, start),
                    "detail": detail,
                },
            }
        )

    # Remove disabled packages and the explicit `pdftex` option from package
    # and class-loading commands.  Removing a driver option lets LaTeX choose
    # the XeTeX driver automatically.
    command_re = re.compile(
        r"\\(?P<command>usepackage|RequirePackage|RequirePackageWithOptions|"
        r"documentclass|LoadClass)"
        r"(?![A-Za-z@])"
    )
    for match in command_re.finditer(masked):
        parsed = _parse_latex_command_groups(
            masked,
            match.end(),
            optional_group=True,
            required_groups=1,
        )
        if parsed is None:
            continue

        end, optional_span, required_spans = parsed
        package_span = required_spans[0]
        package_names = _split_top_level_commas(
            text[package_span[0] + 1 : package_span[1]]
        )
        package_names_lower = {name.strip().lower() for name in package_names}
        kept_packages: list[str] = []
        kept_package_names: set[str] = set()
        replaced_packages: list[tuple[str, str]] = []
        for name in package_names:
            normalized_name = name.strip().lower()
            if normalized_name in disabled:
                continue
            replacement_name = _TECTONIC_PACKAGE_REPLACEMENTS.get(normalized_name)
            if replacement_name is not None:
                if replacement_name.lower() not in kept_package_names:
                    kept_packages.append(replacement_name)
                    kept_package_names.add(replacement_name.lower())
                replaced_packages.append((name.strip(), replacement_name))
            else:
                if normalized_name not in kept_package_names:
                    kept_packages.append(name)
                    kept_package_names.add(normalized_name)
        removed_packages = [
            name for name in package_names if name.strip().lower() in disabled
        ]

        options: list[str] | None = None
        removed_pdftex_option = False
        changed_biblatex_backend = False
        layout_preserving_biblatex_replacement: str | None = None
        if optional_span is not None:
            original_options = _split_top_level_commas(
                text[optional_span[0] + 1 : optional_span[1]]
            )
            options = [
                option
                for option in original_options
                if option.strip().lower() != "pdftex"
            ]
            removed_pdftex_option = len(options) != len(original_options)

        command_name = match.group("command")
        if (
            command_name in _PACKAGE_COMMANDS
            and package_names_lower == {"biblatex"}
        ):
            original_command = text[match.start() : end]
            if optional_span is None:
                insert_at = package_span[0] - match.start()
                layout_preserving_biblatex_replacement = (
                    original_command[:insert_at]
                    + "[backend=bibtex]"
                    + original_command[insert_at:]
                )
                changed_biblatex_backend = True
            else:
                option_start = optional_span[0] + 1
                option_end = optional_span[1]
                masked_options = masked[option_start:option_end]
                backend_match = re.search(
                    r"backend\s*=\s*(?P<backend>[A-Za-z]+)",
                    masked_options,
                    flags=re.IGNORECASE,
                )
                if backend_match is None:
                    insert_at = option_start - match.start()
                    separator = "" if not masked_options.strip() else ","
                    layout_preserving_biblatex_replacement = (
                        original_command[:insert_at]
                        + "backend=bibtex"
                        + separator
                        + original_command[insert_at:]
                    )
                    changed_biblatex_backend = True
                elif backend_match.group("backend").lower() == "biber":
                    backend_start = (
                        option_start
                        + backend_match.start("backend")
                        - match.start()
                    )
                    backend_end = (
                        option_start
                        + backend_match.end("backend")
                        - match.start()
                    )
                    layout_preserving_biblatex_replacement = (
                        original_command[:backend_start]
                        + "bibtex"
                        + original_command[backend_end:]
                    )
                    changed_biblatex_backend = True

        if (
            not removed_packages
            and not removed_pdftex_option
            and not changed_biblatex_backend
            and not replaced_packages
        ):
            continue

        if (
            layout_preserving_biblatex_replacement is not None
            and not removed_packages
            and not removed_pdftex_option
            and not replaced_packages
        ):
            replacement = layout_preserving_biblatex_replacement
        elif kept_packages:
            replacement = f"\\{command_name}"
            if options:
                replacement += "[" + ",".join(options) + "]"
            replacement += "{" + ",".join(kept_packages) + "}"
        else:
            replacement = "\\relax{}"
        if any(name.strip().lower() == "breakurl" for name in removed_packages):
            replacement += _BREAKURL_COMPATIBILITY_SHIM
        if any(old.lower() == "bbm" for old, _ in replaced_packages):
            replacement += _BBM_COMPATIBILITY_SHIM
        if any(name.strip().lower() == "ifsym" for name in removed_packages):
            replacement += _IFSYM_COMPATIBILITY_SHIM

        details: list[str] = []
        if removed_pdftex_option:
            details.append(f"removed pdftex option from \\{command_name}")
        if removed_packages:
            details.append(
                "disabled package(s): "
                + ", ".join(name.strip() for name in removed_packages)
            )
        if changed_biblatex_backend:
            details.append("changed biblatex backend from biber to bibtex")
        if replaced_packages:
            details.append(
                "replaced package(s): "
                + ", ".join(f"{old} -> {new}" for old, new in replaced_packages)
            )
        add_edit(
            match.start(),
            end,
            replacement,
            change_type="package_or_class_options",
            detail="; ".join(details),
        )

    # Handle \PassOptionsToPackage{pdftex,...}{...} and its class equivalent.
    pass_options_re = re.compile(
        r"\\(?P<command>PassOptionsToPackage|PassOptionsToClass)(?![A-Za-z@])"
    )
    for match in pass_options_re.finditer(masked):
        parsed = _parse_latex_command_groups(
            masked,
            match.end(),
            optional_group=False,
            required_groups=2,
        )
        if parsed is None:
            continue
        end, _, required_spans = parsed
        option_span, target_span = required_spans
        original_options = _split_top_level_commas(
            text[option_span[0] + 1 : option_span[1]]
        )
        kept_options = [
            option
            for option in original_options
            if option.strip().lower() != "pdftex"
        ]
        if len(kept_options) == len(original_options):
            continue

        command_name = match.group("command")
        target = text[target_span[0] + 1 : target_span[1]]
        if kept_options:
            replacement = (
                f"\\{command_name}"
                "{" + ",".join(kept_options) + "}"
                "{" + target + "}"
            )
        else:
            replacement = "\\relax{}"
        add_edit(
            match.start(),
            end,
            replacement,
            change_type="forced_driver_option",
            detail=f"removed pdftex option passed to {target.strip()}",
        )

    # Remove direct inputs of pdfTeX-specific driver files.
    for match in _INCLUDE_RE.finditer(masked):
        raw_target = (match.group("braced") or match.group("plain") or "").strip()
        if Path(raw_target).name.lower() not in _PDFTEX_DRIVER_FILES:
            continue
        add_edit(
            match.start(),
            match.end(),
            "\\relax{}",
            change_type="forced_driver_file",
            detail=f"removed direct input of {raw_target}",
        )

    # Remove common explicit PGF/graphics/color driver definitions.
    driver_definition_re = re.compile(
        r"\\(?:def|gdef|edef|xdef)\s*"
        r"\\(?P<macro>pgfsysdriver|Gin@driver|color@driver)\s*"
        r"\{\s*(?P<driver>pgfsys-pdftex\.def|pdftex\.def)\s*\}"
    )
    for match in driver_definition_re.finditer(masked):
        add_edit(
            match.start(),
            match.end(),
            "\\relax{}",
            change_type="forced_driver_definition",
            detail=(
                f"removed \\{match.group('macro')}="
                f"{match.group('driver')}"
            ),
        )

    # `\pdfoutput=1` is commonly placed before \documentclass to force arXiv to
    # select pdfLaTeX.  Guarding it with \ifdefined is not sufficient under
    # Tectonic: legacy driver detection can still interpret the assignment as
    # pdfTeX mode and load hpdftex.def.  Remove both the original assignment and
    # the guarded form emitted by earlier versions of this module.
    engine_assignment_names = "|".join(
        re.escape(name) for name in _PDFTEX_ENGINE_FORCING_PRIMITIVES
    )
    guarded_engine_assignment_re = re.compile(
        rf"\\ifdefined\s*\\(?P<primitive>{engine_assignment_names})"
        rf"\s*\\(?P=primitive)\s*(?:=\s*)?[+-]?\d+\s*\\fi"
    )
    for match in guarded_engine_assignment_re.finditer(masked):
        add_edit(
            match.start(),
            match.end(),
            "\\relax{}",
            change_type="removed_pdftex_engine_assignment",
            detail=f"removed guarded {match.group('primitive')} assignment",
        )

    engine_assignment_re = re.compile(
        rf"\\(?P<primitive>{engine_assignment_names})(?![A-Za-z@])"
        r"\s*(?:=\s*)?(?P<value>[+-]?\d+)"
    )
    for match in engine_assignment_re.finditer(masked):
        add_edit(
            match.start(),
            match.end(),
            "\\relax{}",
            change_type="removed_pdftex_engine_assignment",
            detail=(
                f"removed \\{match.group('primitive')}="
                f"{match.group('value')}"
            ),
        )

    # PDF metadata set with pdfTeX's primitive syntax is nonessential and has
    # no direct XeTeX equivalent.  Remove the complete balanced command in both
    # flattened sources and local template files.
    for match in re.finditer(r"\\pdfinfo(?![A-Za-z@])", masked):
        argument = _read_command_argument(masked, match.end())
        if argument is None:
            continue
        _, content_end = argument
        add_edit(
            match.start(),
            content_end + 1,
            r"\relax{}",
            change_type="removed_pdftex_pdfinfo",
            detail="removed pdfTeX-only \\pdfinfo metadata command",
        )

    # Other simple integer assignments can safely be retained only when the
    # primitive exists.  This covers lines such as \pdfcompresslevel=0.
    assignment_names = "|".join(
        re.escape(name) for name in _PDFTEX_ASSIGNMENT_PRIMITIVES
    )
    assignment_re = re.compile(
        rf"\\(?P<primitive>{assignment_names})(?![A-Za-z@])"
        r"\s*(?:=\s*)?(?P<value>[+-]?\d+)"
    )
    for match in assignment_re.finditer(masked):
        primitive = match.group("primitive")
        guard_prefix = masked[max(0, match.start() - 256) : match.start()]
        if re.search(
            rf"\\ifdefined\s*\\{re.escape(primitive)}\s*$",
            guard_prefix,
        ):
            continue
        original = text[match.start() : match.end()]
        replacement = (
            f"\\ifdefined\\{primitive}"
            f"{original}"
            "\\fi"
        )
        add_edit(
            match.start(),
            match.end(),
            replacement,
            change_type="guarded_pdftex_assignment",
            detail=f"guarded {original.strip()} with \\ifdefined",
        )

    patched = text
    for edit in sorted(edits, key=lambda item: item["start"], reverse=True):
        patched = (
            patched[: edit["start"]]
            + edit["replacement"]
            + patched[edit["end"] :]
        )

    remaining = _find_remaining_pdftex_primitives(patched)
    warnings: list[str] = []
    if remaining:
        names = ", ".join(sorted({item["command"] for item in remaining}))
        warnings.append(
            "Tectonic compatibility is uncertain: unsafe pdfTeX primitive(s) "
            f"remain in the flattened source: {names}."
        )

    return patched, {
        "enabled": True,
        "likely_compatible": not remaining,
        "changes": [
            edit["change"] for edit in sorted(edits, key=lambda item: item["start"])
        ],
        "remaining_pdftex_primitives": remaining,
        "warnings": warnings,
    }


def _patch_local_support_files_for_tectonic(
    project_root: Path,
    *,
    disabled_packages: Iterable[str],
    backup_originals: bool,
    preferred_encoding: str,
    tex_working_directory: Path,
) -> dict[str, Any]:
    """Patch local template files that are still loaded by the flat source.

    Conference style files frequently contain their own
    ``\\RequirePackage[pdftex]{hyperref}`` statements.  Rewriting only the
    flattened ``.tex`` file cannot affect those statements, so this function
    applies the same conservative compatibility pass to project-local support
    files.  Original files can be restored from the generated
    ``.tectonic-original`` backups.
    """

    patched_files: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    warnings: list[str] = []

    candidates = sorted(
        (
            path
            for path in project_root.rglob("*")
            if path.is_file()
            and not path.is_symlink()
            and path.suffix.lower() in _TECTONIC_SUPPORT_FILE_SUFFIXES
            and path.name.lower() not in _PDFTEX_DRIVER_FILES
        ),
        key=lambda path: path.as_posix().lower(),
    )

    for path in candidates:
        relative_path = _relative_display(path, project_root)
        try:
            source_text = path.read_text(encoding=preferred_encoding)
            file_encoding = preferred_encoding
        except UnicodeDecodeError:
            # Latin-1 is a byte-preserving fallback for older TeX support files.
            try:
                source_text = path.read_text(encoding="latin-1")
                file_encoding = "latin-1"
            except (OSError, UnicodeError) as exc:
                warnings.append(
                    f"Could not read local support file {relative_path}: {exc}"
                )
                continue
        except OSError as exc:
            warnings.append(
                f"Could not read local support file {relative_path}: {exc}"
            )
            continue

        case_corrected_text, dependency_case_changes = (
            _correct_local_dependency_case(
                source_text,
                project_root=project_root,
                source_directory=tex_working_directory,
            )
        )
        patched_text, file_compatibility = _make_tectonic_compatible(
            case_corrected_text,
            disabled_packages=disabled_packages,
        )
        normalize_to_utf8 = file_encoding != "utf-8"
        if normalize_to_utf8:
            file_compatibility["changes"].append(
                {
                    "type": "normalized_support_file_encoding",
                    "original_line": 1,
                    "detail": f"converted {file_encoding} text to UTF-8 for XeTeX",
                }
            )
        file_compatibility["changes"] = (
            dependency_case_changes + file_compatibility["changes"]
        )

        for primitive in file_compatibility["remaining_pdftex_primitives"]:
            remaining.append(
                {
                    "file": relative_path,
                    "command": primitive["command"],
                    "line": primitive["line"],
                }
            )

        if patched_text == source_text and not normalize_to_utf8:
            continue

        backup_path = path.with_name(path.name + ".tectonic-original")
        backup_display: str | None = None
        try:
            if backup_originals:
                if backup_path.exists() and not backup_path.is_file():
                    warnings.append(
                        "Could not patch local support file "
                        f"{relative_path}: backup path is not a file: "
                        f"{backup_path.name}"
                    )
                    continue
                if not backup_path.exists():
                    shutil.copy2(path, backup_path)
                backup_display = _relative_display(backup_path, project_root)

            path.write_text(
                patched_text,
                encoding="utf-8",
                newline="",
            )
        except OSError as exc:
            warnings.append(
                f"Could not patch local support file {relative_path}: {exc}"
            )
            continue

        patched_files.append(
            {
                "file": relative_path,
                "backup_file": backup_display,
                "source_encoding": file_encoding,
                "encoding": "utf-8",
                "changes": file_compatibility["changes"],
            }
        )

    if remaining:
        names = ", ".join(sorted({item["command"] for item in remaining}))
        warnings.append(
            "Tectonic compatibility is uncertain: unsafe pdfTeX primitive(s) "
            f"remain in local support files: {names}."
        )

    return {
        "enabled": True,
        "likely_compatible": not remaining,
        "patched_files": patched_files,
        "remaining_pdftex_primitives": remaining,
        "warnings": warnings,
    }


def _correct_local_dependency_case(
    text: str,
    *,
    project_root: Path,
    source_directory: Path,
) -> tuple[str, list[dict[str, Any]]]:
    """Normalize project-local package/class paths and filename case.

    TeX file lookup is case-sensitive on Linux.  Some archives request
    ``ACL2023.sty`` but contain ``acl2023.sty``.  A flattened file can also be
    located below the project root while its style is stored at the root.  In
    both cases the dependency is rewritten relative to the flattened file.
    """

    masked = _mask_non_code(text)
    edits: list[dict[str, Any]] = []
    command_re = re.compile(
        r"\\(?P<command>usepackage|RequirePackage|RequirePackageWithOptions|"
        r"documentclass|LoadClass)"
        r"(?![A-Za-z@])"
    )

    for match in command_re.finditer(masked):
        parsed = _parse_latex_command_groups(
            masked,
            match.end(),
            optional_group=True,
            required_groups=1,
        )
        if parsed is None:
            continue
        end, optional_span, required_spans = parsed
        target_span = required_spans[0]
        targets = _split_top_level_commas(
            text[target_span[0] + 1 : target_span[1]]
        )
        if not targets:
            continue

        command = match.group("command")
        extension = ".sty" if command in _PACKAGE_COMMANDS else ".cls"
        revised_targets: list[str] = []
        corrected: list[tuple[str, str]] = []

        for target in targets:
            stripped_target = target.strip()
            if not stripped_target or any(
                token in stripped_target for token in ("\\", "#", "$", "{")
            ):
                revised_targets.append(target)
                continue

            requested = Path(stripped_target)
            requested_with_suffix = (
                requested
                if requested.suffix.lower() == extension
                else requested.with_suffix(extension)
            )
            source_exact = (source_directory / requested_with_suffix).resolve()
            if source_exact.is_file() and _is_within(source_exact, project_root):
                revised_targets.append(target)
                continue

            actual = _resolve_project_file_reference(
                stripped_target,
                project_root=project_root,
                search_directories=(source_directory, project_root),
                extensions=(extension,),
            )
            if actual is None:
                revised_targets.append(target)
                continue
            actual_without_suffix = actual.with_suffix("")
            corrected_target = Path(
                os.path.relpath(actual_without_suffix, source_directory)
            ).as_posix()
            revised_targets.append(corrected_target)
            corrected.append((stripped_target, corrected_target))

        if not corrected:
            continue

        replacement = f"\\{command}"
        if optional_span is not None:
            replacement += text[optional_span[0] : optional_span[1] + 1]
        replacement += "{" + ",".join(revised_targets) + "}"
        edits.append(
            {
                "start": match.start(),
                "end": end,
                "replacement": replacement,
                "change": {
                    "type": "normalized_local_package_or_class_path",
                    "original_line": _line_number(text, match.start()),
                    "detail": "; ".join(
                        f"changed {old} to {new}" for old, new in corrected
                    ),
                },
            }
        )

    patched = text
    for edit in sorted(edits, key=lambda item: item["start"], reverse=True):
        patched = (
            patched[: edit["start"]]
            + edit["replacement"]
            + patched[edit["end"] :]
        )
    return patched, [
        edit["change"] for edit in sorted(edits, key=lambda item: item["start"])
    ]


def _resolve_caption_package_conflicts(
    flattened_text: str,
    *,
    project_root: Path,
    preferred_encoding: str,
) -> dict[str, Any]:
    """Choose one caption API when a project loads incompatible packages."""

    loaded_packages = set(_package_names_in_text(flattened_text))
    for path in sorted(project_root.rglob("*"), key=lambda item: item.as_posix()):
        if (
            not path.is_file()
            or path.is_symlink()
            or path.suffix.lower() not in _TECTONIC_SUPPORT_FILE_SUFFIXES
        ):
            continue
        try:
            support_text = path.read_text(encoding=preferred_encoding)
        except UnicodeDecodeError:
            try:
                support_text = path.read_text(encoding="latin-1")
            except (OSError, UnicodeError):
                continue
        except OSError:
            continue
        loaded_packages.update(_package_names_in_text(support_text))

    legacy_packages = loaded_packages.intersection({"subfig", "subfigure"})
    if "subcaption" not in loaded_packages or not legacy_packages:
        return {
            "disabled_packages": set(),
            "shim": "",
            "rewrite_legacy_subfigure": False,
            "changes": [],
            "metadata": {
                "conflict_found": False,
                "kept_package": None,
                "disabled_packages": [],
            },
        }

    masked = _mask_non_code(flattened_text)
    uses_subcaption_api = bool(
        re.search(
            r"\\(?:subcaption|subcaptionbox)(?![A-Za-z@])"
            r"|\\begin\s*\{\s*subfigure\s*\}",
            masked,
        )
    )
    uses_subfloat = bool(re.search(r"\\subfloat(?![A-Za-z@])", masked))
    uses_legacy_subfigure = bool(
        re.search(r"\\subfigure(?![A-Za-z@])", masked)
    )

    shim = ""
    if not uses_subcaption_api and (uses_subfloat or uses_legacy_subfigure):
        if uses_subfloat and "subfig" in legacy_packages:
            kept_package = "subfig"
        elif "subfigure" in legacy_packages:
            kept_package = "subfigure"
        else:
            kept_package = sorted(legacy_packages)[0]
        disabled_packages = {"subcaption"}.union(
            legacy_packages.difference({kept_package})
        )
    else:
        kept_package = "subcaption"
        disabled_packages = set(legacy_packages)
        shim_parts: list[str] = []
        if uses_subfloat:
            # subfig's second optional argument controls list-entry text.  It
            # has no exact subcaptionbox equivalent, so this compatibility
            # wrapper intentionally ignores it while preserving the figure.
            shim_parts.append(
                r"\providecommand{\subfloat}{\@ifnextchar["
                r"{\tectonic@subfloat@i}{\tectonic@subfloat@i[]}}"
                r"\def\tectonic@subfloat@i[#1]{\@ifnextchar["
                r"{\tectonic@subfloat@ii{#1}}{\tectonic@subfloat@ii{#1}[]}}"
                r"\long\def\tectonic@subfloat@ii#1[#2]#3{"
                r"\subcaptionbox{#1}{#3}}"
            )
        if uses_legacy_subfigure and uses_subcaption_api:
            # A command named \subfigure cannot coexist with subcaption's
            # subfigure environment.  Replace command uses in the source in a
            # later sanitization pass instead of redefining the environment.
            shim_parts.append(
                r"\providecommand{\tectoniclegacysubfigure}[2][]"
                r"{\subcaptionbox{#1}{#2}}"
            )
        if shim_parts:
            shim = (
                "\n% Tectonic compatibility for legacy subfigure commands\n"
                "\\makeatletter\n"
                "\\AtBeginDocument{%\n"
                + "%\n".join(shim_parts)
                + "%\n}\n\\makeatother\n"
            )

    disabled_list = sorted(disabled_packages)
    detail = (
        f"kept {kept_package}; disabled incompatible package(s): "
        + ", ".join(disabled_list)
    )
    return {
        "disabled_packages": disabled_packages,
        "shim": shim,
        "rewrite_legacy_subfigure": bool(
            kept_package == "subcaption"
            and uses_legacy_subfigure
            and uses_subcaption_api
        ),
        "changes": [
            {
                "type": "caption_package_conflict",
                "original_line": 1,
                "detail": detail,
            }
        ],
        "metadata": {
            "conflict_found": True,
            "kept_package": kept_package,
            "disabled_packages": disabled_list,
            "uses_subcaption_api": uses_subcaption_api,
            "uses_subfloat": uses_subfloat,
            "uses_legacy_subfigure": uses_legacy_subfigure,
        },
    }


def _package_names_in_text(text: str) -> list[str]:
    masked = _mask_non_code(text)
    names: list[str] = []
    command_re = re.compile(
        r"\\(?:usepackage|RequirePackage|RequirePackageWithOptions)"
        r"(?![A-Za-z@])"
    )
    for match in command_re.finditer(masked):
        parsed = _parse_latex_command_groups(
            masked,
            match.end(),
            optional_group=True,
            required_groups=1,
        )
        if parsed is None:
            continue
        _, _, required_spans = parsed
        opening, closing = required_spans[0]
        names.extend(
            name.strip().lower()
            for name in _split_top_level_commas(text[opening + 1 : closing])
            if name.strip()
        )
    return names


def _insert_after_documentclass(text: str, addition: str) -> str:
    r"""Insert compatibility declarations after ``\documentclass``."""

    if not addition:
        return text
    masked = _mask_non_code(text)
    match = re.search(r"\\documentclass(?![A-Za-z@])", masked)
    if match is None:
        return addition + text
    parsed = _parse_latex_command_groups(
        masked,
        match.end(),
        optional_group=True,
        required_groups=1,
    )
    if parsed is None:
        return addition + text
    end, _, _ = parsed
    return text[:end] + addition + text[end:]


def _sanitize_tectonic_source(
    text: str,
    *,
    rewrite_legacy_subfigure: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Repair a few source constructs that are invalid or fragile in XeTeX."""

    changes: list[dict[str, Any]] = []

    # pdfTeX's primitive metadata syntax is not available in XeTeX.  Dropping
    # it affects only PDF metadata; title/author content remains in the paper.
    masked = _mask_non_code(text)
    edits: list[tuple[int, int, str]] = []
    for match in re.finditer(r"\\pdfinfo(?![A-Za-z@])", masked):
        argument = _read_command_argument(masked, match.end())
        if argument is None:
            continue
        _, content_end = argument
        closing_brace = content_end + 1
        edits.append((match.start(), closing_brace, r"\relax{}"))
        changes.append(
            {
                "type": "removed_pdftex_pdfinfo",
                "original_line": _line_number(text, match.start()),
                "detail": "removed pdfTeX-only \\pdfinfo metadata command",
            }
        )
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]

    # Some papers use wrapfigure/wraptable but rely on a template to load
    # wrapfig.  Flattened or fallback templates may no longer do so.
    masked = _mask_non_code(text)
    uses_wrapfig_environment = bool(
        re.search(r"\\begin\s*\{\s*wrap(?:figure|table)\s*\}", masked)
    )
    defines_wrapfig_environment = bool(
        re.search(
            r"\\(?:newenvironment|renewenvironment|provideenvironment)"
            r"\s*\{\s*wrap(?:figure|table)\s*\}",
            masked,
        )
    )
    if (
        uses_wrapfig_environment
        and not defines_wrapfig_environment
        and "wrapfig" not in _package_names_in_text(text)
    ):
        text = _insert_after_documentclass(
            text,
            "\n% Tectonic compatibility: required by wrapfigure/wraptable\n"
            "\\usepackage{wrapfig}\n",
        )
        changes.append(
            {
                "type": "loaded_missing_wrapfig_package",
                "original_line": 1,
                "detail": "loaded wrapfig because a wrapfigure/wraptable is used",
            }
        )

    if rewrite_legacy_subfigure:
        masked = _mask_non_code(text)
        edits: list[tuple[int, int, str]] = []
        for match in re.finditer(r"\\subfigure(?![A-Za-z@])", masked):
            edits.append(
                (match.start(), match.end(), r"\tectoniclegacysubfigure")
            )
            changes.append(
                {
                    "type": "rewrote_legacy_subfigure_command",
                    "original_line": _line_number(text, match.start()),
                    "detail": (
                        "mapped legacy \\subfigure command to a subcaption "
                        "compatibility wrapper"
                    ),
                }
            )
        for start, end, replacement in reversed(edits):
            text = text[:start] + replacement + text[end:]

    # XeTeX reads Unicode natively and does not define this inputenc command.
    # Preserve non-trivial mappings with newunicodechar; self-mappings can be
    # removed because the character is already native input under XeTeX.
    masked = _mask_non_code(text)
    edits = []
    unicode_declarations: list[str] = []
    declared_unicode_characters: set[str] = set()
    for match in re.finditer(r"\\DeclareUnicodeCharacter(?![A-Za-z@])", masked):
        parsed = _parse_latex_command_groups(
            masked,
            match.end(),
            optional_group=False,
            required_groups=2,
        )
        if parsed is None:
            continue
        end, _, required_spans = parsed
        code_opening, code_closing = required_spans[0]
        value_opening, value_closing = required_spans[1]
        code_text = text[code_opening + 1 : code_closing].strip()
        replacement_text = text[value_opening + 1 : value_closing]
        unicode_character: str | None = None
        try:
            unicode_character = chr(int(code_text, 16))
        except (ValueError, OverflowError):
            pass
        if unicode_character is not None and unicode_character not in replacement_text:
            unicode_declarations.append(
                f"\\newunicodechar{{{unicode_character}}}{{{replacement_text}}}"
            )
            declared_unicode_characters.add(unicode_character)
        edits.append((match.start(), end, ""))
        changes.append(
            {
                "type": "converted_inputenc_unicode_declaration",
                "original_line": _line_number(text, match.start()),
                "detail": (
                    "converted \\DeclareUnicodeCharacter to a XeTeX-native mapping"
                    if unicode_character is not None
                    and unicode_character not in replacement_text
                    else "removed redundant \\DeclareUnicodeCharacter self-mapping"
                ),
            }
        )
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]
    if unicode_declarations:
        package_line = (
            ""
            if "newunicodechar" in _package_names_in_text(text)
            else "\\usepackage{newunicodechar}\n"
        )
        addition = (
            "\n% Tectonic-compatible Unicode mappings\n"
            + package_line
            + "\n".join(unicode_declarations)
            + "\n"
        )
        text = _insert_after_documentclass(text, addition)

    # Blank lines inside package/class option lists inject \par into LaTeX's
    # internal \@fileswith@ptions argument and cause a runaway argument.
    masked = _mask_non_code(text)
    edits = []
    options_re = re.compile(
        r"\\(?:usepackage|RequirePackage|RequirePackageWithOptions|"
        r"documentclass|LoadClass)"
        r"(?![A-Za-z@])"
    )
    for match in options_re.finditer(masked):
        parsed = _parse_latex_command_groups(
            masked,
            match.end(),
            optional_group=True,
            required_groups=1,
        )
        if parsed is None:
            continue
        _, optional_span, _ = parsed
        if optional_span is None:
            continue
        opening, closing = optional_span
        content = text[opening + 1 : closing]
        revised = re.sub(r"\n(?=[ \t]*\n)", "\n%", content)
        if revised == content:
            continue
        edits.append((opening + 1, closing, revised))
        changes.append(
            {
                "type": "removed_paragraph_break_from_option_list",
                "original_line": _line_number(text, opening),
                "detail": "commented blank line(s) inside package/class options",
            }
        )
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]

    # A blank line inside \author{...} becomes \par, which LaTeX rejects.
    masked = _mask_non_code(text)
    edits = []
    for match in re.finditer(r"\\author(?![A-Za-z@])", masked):
        parsed = _parse_latex_command_groups(
            masked,
            match.end(),
            optional_group=True,
            required_groups=1,
        )
        if parsed is None:
            continue
        _, _, required_spans = parsed
        opening, closing = required_spans[0]
        content = text[opening + 1 : closing]
        revised = re.sub(r"\n(?=[ \t]*\n)", "\n%", content)
        if revised == content:
            continue
        edits.append((opening + 1, closing, revised))
        changes.append(
            {
                "type": "removed_paragraph_break_from_author",
                "original_line": _line_number(text, opening),
                "detail": "commented blank line(s) inside \\author argument",
            }
        )
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]

    # \vs is commonly a fragile xspace-based macro.  In captions/headings its
    # expansion can fail while hyperref creates PDF strings.
    masked = _mask_non_code(text)
    edits = []
    moving_re = re.compile(
        r"\\(?:caption|captionof|part|chapter|section|subsection|subsubsection)"
        r"(?![A-Za-z@])\s*\*?"
    )
    for match in moving_re.finditer(masked):
        argument = _read_command_argument(masked, match.end())
        if argument is None:
            continue
        content_start, content_end = argument
        content = text[content_start:content_end]
        revised = re.sub(r"\\vs(?![A-Za-z@])\.?", "vs.", content)
        if revised == content:
            continue
        edits.append((content_start, content_end, revised))
        changes.append(
            {
                "type": "stabilized_vs_in_moving_argument",
                "original_line": _line_number(text, content_start),
                "detail": "replaced fragile \\vs macro with plain 'vs.'",
            }
        )
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]

    # Legacy conference fonts frequently lack common Unicode punctuation even
    # under XeTeX.  Equivalent TeX punctuation preserves the visible text.
    punctuation_replacements = {
        "\u2018": "`",
        "\u2019": "'",
        "\u201c": "``",
        "\u201d": "''",
        "\u2013": "--",
        "\u2014": "---",
        "\u2212": r"\ensuremath{-}",
    }
    masked = _mask_non_code(text)
    pieces: list[str] = []
    replaced_counts: dict[str, int] = {}
    for index, character in enumerate(text):
        replacement = punctuation_replacements.get(character)
        if (
            replacement is not None
            and masked[index] == character
            and character not in declared_unicode_characters
        ):
            pieces.append(replacement)
            replaced_counts[character] = replaced_counts.get(character, 0) + 1
        else:
            pieces.append(character)
    if replaced_counts:
        text = "".join(pieces)
        changes.append(
            {
                "type": "normalized_unicode_punctuation",
                "original_line": 1,
                "detail": "replaced unsupported Unicode punctuation: "
                + ", ".join(
                    f"U+{ord(character):04X} x{count}"
                    for character, count in sorted(replaced_counts.items())
                ),
            }
        )

    return text, changes


_GRAPHIC_EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg", ".mps", ".eps", ".ps")


def _normalize_local_dependency_paths(
    text: str,
    *,
    project_root: Path,
    source_directory: Path,
    convert_eps_figures: bool,
    unusable_figure_policy: str,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Rewrite local dependencies to canonical paths from the flat file."""

    changes: list[dict[str, Any]] = []
    warnings: list[str] = []
    edits: list[tuple[int, int, str]] = []

    graphic_directories = [source_directory, project_root]
    masked = _mask_non_code(text)
    graphicspath_re = re.compile(r"\\graphicspath(?![A-Za-z@])")
    for match in graphicspath_re.finditer(masked):
        argument = _read_command_argument(masked, match.end())
        if argument is None:
            continue
        content_start, content_end = argument
        for directory_name in re.findall(r"\{([^{}]+)\}", text[content_start:content_end]):
            if any(token in directory_name for token in ("\\", "#", "$")):
                continue
            for base in (source_directory, project_root):
                candidate = (base / directory_name.strip()).resolve()
                if (
                    candidate.is_dir()
                    and _is_within(candidate, project_root)
                    and candidate not in graphic_directories
                ):
                    graphic_directories.append(candidate)

    includegraphics_re = re.compile(r"\\includegraphics\*?(?![A-Za-z@])")
    for match in includegraphics_re.finditer(masked):
        argument = _read_command_argument(masked, match.end())
        if argument is None:
            continue
        content_start, content_end = argument
        target = text[content_start:content_end].strip()
        actual = _resolve_project_file_reference(
            target,
            project_root=project_root,
            search_directories=graphic_directories,
            extensions=_GRAPHIC_EXTENSIONS,
        )
        if actual is None:
            if target and not any(token in target for token in ("\\", "#", "$", "{")):
                failure = f"Could not resolve local figure {target!r}."
                placeholder = _handle_unusable_figure(
                    policy=unusable_figure_policy,
                    source_directory=source_directory,
                    placeholder_name="tectonic_missing_figure.png",
                    label=f"Missing figure: {target}",
                    failure=failure,
                    line_number=_line_number(text, match.start()),
                    warnings=warnings,
                )
                if placeholder is not None:
                    canonical = Path(
                        os.path.relpath(placeholder, source_directory)
                    ).as_posix()
                    edits.append((content_start, content_end, canonical))
                    changes.append(
                        {
                            "type": "replaced_missing_figure_with_placeholder",
                            "original_line": _line_number(text, match.start()),
                            "detail": (
                                f"replaced unresolved figure {target!r} "
                                f"with visible diagnostic {canonical}"
                            ),
                        }
                    )
            continue

        prepared = actual
        if actual.suffix.casefold() in {".eps", ".ps"}:
            if convert_eps_figures:
                converted, conversion_error = _convert_postscript_figure(actual)
                if converted is not None:
                    prepared = converted
                    changes.append(
                        {
                            "type": "converted_postscript_figure",
                            "original_line": _line_number(text, match.start()),
                            "detail": (
                                f"converted {_relative_display(actual, project_root)} "
                                f"to {_relative_display(converted, project_root)}"
                            ),
                        }
                    )
                else:
                    alternative = _find_tectonic_graphic_alternative(actual)
                    if alternative is not None:
                        prepared = alternative
                        warnings.append(
                            conversion_error
                            + " Used the existing alternative figure "
                            + _relative_display(alternative, project_root)
                            + "."
                        )
                    else:
                        replacement = _handle_unusable_figure(
                            policy=unusable_figure_policy,
                            source_directory=source_directory,
                            placeholder_name="tectonic_eps_placeholder.png",
                            label=f"EPS conversion failed: {actual.name}",
                            failure=conversion_error,
                            line_number=_line_number(text, match.start()),
                            warnings=warnings,
                        )
                        if replacement is not None:
                            prepared = replacement
                            changes.append(
                                {
                                    "type": "replaced_unusable_postscript_figure",
                                    "original_line": _line_number(text, match.start()),
                                    "detail": (
                                        f"replaced {_relative_display(actual, project_root)} "
                                        f"with visible diagnostic "
                                        f"{_relative_display(prepared, project_root)}"
                                    ),
                                }
                            )
            else:
                replacement = _handle_unusable_figure(
                    policy=unusable_figure_policy,
                    source_directory=source_directory,
                    placeholder_name="tectonic_eps_placeholder.png",
                    label=f"EPS conversion disabled: {actual.name}",
                    failure=(
                        "Tectonic cannot embed PostScript figure "
                        f"{_relative_display(actual, project_root)} because "
                        "convert_eps_figures=False."
                    ),
                    line_number=_line_number(text, match.start()),
                    warnings=warnings,
                )
                if replacement is not None:
                    prepared = replacement
                    changes.append(
                        {
                            "type": "replaced_unusable_postscript_figure",
                            "original_line": _line_number(text, match.start()),
                            "detail": (
                                f"replaced {_relative_display(actual, project_root)} "
                                f"with visible diagnostic "
                                f"{_relative_display(prepared, project_root)}"
                            ),
                        }
                    )
        elif actual.suffix.casefold() == ".pdf":
            prepared_pdf, preparation_error = _prepare_pdf_figure(actual)
            if prepared_pdf is not None:
                if prepared_pdf != actual:
                    prepared = prepared_pdf
                    changes.append(
                        {
                            "type": "repaired_or_retyped_pdf_figure",
                            "original_line": _line_number(text, match.start()),
                            "detail": (
                                f"prepared {_relative_display(actual, project_root)} "
                                f"as {_relative_display(prepared_pdf, project_root)}"
                            ),
                        }
                    )
            elif preparation_error:
                replacement = _handle_unusable_figure(
                    policy=unusable_figure_policy,
                    source_directory=source_directory,
                    placeholder_name="tectonic_pdf_placeholder.png",
                    label=f"Unreadable PDF figure: {actual.name}",
                    failure=preparation_error,
                    line_number=_line_number(text, match.start()),
                    warnings=warnings,
                )
                if replacement is not None:
                    prepared = replacement
                    changes.append(
                        {
                            "type": "replaced_unreadable_pdf_figure",
                            "original_line": _line_number(text, match.start()),
                            "detail": (
                                f"replaced {_relative_display(actual, project_root)} "
                                f"with visible diagnostic "
                                f"{_relative_display(prepared, project_root)}"
                            ),
                        }
                    )
        elif actual.suffix.casefold() in {".png", ".jpg", ".jpeg"}:
            prepared_raster, preparation_error = _prepare_raster_figure(actual)
            if prepared_raster is not None:
                prepared = prepared_raster
            else:
                replacement = _handle_unusable_figure(
                    policy=unusable_figure_policy,
                    source_directory=source_directory,
                    placeholder_name="tectonic_raster_placeholder.png",
                    label=f"Unreadable raster figure: {actual.name}",
                    failure=preparation_error,
                    line_number=_line_number(text, match.start()),
                    warnings=warnings,
                )
                if replacement is not None:
                    prepared = replacement
                    changes.append(
                        {
                            "type": "replaced_unreadable_raster_figure",
                            "original_line": _line_number(text, match.start()),
                            "detail": (
                                f"replaced {_relative_display(actual, project_root)} "
                                f"with visible diagnostic "
                                f"{_relative_display(prepared, project_root)}"
                            ),
                        }
                    )

        canonical = Path(os.path.relpath(prepared, source_directory)).as_posix()
        if canonical != target:
            edits.append((content_start, content_end, canonical))
            changes.append(
                {
                    "type": "normalized_figure_path",
                    "original_line": _line_number(text, match.start()),
                    "detail": f"changed {target} to {canonical}",
                }
            )

    dependency_specs = (
        ("bibliography", ".bib", False),
        ("addbibresource", ".bib", True),
        ("bibliographystyle", ".bst", False),
    )
    for command, extension, keep_extension in dependency_specs:
        command_re = re.compile(rf"\\{command}(?![A-Za-z@])")
        for match in command_re.finditer(masked):
            argument = _read_command_argument(masked, match.end())
            if argument is None:
                continue
            content_start, content_end = argument
            original_content = text[content_start:content_end]
            targets = _split_top_level_commas(original_content)
            revised_targets: list[str] = []
            corrected: list[tuple[str, str]] = []
            for target_item in targets:
                target = target_item.strip()
                actual = _resolve_project_file_reference(
                    target,
                    project_root=project_root,
                    search_directories=(source_directory, project_root),
                    extensions=(extension,),
                )
                if actual is None:
                    revised_targets.append(target_item)
                    if target and not any(token in target for token in ("\\", "#", "$", "{")):
                        warnings.append(
                            f"Could not resolve local {command} dependency {target!r}."
                        )
                    continue
                if extension == ".bib":
                    prepared_bib, preparation_detail, preparation_warning = (
                        _prepare_bibliography_file(actual)
                    )
                    if prepared_bib != actual:
                        changes.append(
                            {
                                "type": "sanitized_bibliography_for_bibtex",
                                "original_line": _line_number(text, match.start()),
                                "detail": preparation_detail,
                            }
                        )
                    if preparation_warning:
                        warnings.append(preparation_warning)
                    actual = prepared_bib
                canonical_path = Path(os.path.relpath(actual, source_directory))
                if not keep_extension and not Path(target).suffix:
                    canonical_path = canonical_path.with_suffix("")
                canonical = canonical_path.as_posix()
                revised_targets.append(canonical)
                if canonical != target:
                    corrected.append((target, canonical))
            if corrected:
                replacement = ",".join(revised_targets)
                edits.append((content_start, content_end, replacement))
                changes.append(
                    {
                        "type": "normalized_local_dependency_path",
                        "original_line": _line_number(text, match.start()),
                        "detail": "; ".join(f"changed {old} to {new}" for old, new in corrected),
                    }
                )

    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text, changes, list(dict.fromkeys(warnings))


def _find_tectonic_graphic_alternative(source: Path) -> Path | None:
    """Find a same-stem PDF/raster alternative for an EPS/PS figure."""

    for suffix in (".pdf", ".png", ".jpg", ".jpeg"):
        candidate = source.with_suffix(suffix)
        if not candidate.is_file():
            continue
        if suffix == ".pdf" and not _has_pdf_header(candidate):
            continue
        if suffix != ".pdf" and _raster_format(candidate) is None:
            continue
        return candidate
    return None


def _raster_format(path: Path) -> str | None:
    try:
        header = path.read_bytes()[:16]
    except OSError:
        return None
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header.startswith(b"\xff\xd8\xff"):
        return "jpg"
    return None


def _prepare_raster_figure(source: Path) -> tuple[Path | None, str]:
    """Validate a PNG/JPEG and repair a mismatched filename extension."""

    actual_format = _raster_format(source)
    if actual_format is None:
        try:
            header = source.read_bytes()[:128]
        except OSError as exc:
            return None, f"Could not read raster figure {source.name!r}: {exc}"
        description = "unrecognized or corrupt data"
        if header.startswith(b"version https://git-lfs.github.com/spec/"):
            description = "a Git LFS pointer whose binary payload is absent"
        return None, f"Raster figure {source.name!r} contains {description}."

    expected_suffixes = {"png": {".png"}, "jpg": {".jpg", ".jpeg"}}
    if source.suffix.casefold() in expected_suffixes[actual_format]:
        return source, ""
    corrected = _available_generated_path(source.with_suffix("." + actual_format))
    try:
        shutil.copy2(source, corrected)
    except OSError as exc:
        return None, f"Could not retype raster figure {source.name!r}: {exc}"
    return corrected, ""


def _handle_unusable_figure(
    *,
    policy: str,
    source_directory: Path,
    placeholder_name: str,
    label: str,
    failure: str,
    line_number: int,
    warnings: list[str],
) -> Path | None:
    """Apply the configured policy to one unusable figure reference."""

    diagnostic = f"Figure problem at flattened source line {line_number}: {failure}"
    if policy == "error":
        raise LatexFlattenError(diagnostic)
    if policy == "keep":
        warnings.append(diagnostic + " Kept the original figure reference.")
        return None

    placeholder = _write_placeholder_png(
        _available_generated_path(source_directory / placeholder_name),
        label=label,
    )
    warnings.append(
        diagnostic
        + " Replaced it with a visible diagnostic placeholder because "
        + "unusable_figure_policy='placeholder'."
    )
    return placeholder


def _write_placeholder_png(destination: Path, *, label: str = "Figure unavailable") -> Path:
    """Write a conspicuous diagnostic PNG without third-party dependencies.

    This deliberately does not resemble paper content: it has a red border,
    diagonal cross, and the visible words ``FIGURE UNAVAILABLE``. The detailed
    reason is also stored in a PNG text chunk and in the flattener metadata.
    """

    destination.parent.mkdir(parents=True, exist_ok=True)
    width, height = 640, 360
    background = (245, 247, 250)
    pixels = bytearray(background * (width * height))

    def set_pixel(x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < width and 0 <= y < height:
            offset = (y * width + x) * 3
            pixels[offset : offset + 3] = bytes(color)

    def fill_rect(
        left: int,
        top: int,
        right: int,
        bottom: int,
        color: tuple[int, int, int],
    ) -> None:
        left, right = max(0, left), min(width, right)
        top, bottom = max(0, top), min(height, bottom)
        row = bytes(color) * max(0, right - left)
        for y in range(top, bottom):
            start = (y * width + left) * 3
            pixels[start : start + len(row)] = row

    red = (190, 35, 45)
    dark = (45, 50, 58)
    fill_rect(0, 0, width, 8, red)
    fill_rect(0, height - 8, width, height, red)
    fill_rect(0, 0, 8, height, red)
    fill_rect(width - 8, 0, width, height, red)

    for x in range(width):
        y1 = round(x * (height - 1) / (width - 1))
        y2 = height - 1 - y1
        for thickness in range(-4, 5):
            set_pixel(x, y1 + thickness, red)
            set_pixel(x, y2 + thickness, red)

    panel_top, panel_bottom = 137, 223
    fill_rect(46, panel_top, width - 46, panel_bottom, (255, 255, 255))
    fill_rect(46, panel_top, width - 46, panel_top + 3, dark)
    fill_rect(46, panel_bottom - 3, width - 46, panel_bottom, dark)

    glyphs = {
        "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
        "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
        "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
        "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
        "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
        "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
        "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
        "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
        "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
        "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
        "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    }
    message = "FIGURE UNAVAILABLE"
    scale = 5
    glyph_width = 5 * scale
    spacing = 2 * scale
    text_width = sum(spacing if char == " " else glyph_width + spacing for char in message) - spacing
    cursor_x = (width - text_width) // 2
    cursor_y = (height - 7 * scale) // 2
    for character in message:
        if character == " ":
            cursor_x += spacing
            continue
        for row_index, row in enumerate(glyphs[character]):
            for column_index, bit in enumerate(row):
                if bit == "1":
                    fill_rect(
                        cursor_x + column_index * scale,
                        cursor_y + row_index * scale,
                        cursor_x + (column_index + 1) * scale,
                        cursor_y + (row_index + 1) * scale,
                        dark,
                    )
        cursor_x += glyph_width + spacing

    raw_rows = b"".join(
        b"\x00" + bytes(pixels[y * width * 3 : (y + 1) * width * 3])
        for y in range(height)
    )

    def chunk(kind: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(
            b"tEXt",
            b"Description\x00" + label.encode("latin-1", errors="replace")[:1000],
        )
        + chunk(b"IDAT", zlib.compress(raw_rows))
        + chunk(b"IEND", b"")
    )
    destination.write_bytes(png)
    return destination


_BIB_UNICODE_REPLACEMENTS = {
    "\u00a0": "~",
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "--",
    "\u2013": "--",
    "\u2014": "---",
    "\u2018": "`",
    "\u2019": "'",
    "\u201c": "``",
    "\u201d": "''",
    "\u2026": r"\ldots{}",
    "\u2212": "-",
    "\u00c6": r"{\AE}",
    "\u00e6": r"{\ae}",
    "\u00d8": r"{\O}",
    "\u00f8": r"{\o}",
    "\u0152": r"{\OE}",
    "\u0153": r"{\oe}",
    "\u0141": r"{\L}",
    "\u0142": r"{\l}",
    "\u00df": r"{\ss}",
}

_BIB_COMBINING_ACCENTS = {
    "\u0300": "`",
    "\u0301": "'",
    "\u0302": "^",
    "\u0303": "~",
    "\u0304": "=",
    "\u0306": "u",
    "\u0307": ".",
    "\u0308": '"',
    "\u030a": "r",
    "\u030b": "H",
    "\u030c": "v",
    "\u0327": "c",
    "\u0328": "k",
}


def _latex_escape_bibliography_unicode(text: str) -> tuple[str, int, list[str]]:
    pieces: list[str] = []
    replacements = 0
    remaining: set[str] = set()
    for character in text:
        direct = _BIB_UNICODE_REPLACEMENTS.get(character)
        if direct is not None:
            pieces.append(direct)
            replacements += 1
            continue
        if ord(character) < 128:
            pieces.append(character)
            continue
        decomposed = unicodedata.normalize("NFD", character)
        if (
            len(decomposed) == 2
            and ord(decomposed[0]) < 128
            and decomposed[1] in _BIB_COMBINING_ACCENTS
        ):
            base = decomposed[0]
            accent = _BIB_COMBINING_ACCENTS[decomposed[1]]
            if accent in {"c", "k", "r", "u", "v", "H"}:
                pieces.append("{\\" + accent + "{" + base + "}}")
            else:
                pieces.append("{\\" + accent + base + "}")
            replacements += 1
            continue
        pieces.append(character)
        remaining.add(character)
    return "".join(pieces), replacements, sorted(remaining)


def _prepare_bibliography_file(source: Path) -> tuple[Path, str, str]:
    """Create an ASCII-safe BibTeX copy without modifying the source .bib."""

    try:
        source_text = source.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            source_text = source.read_text(encoding="latin-1")
        except (OSError, UnicodeError) as exc:
            return source, "", f"Could not read bibliography {source.name!r}: {exc}"
    except OSError as exc:
        return source, "", f"Could not read bibliography {source.name!r}: {exc}"

    revised, replacement_count, remaining = _latex_escape_bibliography_unicode(
        source_text
    )
    if replacement_count == 0:
        warning = ""
        if remaining:
            warning = (
                f"Bibliography {source.name!r} still contains Unicode characters "
                "that could not be converted conservatively."
            )
        return source, "", warning

    marker = "% Generated by latex_paper_flattener for Tectonic/BibTeX.\n"
    destination = source.with_name(source.stem + "_tectonic.bib")
    if destination.exists():
        try:
            existing = destination.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            existing = ""
        if not existing.startswith(marker):
            destination = _available_generated_path(destination)
    try:
        destination.write_text(marker + revised, encoding="utf-8", newline="")
    except OSError as exc:
        return source, "", f"Could not prepare bibliography {source.name!r}: {exc}"

    warning = ""
    if remaining:
        warning = (
            f"Prepared {destination.name!r}, but some non-Latin Unicode "
            "characters remain and may require a Unicode bibliography backend."
        )
    detail = (
        f"prepared {source.name} as {destination.name}; converted "
        f"{replacement_count} Unicode character(s) to BibTeX-safe TeX"
    )
    return destination, detail, warning


def _has_pdf_header(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            return b"%PDF-" in stream.read(1024)
    except OSError:
        return False


def _prepare_pdf_figure(source: Path) -> tuple[Path | None, str]:
    """Validate a PDF, repairing or retyping a mislabeled local asset."""

    try:
        with source.open("rb") as stream:
            header = stream.read(1024)
    except OSError as exc:
        return None, f"Could not read PDF figure {source.name!r}: {exc}"

    if b"%PDF-" not in header:
        actual_suffix: str | None = None
        if header.startswith(b"\x89PNG\r\n\x1a\n"):
            actual_suffix = ".png"
        elif header.startswith(b"\xff\xd8\xff"):
            actual_suffix = ".jpg"
        elif header.startswith(b"%!PS"):
            converted, error = _convert_postscript_figure(
                source,
                destination=source.with_name(source.stem + "_tectonic.pdf"),
            )
            return converted, error

        if actual_suffix is not None:
            corrected = source.with_suffix(actual_suffix)
            if corrected.exists():
                corrected = _available_generated_path(
                    source.with_name(source.stem + "_tectonic" + actual_suffix)
                )
            try:
                shutil.copy2(source, corrected)
            except OSError as exc:
                return None, (
                    f"Could not create correctly typed copy of {source.name!r}: {exc}"
                )
            return corrected, ""

        description = "unknown data"
        if header.startswith(b"version https://git-lfs.github.com/spec/"):
            description = "a Git LFS pointer whose binary payload is absent"
        return None, (
            f"Figure {source.name!r} has a .pdf suffix but contains {description}; "
            "the archive must contain the actual PDF bytes."
        )

    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo is None:
        return source, ""
    try:
        checked = subprocess.run(
            [pdfinfo, str(source)],
            cwd=source.parent,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return source, ""
    if checked.returncode == 0:
        return source, ""

    ghostscript = shutil.which("gs")
    if ghostscript is None:
        return None, (
            f"PDF figure {source.name!r} is unreadable and Ghostscript is unavailable "
            "to repair it."
        )
    repaired = source.with_name(source.stem + "_tectonic.pdf")
    if repaired.is_file() and _has_pdf_header(repaired):
        return repaired, ""
    repaired = _available_generated_path(repaired)
    command = [
        ghostscript,
        "-dSAFER",
        "-dBATCH",
        "-dNOPAUSE",
        "-sDEVICE=pdfwrite",
        f"-sOutputFile={repaired}",
        str(source),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=source.parent,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"Could not repair PDF figure {source.name!r}: {exc}"
    if completed.returncode == 0 and repaired.is_file() and _has_pdf_header(repaired):
        return repaired, ""
    return None, (
        f"Could not repair PDF figure {source.name!r}: "
        + (completed.stdout or f"exit code {completed.returncode}").strip()
    )


def _convert_postscript_figure(
    source: Path,
    *,
    destination: Path | None = None,
) -> tuple[Path | None, str]:
    destination = destination or source.with_suffix(".pdf")
    if destination.is_file() and _has_pdf_header(destination):
        return destination, ""
    if destination.exists():
        destination = _available_generated_path(
            source.with_name(source.stem + "_tectonic.pdf")
        )

    commands: list[tuple[str, list[str]]] = []
    epstopdf = shutil.which("epstopdf")
    ps2pdf = shutil.which("ps2pdf")
    ghostscript = shutil.which("gs")
    inkscape = shutil.which("inkscape")
    if epstopdf:
        commands.append(
            ("epstopdf", [epstopdf, str(source), f"--outfile={destination}"])
        )
    if ps2pdf:
        commands.append(
            (
                "ps2pdf",
                [ps2pdf, "-dEPSCrop", str(source), str(destination)],
            )
        )
    if ghostscript:
        commands.append(
            (
                "ghostscript",
                [
                    ghostscript,
                    "-dSAFER",
                    "-dBATCH",
                    "-dNOPAUSE",
                    "-dEPSCrop",
                    "-dCompatibilityLevel=1.5",
                    "-sDEVICE=pdfwrite",
                    f"-sOutputFile={destination}",
                    str(source),
                ],
            )
        )
    if inkscape:
        commands.append(
            (
                "inkscape",
                [
                    inkscape,
                    str(source),
                    "--export-type=pdf",
                    f"--export-filename={destination}",
                ],
            )
        )

    failures: list[str] = []
    for converter_name, command in commands:
        if destination.exists():
            try:
                destination.unlink()
            except OSError as exc:
                failures.append(
                    f"{converter_name}: could not remove incomplete output: {exc}"
                )
                continue
        try:
            completed = subprocess.run(
                command,
                cwd=source.parent,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            failures.append(f"{converter_name}: {exc}")
            continue
        if (
            completed.returncode == 0
            and destination.is_file()
            and _has_pdf_header(destination)
        ):
            return destination, ""
        detail = (completed.stdout or f"exit code {completed.returncode}").strip()
        failures.append(f"{converter_name}: {detail}")

    if not commands:
        failures.append(
            "no converter found; install Ghostscript (gs/ps2pdf), epstopdf, "
            "or Inkscape"
        )

    return None, (
        f"Could not convert PostScript figure {source.name!r} for Tectonic: "
        + " | ".join(failures)
    )


def _available_generated_path(preferred: Path) -> Path:
    """Return a non-existing sibling path without overwriting project files."""

    if not preferred.exists():
        return preferred
    for index in range(2, 10_000):
        candidate = preferred.with_name(
            f"{preferred.stem}_{index}{preferred.suffix}"
        )
        if not candidate.exists():
            return candidate
    raise LatexFlattenError(
        f"Could not allocate a generated asset path beside {preferred}"
    )


def _parse_latex_command_groups(
    masked: str,
    index: int,
    *,
    optional_group: bool,
    required_groups: int,
) -> tuple[int, tuple[int, int] | None, list[tuple[int, int]]] | None:
    """Parse groups following a command and return their source spans."""

    index = _skip_space(masked, index)
    optional_span: tuple[int, int] | None = None
    if optional_group and index < len(masked) and masked[index] == "[":
        optional_span = _read_balanced_group(masked, index, "[", "]")
        if optional_span is None:
            return None
        index = _skip_space(masked, optional_span[1] + 1)

    required_spans: list[tuple[int, int]] = []
    end = index
    for group_index in range(required_groups):
        if index >= len(masked) or masked[index] != "{":
            return None
        span = _read_balanced_group(masked, index, "{", "}")
        if span is None:
            return None
        required_spans.append(span)
        end = span[1] + 1
        if group_index < required_groups - 1:
            index = _skip_space(masked, end)

    return end, optional_span, required_spans


def _split_top_level_commas(value: str) -> list[str]:
    """Split a LaTeX option/name list without splitting braced commas."""

    parts: list[str] = []
    start = 0
    brace_depth = 0
    bracket_depth = 0
    for index, character in enumerate(value):
        if _is_escaped(value, index):
            continue
        if character == "{":
            brace_depth += 1
        elif character == "}" and brace_depth:
            brace_depth -= 1
        elif character == "[":
            bracket_depth += 1
        elif character == "]" and bracket_depth:
            bracket_depth -= 1
        elif character == "," and brace_depth == 0 and bracket_depth == 0:
            parts.append(value[start:index].strip())
            start = index + 1
    parts.append(value[start:].strip())
    return [part for part in parts if part]


def _find_remaining_pdftex_primitives(text: str) -> list[dict[str, Any]]:
    masked = _mask_non_code(text)
    names = "|".join(re.escape(name) for name in _UNSAFE_PDFTEX_PRIMITIVES)
    pattern = re.compile(rf"\\(?P<command>{names})(?![A-Za-z@])")
    return [
        {
            "command": "\\" + match.group("command"),
            "line": _line_number(text, match.start()),
        }
        for match in pattern.finditer(masked)
    ]


def _choose_main_file(
    *, project_root: Path, main_file: str | Path | None, encoding: str
) -> Path:
    if main_file is not None:
        candidate = Path(main_file).expanduser()
        candidate = (
            candidate.resolve()
            if candidate.is_absolute()
            else (project_root / candidate).resolve()
        )
        if not candidate.is_file():
            raise FileNotFoundError(f"Main LaTeX file does not exist: {candidate}")
        if candidate.suffix.lower() != ".tex":
            raise LatexFlattenError(f"Main file is not a .tex file: {candidate}")
        if not _is_within(candidate, project_root):
            raise LatexFlattenError("main_file must be inside folder_path")
        return candidate

    candidates = [
        path
        for path in project_root.rglob("*.tex")
        if not path.name.lower().endswith("_flattened.tex")
    ]
    if not candidates:
        raise LatexFlattenError(f"No .tex files found under {project_root}")

    preferred_names = {
        "main",
        "paper",
        "manuscript",
        "article",
        "root",
        "submission",
        "camera_ready",
        "cameraready",
        "arxiv",
        "main_acl",
        "acl_latex",
    }
    auxiliary_name_tokens = {
        "appendix",
        "appendices",
        "supplement",
        "supplemental",
        "supplementary",
        "rebuttal",
        "response",
        "coverletter",
        "template",
        "example",
    }
    candidate_texts: dict[Path, str] = {}
    unreadable_candidates: list[Path] = []
    for candidate in candidates:
        try:
            candidate_texts[candidate] = candidate.read_text(encoding=encoding)
        except (OSError, UnicodeError):
            unreadable_candidates.append(candidate)

    included_by: dict[Path, int] = {candidate.resolve(): 0 for candidate in candidates}
    for owner, owner_text in candidate_texts.items():
        for include_match in _INCLUDE_RE.finditer(_mask_non_code(owner_text)):
            target = (
                include_match.group("braced")
                or include_match.group("plain")
                or ""
            ).strip()
            included = _resolve_include(
                target,
                project_root=project_root,
                search_directories=(owner.parent, project_root),
            )
            if included is not None and included.resolve() in included_by:
                included_by[included.resolve()] += 1

    scored: list[tuple[int, str, Path]] = []
    for candidate, text in candidate_texts.items():

        masked = _mask_non_code(text)
        has_documentclass = bool(re.search(r"\\documentclass(?![A-Za-z@])", masked))
        has_begin_document = bool(
            re.search(r"\\begin\s*\{\s*document\s*\}", masked)
        )
        has_end_document = bool(re.search(r"\\end\s*\{\s*document\s*\}", masked))
        has_title = bool(re.search(r"\\title(?![A-Za-z@])", masked))
        has_author = bool(re.search(r"\\author(?![A-Za-z@])", masked))
        has_abstract = bool(
            re.search(r"\\begin\s*\{\s*abstract\s*\}", masked)
        )
        has_maketitle = bool(re.search(r"\\maketitle(?![A-Za-z@])", masked))
        section_count = len(
            re.findall(
                r"\\(?:part|chapter|section|subsection)(?![A-Za-z@])",
                masked,
            )
        )
        has_bibliography = bool(
            re.search(
                r"\\(?:bibliography|addbibresource|printbibliography)"
                r"(?![A-Za-z@])",
                masked,
            )
        )
        depth = len(candidate.relative_to(project_root).parts) - 1
        path_tokens = {
            token
            for part in candidate.relative_to(project_root).with_suffix("").parts
            for token in re.split(r"[^a-z0-9]+", part.casefold())
            if token
        }
        auxiliary_candidate = bool(path_tokens.intersection(auxiliary_name_tokens))

        score = 0
        score += 100 if has_documentclass else 0
        score += 80 if has_begin_document else 0
        score += 20 if has_end_document else 0
        score += 25 if candidate.stem.lower() in preferred_names else 0
        score += 18 if has_title else 0
        score += 8 if has_author else 0
        score += 20 if has_abstract else 0
        score += 10 if has_maketitle else 0
        score += min(section_count, 10)
        score += 8 if has_bibliography else 0
        score += min(15, len(masked) // 4000)
        score += max(0, 10 - depth)
        score -= 120 if auxiliary_candidate else 0
        score -= 35 if candidate.stem.startswith("_") else 0
        score -= 60 * included_by.get(candidate.resolve(), 0)
        scored.append((score, candidate.as_posix(), candidate))

    if not scored:
        raise LatexFlattenError(
            "No readable .tex candidate could be decoded with "
            f"encoding={encoding!r}: "
            + ", ".join(str(path.relative_to(project_root)) for path in unreadable_candidates)
        )

    scored.sort(key=lambda item: (-item[0], item[1]))
    best_score, _, best_file = scored[0]
    if best_score < 180:
        raise LatexFlattenError(
            "Could not confidently identify the main LaTeX file. "
            "Pass main_file explicitly. Candidates: "
            + ", ".join(str(path.relative_to(project_root)) for path in candidates)
        )
    return best_file


def _expand_file(
    *,
    source_file: Path,
    project_root: Path,
    encoding: str,
    active_stack: tuple[Path, ...],
    state: dict[str, Any],
    add_source_markers: bool,
    is_main: bool,
) -> str:
    source_file = source_file.resolve()
    if source_file in active_stack:
        cycle = " -> ".join(
            _relative_display(path, project_root) for path in (*active_stack, source_file)
        )
        raise LatexFlattenError(f"Circular LaTeX include detected: {cycle}")

    display_name = _relative_display(source_file, project_root)
    if source_file not in state["source_files_seen"]:
        state["source_files_seen"].add(source_file)
        state["source_files"].append(display_name)

    try:
        text = source_file.read_text(encoding=encoding)
    except UnicodeDecodeError as exc:
        raise LatexFlattenError(
            f"Could not decode {source_file} with encoding={encoding!r}"
        ) from exc

    masked = _mask_non_code(text)
    pieces: list[str] = []
    cursor = 0

    for match in _INCLUDE_RE.finditer(masked):
        pieces.append(text[cursor : match.start()])
        original_command = text[match.start() : match.end()]
        raw_target = (match.group("braced") or match.group("plain") or "").strip()
        include_file = _resolve_include(
            raw_target,
            project_root=project_root,
            search_directories=(
                source_file.parent,
                state["tex_working_directory"],
                project_root,
            ),
        )

        problem: str | None = None
        if not raw_target or any(token in raw_target for token in ("\\", "#", "$")):
            problem = "dynamic include path"
        elif include_file is None or not include_file.is_file():
            problem = "included file not found"
        elif not _is_within(include_file, project_root):
            problem = "include points outside the project folder"

        if problem is not None:
            state["unresolved_includes"].append(
                {
                    "source_file": display_name,
                    "command": original_command,
                    "target": raw_target,
                    "reason": problem,
                }
            )
            state["warnings"].append(
                f"Left {original_command!r} unchanged in {display_name}: {problem}."
            )
            pieces.append(original_command)
            cursor = match.end()
            continue

        assert include_file is not None
        command = match.group("command")
        included_text = _expand_file(
            source_file=include_file,
            project_root=project_root,
            encoding=encoding,
            active_stack=(*active_stack, source_file),
            state=state,
            add_source_markers=add_source_markers,
            is_main=False,
        )

        replacement_parts: list[str] = []
        if not pieces[-1].endswith("\n"):
            replacement_parts.append("\n")
        if command == "include":
            replacement_parts.append("\\clearpage\n")
        if add_source_markers:
            replacement_parts.append(
                "% >>> BEGIN inlined file: "
                f"{_relative_display(include_file, project_root)}\n"
            )
        replacement_parts.append(included_text)
        if included_text and not included_text.endswith("\n"):
            replacement_parts.append("\n")
        if add_source_markers:
            replacement_parts.append(
                "% <<< END inlined file: "
                f"{_relative_display(include_file, project_root)}\n"
            )
        if command == "include":
            replacement_parts.append("\\clearpage\n")

        pieces.append("".join(replacement_parts))
        cursor = match.end()

    pieces.append(text[cursor:])
    expanded = "".join(pieces)

    # The main source itself is not wrapped, so documentclass remains the first
    # meaningful command in ordinary projects.
    if is_main:
        return expanded
    return expanded


def _resolve_include(
    target: str,
    *,
    project_root: Path,
    search_directories: Iterable[Path],
) -> Path | None:
    if not target:
        return None
    return _resolve_project_file_reference(
        target,
        project_root=project_root,
        search_directories=search_directories,
        extensions=(".tex",),
    )


def _resolve_project_file_reference(
    target: str,
    *,
    project_root: Path,
    search_directories: Iterable[Path],
    extensions: Iterable[str] = (),
) -> Path | None:
    r"""Resolve a static project-local TeX dependency robustly.

    Resolution first follows exact paths from each supplied search directory.
    If that fails, it corrects filename/path case and finally accepts a unique
    project-wide basename match.  The latter covers common archives whose main
    file relies on ``\graphicspath`` or whose nested ``\input`` commands are
    interpreted from the main document's working directory.
    """

    stripped_target = target.strip()
    if not stripped_target or any(
        token in stripped_target for token in ("\\", "#", "$", "{")
    ):
        return None

    requested = Path(stripped_target).expanduser()
    suffixes = tuple(
        suffix if suffix.startswith(".") else "." + suffix
        for suffix in extensions
    )
    requested_variants = [requested]
    if not requested.suffix:
        requested_variants.extend(requested.with_suffix(suffix) for suffix in suffixes)

    directories: list[Path] = []
    for directory in search_directories:
        resolved_directory = Path(directory).resolve()
        if resolved_directory not in directories:
            directories.append(resolved_directory)

    for variant in requested_variants:
        if variant.is_absolute():
            candidates = [variant.resolve()]
        else:
            candidates = [(directory / variant).resolve() for directory in directories]
        for candidate in candidates:
            if candidate.is_file() and _is_within(candidate, project_root):
                return candidate

    project_files = sorted(
        (
            path.resolve()
            for path in project_root.rglob("*")
            if path.is_file() and not path.is_symlink()
        ),
        key=lambda path: path.as_posix().casefold(),
    )

    # Correct case while retaining the requested relative path.
    casefold_candidates: list[Path] = []
    for variant in requested_variants:
        variant_casefold = variant.as_posix().lstrip("./").casefold()
        for directory in directories:
            if not _is_within(directory, project_root):
                continue
            for candidate in project_files:
                try:
                    relative = candidate.relative_to(directory).as_posix()
                except ValueError:
                    continue
                if relative.casefold() == variant_casefold:
                    casefold_candidates.append(candidate)
    unique_casefold = sorted(set(casefold_candidates), key=lambda path: path.as_posix())
    if len(unique_casefold) == 1:
        return unique_casefold[0]

    # Prefer a unique project-relative suffix match when a path was supplied.
    suffix_matches: list[Path] = []
    for variant in requested_variants:
        variant_parts = variant.as_posix().lstrip("./").casefold()
        if "/" not in variant_parts:
            continue
        for candidate in project_files:
            relative = candidate.relative_to(project_root).as_posix().casefold()
            if relative == variant_parts or relative.endswith("/" + variant_parts):
                suffix_matches.append(candidate)
    unique_suffixes = sorted(set(suffix_matches), key=lambda path: path.as_posix())
    if len(unique_suffixes) == 1:
        return unique_suffixes[0]

    allowed_suffixes = {suffix.casefold() for suffix in suffixes}
    requested_names = {variant.name.casefold() for variant in requested_variants}
    basename_matches = [
        candidate
        for candidate in project_files
        if candidate.name.casefold() in requested_names
        and (
            not allowed_suffixes
            or candidate.suffix.casefold() in allowed_suffixes
            or requested.suffix
        )
    ]
    unique_basenames = sorted(set(basename_matches), key=lambda path: path.as_posix())
    return unique_basenames[0] if len(unique_basenames) == 1 else None


def _mask_non_code(text: str) -> str:
    """Mask comments, verbatim-like environments, and ``\\verb`` payloads.

    Every non-newline character is replaced with a space, so string offsets and
    line numbers remain identical to the original text.
    """

    chars = list(text)
    masked = list(text)

    # TeX comments: a percent sign is escaped if preceded by an odd number of
    # consecutive backslashes.
    index = 0
    while index < len(chars):
        if chars[index] == "%":
            slash_count = 0
            cursor = index - 1
            while cursor >= 0 and chars[cursor] == "\\":
                slash_count += 1
                cursor -= 1
            if slash_count % 2 == 0:
                end = text.find("\n", index)
                if end == -1:
                    end = len(chars)
                _blank_range(masked, index, end)
                index = end
                continue
        index += 1

    stage = "".join(masked)

    # Inline verbatim: \verb|...| and \verb*|...|.
    verb_re = re.compile(r"\\verb\*?(?![A-Za-z@])")
    for match in list(verb_re.finditer(stage)):
        delimiter_index = match.end()
        if delimiter_index >= len(stage) or stage[delimiter_index].isspace():
            continue
        delimiter = stage[delimiter_index]
        end = stage.find(delimiter, delimiter_index + 1)
        if end != -1:
            _blank_range(masked, match.start(), end + 1)

    stage = "".join(masked)
    environments = "|".join(re.escape(name) for name in _VERBATIM_ENVIRONMENTS)
    begin_re = re.compile(rf"\\begin\s*\{{\s*(?P<name>{environments})\s*\}}")
    for match in list(begin_re.finditer(stage)):
        name = match.group("name")
        end_re = re.compile(rf"\\end\s*\{{\s*{re.escape(name)}\s*\}}")
        end_match = end_re.search(stage, match.end())
        end = end_match.end() if end_match else len(stage)
        _blank_range(masked, match.start(), end)

    return "".join(masked)


def _blank_range(characters: list[str], start: int, end: int) -> None:
    for index in range(start, end):
        if characters[index] not in "\r\n":
            characters[index] = " "


def _extract_structure(text: str) -> dict[str, Any]:
    masked = _mask_non_code(text)
    line_count = text.count("\n") + (0 if text.endswith("\n") else 1)

    title, title_start, title_end = _extract_title(text, masked)
    abstract = _extract_abstract(text, masked)
    flat_headings = _extract_headings(text, masked)

    for index, heading in enumerate(flat_headings):
        next_boundary_line = line_count + 1
        for later in flat_headings[index + 1 :]:
            if later["level_number"] <= heading["level_number"]:
                next_boundary_line = later["start_line"]
                break
        heading["end_line"] = max(
            heading["start_line"], next_boundary_line - 1
        )

    roots: list[dict[str, Any]] = []
    stack: list[dict[str, Any]] = []
    for heading in flat_headings:
        while stack and stack[-1]["level_number"] >= heading["level_number"]:
            stack.pop()

        public_heading = {
            "level": heading["level"],
            "title": heading["title"],
            "numbered": heading["numbered"],
            "start_line": heading["start_line"],
            "end_line": heading["end_line"],
            "subsections": [],
            # Kept temporarily for stack comparisons, then removed below.
            "level_number": heading["level_number"],
        }
        if stack:
            stack[-1]["subsections"].append(public_heading)
        else:
            roots.append(public_heading)
        stack.append(public_heading)

    _remove_internal_level_numbers(roots)
    return {
        "title": title,
        "title_start_line": title_start,
        "title_end_line": title_end,
        "abstract": abstract,
        "sections": roots,
        "line_count": line_count,
    }


def _extract_title(
    text: str, masked: str
) -> tuple[str | None, int | None, int | None]:
    match = re.search(r"\\title(?![A-Za-z@])", masked)
    if match is None:
        return None, None, None
    argument = _read_command_argument(masked, match.end())
    if argument is None:
        return None, None, None
    content_start, content_end = argument
    value = text[content_start:content_end].strip()
    return value, _line_number(text, match.start()), _line_number(text, content_end)


def _extract_abstract(text: str, masked: str) -> dict[str, Any] | None:
    begin_re = re.compile(r"\\begin\s*\{\s*abstract\s*\}")
    end_re = re.compile(r"\\end\s*\{\s*abstract\s*\}")
    begin = begin_re.search(masked)
    if begin is None:
        return None
    end = end_re.search(masked, begin.end())
    if end is None:
        content_start, content_end = _trimmed_span(text, begin.end(), len(text))
        return {
            "text": text[content_start:content_end],
            "start_line": _line_number(text, begin.start()),
            "end_line": _line_number(text, len(text)),
            "content_start_line": _line_number(text, content_start),
            "content_end_line": _line_number(text, content_end),
            "closed": False,
        }
    content_start, content_end = _trimmed_span(text, begin.end(), end.start())
    return {
        "text": text[content_start:content_end],
        "start_line": _line_number(text, begin.start()),
        "end_line": _line_number(text, end.end()),
        "content_start_line": _line_number(text, content_start),
        "content_end_line": _line_number(text, content_end),
        "closed": True,
    }


def _trimmed_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _extract_headings(text: str, masked: str) -> list[dict[str, Any]]:
    headings: list[dict[str, Any]] = []
    for match in _SECTION_RE.finditer(masked):
        argument = _read_command_argument(masked, match.end())
        if argument is None:
            continue
        content_start, content_end = argument
        command = match.group("command")
        headings.append(
            {
                "level": command,
                "level_number": _SECTION_LEVELS[command],
                "title": text[content_start:content_end].strip(),
                "numbered": match.group("star") is None,
                "start_line": _line_number(text, match.start()),
            }
        )
    return headings


def _read_command_argument(masked: str, index: int) -> tuple[int, int] | None:
    index = _skip_space(masked, index)
    if index < len(masked) and masked[index] == "[":
        optional = _read_balanced_group(masked, index, "[", "]")
        if optional is None:
            return None
        index = _skip_space(masked, optional[1] + 1)
    if index >= len(masked) or masked[index] != "{":
        return None
    required = _read_balanced_group(masked, index, "{", "}")
    if required is None:
        return None
    opening, closing = required
    return opening + 1, closing


def _read_balanced_group(
    text: str, start: int, opening: str, closing: str
) -> tuple[int, int] | None:
    if start >= len(text) or text[start] != opening:
        return None
    depth = 0
    for index in range(start, len(text)):
        character = text[index]
        if character not in (opening, closing) or _is_escaped(text, index):
            continue
        if character == opening:
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return start, index
    return None


def _is_escaped(text: str, index: int) -> bool:
    slash_count = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        slash_count += 1
        index -= 1
    return slash_count % 2 == 1


def _skip_space(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _line_number(text: str, character_index: int) -> int:
    return text.count("\n", 0, character_index) + 1


def _remove_internal_level_numbers(nodes: Iterable[dict[str, Any]]) -> None:
    for node in nodes:
        node.pop("level_number", None)
        _remove_internal_level_numbers(node["subsections"])


def _extract_dependencies(text: str) -> dict[str, list[str]]:
    """Collect dependency references without trying to resolve TeX macros."""

    masked = _mask_non_code(text)
    patterns = {
        "figures": re.compile(
            r"\\includegraphics(?:\s*\[[^\]]*\])?\s*\{(?P<value>[^{}]+)\}"
        ),
        "bibliography_files": re.compile(
            r"\\bibliography\s*\{(?P<value>[^{}]+)\}"
            r"|\\addbibresource(?:\s*\[[^\]]*\])?\s*\{(?P<value2>[^{}]+)\}"
        ),
        "document_classes": re.compile(
            r"\\documentclass(?:\s*\[[^\]]*\])?\s*\{(?P<value>[^{}]+)\}"
        ),
        "packages": re.compile(
            r"\\usepackage(?:\s*\[[^\]]*\])?\s*\{(?P<value>[^{}]+)\}"
        ),
        "bibliography_styles": re.compile(
            r"\\bibliographystyle\s*\{(?P<value>[^{}]+)\}"
        ),
    }

    dependencies: dict[str, list[str]] = {}
    for category, pattern in patterns.items():
        values: list[str] = []
        seen: set[str] = set()
        for match in pattern.finditer(masked):
            value = match.groupdict().get("value") or match.groupdict().get("value2")
            if not value:
                continue
            for item in value.split(","):
                item = item.strip()
                if item and item not in seen:
                    seen.add(item)
                    values.append(item)
        dependencies[category] = values
    return dependencies


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _relative_display(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Flatten a multi-file LaTeX paper into one .tex file."
    )
    parser.add_argument("folder", help="LaTeX project folder")
    parser.add_argument("--main-file", help="Main .tex file, relative to folder")
    parser.add_argument("--output", help="Output .tex path, relative to folder")
    parser.add_argument(
        "--no-source-markers",
        action="store_true",
        help="Do not insert comments identifying inlined files",
    )
    parser.add_argument(
        "--no-tectonic-compatibility",
        action="store_true",
        help="Do not remove forced pdfTeX drivers/packages from the output",
    )
    parser.add_argument(
        "--no-patch-local-support-files",
        action="store_true",
        help="Do not patch project-local .sty/.cls/.def/.cfg files",
    )
    parser.add_argument(
        "--no-support-file-backups",
        action="store_true",
        help="Do not retain .tectonic-original backups of patched support files",
    )
    parser.add_argument(
        "--no-convert-eps",
        action="store_true",
        help="Do not convert project-local EPS/PS figures to PDF",
    )
    parser.add_argument(
        "--unusable-figure-policy",
        choices=sorted(_UNUSABLE_FIGURE_POLICIES),
        default="error",
        help=(
            "How to handle missing/corrupt/unconvertible figures "
            "(default: error)"
        ),
    )
    arguments = parser.parse_args()

    output_file, result_metadata = flatten_latex_paper(
        arguments.folder,
        output_path=arguments.output,
        main_file=arguments.main_file,
        add_source_markers=not arguments.no_source_markers,
        tectonic_compatible=not arguments.no_tectonic_compatibility,
        patch_local_support_files=not arguments.no_patch_local_support_files,
        backup_patched_support_files=not arguments.no_support_file_backups,
        convert_eps_figures=not arguments.no_convert_eps,
        unusable_figure_policy=arguments.unusable_figure_policy,
    )
    print(f"Flattened LaTeX: {output_file}")
    print(json.dumps(result_metadata, ensure_ascii=False, indent=2))
