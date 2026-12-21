"""Generate Challenges_Faced_and_Solutions_Varshit.docx using python-docx."""

from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls


def set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_divider(doc: Document, color_hex: str = "CBD5E1") -> None:
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color_hex)
    pBdr.append(bottom)
    pPr.append(pBdr)


def build_docx(out_path: Path) -> None:
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    # Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Title block
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = title.add_run("Challenges Faced & Engineering Solutions")
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    sub = doc.add_paragraph()
    rsub = sub.add_run(
        "Scogo AI Internship Challenge — “Put OpenAI’s SkyDive to Operation Theater”\n"
        "Project: IceFall (skydive-ot)  |  Author: Kosuru Varshit (4th Year, IIT Bhubaneswar)"
    )
    rsub.font.size = Pt(10.5)
    rsub.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    meta = doc.add_paragraph()
    rmeta = meta.add_run(
        "GitHub: https://github.com/Varshitcode14/IceFall   •   "
        "Demo: https://drive.google.com/file/d/1NPbXvzWGRwg7mn9jPLWj4BMWei3v-Ixi/view?usp=sharing"
    )
    rmeta.font.size = Pt(9.5)
    rmeta.font.color.rgb = RGBColor(0x02, 0x84, 0xC7)

    add_divider(doc, "0284C7")

    # Section 1: Overview
    h1 = doc.add_heading("1. Overview", level=1)
    h1.runs[0].font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    doc.add_paragraph(
        "IceFall is a decoupled, low-latency computer-use agent prototype built on Windows using Python 3.12, "
        "asyncio, mss, sounddevice, PyAutoGUI, and the Google Gemini API (HTTP streaming and persistent "
        "Gemini Live WebSockets). Rather than modifying model weights, the goal was to eliminate architectural "
        "latency across capture, listening, inference, and execution — while solving real-world failure modes "
        "encountered during live desktop testing."
    )

    # Section 2: Core Architectural Challenges
    h2 = doc.add_heading("2. Core Architectural Challenges & Solutions", level=1)
    h2.runs[0].font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    arch_table = doc.add_table(rows=1, cols=3)
    arch_table.style = "Table Grid"
    headers = ["Challenge", "Root Problem", "Solution Implemented"]
    for i, text in enumerate(headers):
        cell = arch_table.rows[0].cells[i]
        set_cell_bg(cell, "0F172A")
        p = cell.paragraphs[0]
        r = p.add_run(text)
        r.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        r.font.size = Pt(9.5)

    arch_rows = [
        (
            "Backpressure\n(30 FPS screen vs 1–2 FPS model)",
            "FIFO frame queues accumulate stale screenshots, causing the agent to click where UI elements used to be seconds ago.",
            "Built a 1-slot ConflatingFrameBuffer (overwrite-in-place, tracks dropped frames) paired with a pure-NumPy strided DiffGate that discards unchanged frames at negligible CPU cost.",
        ),
        (
            "Stale UI /\nCoordinate Drift",
            "Focus-stealing popups or layout shifts invalidate predicted click coordinates while the model is still streaming.",
            "Implemented StaleClickGuard: computes a SHA-256 hash and normalized pixel diff on a 32px ROI around (x, y) against the latest frame before clicking. Aborts stale clicks (25% → 0% misclicks in ablation) and triggers re-inference.",
        ),
        (
            "Mid-Sentence\nInstruction Changes",
            "Users often correct commands while speaking (“click blue… wait, click red”). Without cancellation, obsolete clicks still execute.",
            "Added a monotonic intent_version counter in IntentState. On version bump, DecoupledAgent cancels the in-flight asyncio inference task, flushes queued stale actions, and re-checks intent_version inside ActionExecutor (87.5% fewer wasted mid-sentence tokens).",
        ),
        (
            "Idle Credit Burn &\nAPI Rate Limits",
            "Streaming 1–2 FPS continuously to a VLM wastes free-tier quota during idle periods and quickly hits RPM/RPD limits.",
            "Added idle gating (infer only when visual delta > threshold AND active intent exists), diff-gated 1 FPS video heartbeat, and ApiGuard enforcing --max-requests, sliding RPM window, 429 exponential backoff, and usage_log.jsonl.",
        ),
        (
            "Trailing-Token\nLatency",
            "Waiting for a complete LLM response adds 400–660 ms of trailing text generation before executing the first click.",
            "Wrote IncrementalCommandParser tracking brace depth, strings, and escape sequences across arbitrary chunk splits to dispatch click(x, y) the exact millisecond its closing '}' arrives (−557.8 ms P50 in ablation).",
        ),
    ]
    for idx, (col1, col2, col3) in enumerate(arch_rows):
        row = arch_table.add_row()
        bg = "F8FAFC" if idx % 2 == 0 else "FFFFFF"
        for i, val in enumerate((col1, col2, col3)):
            cell = row.cells[i]
            set_cell_bg(cell, bg)
            p = cell.paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(9.5)
            if i == 0:
                r.bold = True

    # Section 3: Real-World Engineering & Windows Bugs Faced
    h3 = doc.add_heading("3. Real-World Bugs Encountered & Fixes During Live Testing", level=1)
    h3.runs[0].font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    bugs = [
        (
            "3.1 Artificial 4.0s Inter-Request Pacing Stall",
            "Symptom: Live runs felt painfully slow even on fast models.",
            "Cause: ApiGuard originally enforced min_interval_s = 60 / rpm_limit = 4.0s between every consecutive call, forcing STT and inference to sleep 4 seconds apart.",
            "Fix: Replaced hard inter-request spacing with a true sliding-window RPM cap (15 RPM), allowing burst STT → inference pairs to fire back-to-back with 0 ms artificial delay.",
        ),
        (
            "3.2 Separate STT + Inference Latency (1.4–14.9s) & Duplicate Frame Re-Inference",
            "Symptom: Logs in usage_log.jsonl showed voice_stt taking 1,406–6,203 ms before inference even started, and v=10 stalling for 14,922 ms.",
            "Cause: Two serial HTTP round-trips (STT → Infer) doubled latency, while background frame changes repeatedly re-triggered inference for the same intent_version, exhausting the 15 RPM window.",
            "Fix: Built a 1-shot fused multimodal call (WAV audio + JPEG screenshot → Action JSON) cutting API calls in half (~3.2s), gated re-inference to once per new intent_version (or explicit stale-click abort), and ultimately migrated real-time voice+screen to persistent Gemini Live WebSockets (bidiGenerateContent), achieving 750 ms tool calls.",
        ),
        (
            "3.3 Synchronous Stream Reads Freezing the asyncio Event Loop",
            "Symptom: observe(), mic listening, and execute() paused during network reads.",
            "Cause: Calling synchronous `for chunk in stream:` inside an async coroutine blocked the single event loop thread.",
            "Fix: Moved chunk iteration off-thread using asyncio.to_thread(_next_or_sentinel, iter(stream)) so capture, listening, and execution stay non-blocking.",
        ),
        (
            "3.4 asyncio.QueueFull Traceback Spam in Microphone Callback",
            "Symptom: Console flooded with QueueFull exceptions whenever transcription took >1s.",
            "Cause: The sounddevice callback pushed 80 ms PCM frames into a bounded asyncio.Queue while the reader awaited transcription inline.",
            "Fix: Switched to drop-oldest backpressure (_safe_put) and dispatched utterance transcription as a background asyncio task so the mic consumer never blocks.",
        ),
        (
            "3.5 Model Compatibility Errors (400 INVALID_ARGUMENT, 404, 503)",
            "Symptom: thinking_budget=0 returned 400 INVALID_ARGUMENT on gemini-3.5-flash-lite; gemini-2.5-flash returned 404 for new keys; gemini-3.8-flash experienced transient 503 spikes.",
            "Cause: Model capabilities, supported reasoning config flags, and availability vary per API project and model version.",
            "Fix: Removed hardcoded model names entirely — implemented dynamic API model discovery, removed unsupported thinking_budget=0, and added automatic fallback across ranked discovered models on 404/500/503 responses.",
        ),
        (
            "3.6 Code Editor Auto-Brace Corruption & Focus Loss",
            "Symptom: Typing C++ code character-by-character into VS Code / Monaco caused duplicated closing braces; Ctrl+T sometimes landed in PowerShell instead of Chrome.",
            "Cause: Character-by-character synthesis triggers IDE auto-closing brackets, and PowerShell stayed focused after launching the script.",
            "Fix: Implemented automatic clipboard paste (pyperclip + Ctrl+V) for multi-line or brace-containing text, added focus_window('Chrome') using pygetwindow, added hotkey support (ctrl+t, ctrl+l, ctrl+', ctrl+enter, win+d, alt+f4), and verified 1:1 DPI scaling (1920×1080).",
        ),
        (
            "3.7 Environment & Windows Screen-Capture Constraints",
            "Symptom: Default PATH resolved to MSYS2 Python 3.14 (lacking prebuilt Pillow wheels), drive C: initially had <0.1 GB free, and mss BitBlt failed inside non-interactive/background sessions.",
            "Cause: Mixed Python toolchains on Windows, tight disk headroom during venv install, and GDI BitBlt restrictions outside interactive desktops.",
            "Fix: Standardized on Windows CPython 3.12, added PIL.ImageGrab fallback plus explicit [VIDEO] heartbeat/error logging inside observe_video(), and built a global double-Esc emergency kill switch (pynput).",
        ),
    ]

    for heading, sym, cause, fix in bugs:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        rh = p.add_run(heading)
        rh.bold = True
        rh.font.size = Pt(10.5)
        rh.font.color.rgb = RGBColor(0x03, 0x69, 0xA1)

        for label, body in (("Symptom: ", sym.removeprefix("Symptom: ")),
                            ("Cause: ", cause.removeprefix("Cause: ")),
                            ("Fix: ", fix.removeprefix("Fix: "))):
            bp = doc.add_paragraph(style="List Bullet")
            bp.paragraph_format.space_before = Pt(0)
            bp.paragraph_format.space_after = Pt(1.5)
            rl = bp.add_run(label)
            rl.bold = True
            rl.font.size = Pt(9.5)
            rb = bp.add_run(body)
            rb.font.size = Pt(9.5)

    # Section 4: Key Results Summary
    h4 = doc.add_heading("4. Verified Results Summary", level=1)
    h4.runs[0].font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    res_items = [
        "Controlled ablation (seed=42, trials=60, same model latency distribution): P50 TTFA reduced from 1299.7 ms → 560.4 ms (2.32× faster); P95 TTFA reduced from 2440.7 ms → 641.8 ms (3.80× faster); misclicks 25.0% → 0.0%; tokens/min reduced by 44.3% (15,900 → 8,850); wasted mid-sentence tokens reduced by 87.5% (2,880 → 360).",
        "Real live Windows latency progression: 2-step HTTP (1,406–14,922 ms) → 1-shot fused HTTP (~3,266 ms) → persistent Gemini Live WebSocket tool call (750 ms on gemini-3.1-flash-live-preview; 766 ms on gemini-3.8-live).",
        "Automated verification: 23/23 offline unit and integration tests passing.",
        "Live multi-step coding verification: generated demo_output/skydive-demo.cpp (C++ palindrome checker), compiled with g++, and passed all 5 test cases.",
    ]
    for item in res_items:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(item)
        r.font.size = Pt(9.8)

    # Section 5: Next Steps
    h5 = doc.add_heading("5. Known Limitations & Next Steps", level=1)
    h5.runs[0].font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    next_items = [
        "WebRTC media pipeline (e.g., aiortc / LiveKit) for lower-latency frame/audio transport across remote virtual desktops instead of local HTTP/1 FPS JPEG snapshots.",
        "Hybrid OS Accessibility-Tree / DOM grounding alongside vision to eliminate missed clicks on small native controls.",
        "Human-in-the-loop confirmation prompts before sensitive or irreversible actions (sending emails, deleting files, purchases).",
        "Expanded live benchmark suite measuring real-world task success rate across moving targets, multi-monitor setups, and network jitter.",
    ]
    for item in next_items:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(item)
        r.font.size = Pt(9.8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"Wrote DOCX: {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    build_docx(root / "Challenges_Faced_and_Solutions_Varshit.docx")
