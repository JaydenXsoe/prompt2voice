#!/usr/bin/env python3
from __future__ import annotations
import curses
import os
import json
from typing import List, Optional

import sounddevice as sd

from gen.vgen import ensure_model_dir, make_pipeline, gen_audio_for_text, SR


SAMPLE_TEXT = "This is a short sample of this voice."


def meta_for(voice_path: str) -> Optional[dict]:
    base = os.path.splitext(voice_path)[0]
    meta = base + ".json"
    if os.path.isfile(meta):
        try:
            with open(meta, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def list_voices() -> List[str]:
    vdir = os.path.join("data", "voices")
    items: List[str] = []
    if os.path.isdir(vdir):
        items = [os.path.join(vdir, fn) for fn in sorted(os.listdir(vdir)) if fn.endswith(".pt")]
    return items


def preview(voice_path: str):
    model_dir = ensure_model_dir(None)
    pipe = make_pipeline("a", model_dir, None)
    audio = gen_audio_for_text(pipe, SAMPLE_TEXT, voice=voice_path, speed=1.0)
    sd.play(audio, samplerate=SR, blocking=True)


def rename_voice(old_path: str, new_name: str) -> str:
    dirn = os.path.dirname(old_path)
    new_pt = os.path.join(dirn, f"{new_name}.pt")
    os.rename(old_path, new_pt)
    old_json = os.path.splitext(old_path)[0] + ".json"
    if os.path.isfile(old_json):
        new_json = os.path.join(dirn, f"{new_name}.json")
        os.rename(old_json, new_json)
    return new_pt


def delete_voice(path: str):
    try:
        os.remove(path)
    except Exception:
        pass
    meta = os.path.splitext(path)[0] + ".json"
    try:
        os.remove(meta)
    except Exception:
        pass


def prompt(stdscr, message: str) -> str:
    curses.echo()
    stdscr.addstr(curses.LINES - 1, 0, message)
    stdscr.clrtoeol()
    s = stdscr.getstr(curses.LINES - 1, len(message)).decode("utf-8")
    curses.noecho()
    return s


def ui(stdscr):
    curses.curs_set(0)
    pos = 0
    voices = list_voices()
    while True:
        stdscr.clear()
        stdscr.addstr(0, 2, "Voice Browser (↑/↓: navigate, Enter: preview, r: rename, d: delete, q: quit)")
        if not voices:
            stdscr.addstr(2, 2, "No voices found in data/voices")
        else:
            for i, v in enumerate(voices):
                name = os.path.basename(v)
                marker = ">" if i == pos else " "
                stdscr.addstr(2 + i, 2, f"{marker} {name}")
            # Show metadata for selected
            if 0 <= pos < len(voices):
                m = meta_for(voices[pos]) or {}
                stdscr.addstr(2, 40, f"type: {m.get('type','?')}")
                stdscr.addstr(3, 40, f"dim: {m.get('dim','?')}")
        stdscr.refresh()

        k = stdscr.getch()
        if k in (ord("q"), 27):
            break
        if k in (curses.KEY_UP, ord("k")):
            pos = max(0, pos - 1)
        elif k in (curses.KEY_DOWN, ord("j")):
            pos = min(max(0, len(voices) - 1), pos + 1)
        elif k in (curses.KEY_ENTER, 10, 13):
            if voices:
                curses.endwin()
                try:
                    preview(voices[pos])
                finally:
                    stdscr = curses.initscr()
                    curses.cbreak()
                    stdscr.keypad(True)
        elif k in (ord("r"),):
            if voices:
                new_name = prompt(stdscr, "Rename to: ")
                if new_name:
                    new_pt = rename_voice(voices[pos], new_name)
                    voices = list_voices()
                    try:
                        pos = voices.index(new_pt)
                    except ValueError:
                        pos = 0
        elif k in (ord("d"),):
            if voices:
                delete_voice(voices[pos])
                voices = list_voices()
                pos = min(pos, max(0, len(voices) - 1))


def main():
    curses.wrapper(ui)


if __name__ == "__main__":
    main()
